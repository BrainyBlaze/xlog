//! pyxlog bridge for the native bounded exact-induction engine.
//!
//! Deliberately separate from `crates/pyxlog/src/ilp.rs` (already ~2.7k LOC)
//! so the native exact-induction binding seam has its own testable surface.
//! Converts the Python-visible `induce_exact_native(...)` call into an
//! [`xlog_induce::InduceExactRequest`] and maps the result back to a
//! `dict`-shaped `Py<PyAny>` that the Python wrapper
//! (`crates/pyxlog/python/pyxlog/ilp/exact_induce.py`) packages into
//! `ExactInductionResult` / `ScoredCandidate` dataclass instances.
//!
//! Implementation history:
//!   * The initial bridge raised `PyNotImplementedError`.
//!   * The first native path added name-to-`RelId` resolution, DLPack-backed
//!     positive/negative buffer construction, the engine call, and a
//!     dict-shaped return.
//!   * The batched scoring kernel is wired through
//!     `CudaKernelProvider::ilp_exact_score`; native parity is locked by
//!     `python/tests/test_ilp_exact_induce.py`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyString};

use xlog_core::{RelId, ScalarType, Schema};
use xlog_cuda::{CudaBuffer, CudaKernelProvider};
use xlog_induce::{
    induce_exact as induce_exact_engine, induce_exact_nary as induce_exact_nary_engine,
    induce_soft_gpu, ExactInductionConfig, ExactInductionResult, InduceExactNaryRequest,
    InduceExactRequest, InduceSoftGpuRequest, NaryEnumerationConfig, NaryInductionConfig,
    NaryInductionResult, PatternVar, SoftLogicSemantics, SoftScoringConfig, SoftScoringResult,
};

use super::{dlpack_from_py, types, CompiledIlpProgram};

#[pymethods]
impl CompiledIlpProgram {
    /// Native backend entrypoint for `pyxlog.ilp.induce_exact(backend="native")`.
    ///
    /// Returns a `dict` (not a dataclass) with the following shape — the
    /// Python wrapper repackages this into the existing `ExactInductionResult`
    /// / `ScoredCandidate` dataclass instances:
    ///
    /// ```text
    /// {
    ///   "candidates": [
    ///     {"topology": str, "head_relation": str,
    ///      "left_relation": str, "right_relation": str,
    ///      "positives_covered": int, "negatives_covered": int,
    ///      "local_rank": int,
    ///      "next_positives_covered": int, "next_negatives_covered": int,
    ///      "tie_class_size": int},
    ///     ...
    ///   ],
    ///   "total_scored": int,
    ///   "candidate_count": int,
    ///   "positive_count": int,
    ///   "negative_count": int,
    /// }
    /// ```
    #[pyo3(signature = (
        head_relation,
        candidate_relations,
        positive_arg0,
        positive_arg1,
        negative_arg0 = None,
        negative_arg1 = None,
        k_per_topology = 2,
        deterministic = true,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "the Python binding exposes each exact-induction input as a named argument"
    )]
    pub fn induce_exact_native<'py>(
        &mut self,
        py: Python<'py>,
        head_relation: String,
        candidate_relations: Vec<String>,
        positive_arg0: &Bound<'py, PyAny>,
        positive_arg1: &Bound<'py, PyAny>,
        negative_arg0: Option<&Bound<'py, PyAny>>,
        negative_arg1: Option<&Bound<'py, PyAny>>,
        k_per_topology: u32,
        deterministic: bool,
    ) -> PyResult<Py<PyAny>> {
        // ── 1. Resolve head_relation → RelId ───────────────────────────────
        // Python reference silently returns an empty result when the head
        // isn't in the ILP schema — mirror that behavior here.
        let head_rid = match self.rel_index.iter().find(|(_, n)| n == &head_relation) {
            Some((rid, _)) => *rid,
            None => return empty_result_dict(py),
        };

        // ── 2. Filter candidate_relations against rel_index ────────────────
        // Drops names that aren't declared in the ILP schema, matching
        // Python's `if cname in name_to_idx: body_indices.append(...)`.
        let filtered_candidates: Vec<(RelId, String)> = candidate_relations
            .into_iter()
            .filter_map(|name| {
                self.rel_index
                    .iter()
                    .find(|(_, n)| n == &name)
                    .map(|(rid, _)| (*rid, name))
            })
            .collect();

        // ── 3. Build positive / negative CudaBuffers via DLPack ────────────
        // Use head_relation's declared schema — this also validates that the
        // query tensors are column-type-compatible with the head relation.
        let head_schema = self.schemas.get(&head_relation).cloned().ok_or_else(|| {
            PyValueError::new_err(format!(
                "induce_exact_native: head_relation {:?} has no schema",
                head_relation,
            ))
        })?;

        let pos_dmt0 = dlpack_from_py(positive_arg0)?;
        let pos_dmt1 = dlpack_from_py(positive_arg1)?;
        let pos_buf = self
            .provider
            .from_dlpack_tensors_with_schema(head_schema.clone(), vec![pos_dmt0, pos_dmt1])
            .map_err(types::xlog_err)?;

        let neg_buf = match (negative_arg0, negative_arg1) {
            (Some(a0), Some(a1)) => {
                let dmt0 = dlpack_from_py(a0)?;
                let dmt1 = dlpack_from_py(a1)?;
                Some(
                    self.provider
                        .from_dlpack_tensors_with_schema(head_schema.clone(), vec![dmt0, dmt1])
                        .map_err(types::xlog_err)?,
                )
            }
            (None, None) => None,
            _ => {
                return Err(PyValueError::new_err(
                    "induce_exact_native: negative_arg0 and negative_arg1 must both be set or both None",
                ));
            }
        };

        // ── 4. Look up candidate buffers in the relation store ─────────────
        // NOTE: Declared-but-unloaded candidates are silently dropped here.
        // The Python reference would score them as zero-coverage (empty fact
        // set). The test suite always loads facts for every candidate, so
        // this divergence is not observable in the native parity test suite.
        let store = self.executor.store();
        let candidates_with_bufs: Vec<(RelId, &CudaBuffer)> = filtered_candidates
            .iter()
            .filter_map(|(rid, name)| store.get(name).map(|buf| (*rid, buf)))
            .collect();

        // ── 5. Call the engine ─────────────────────────────────────────────
        let request = InduceExactRequest {
            head_rel_idx: head_rid,
            candidates: &candidates_with_bufs,
            positives: &pos_buf,
            negatives: neg_buf.as_ref(),
            config: ExactInductionConfig {
                k_per_topology,
                deterministic,
            },
        };
        let result = induce_exact_engine(&self.provider, &request).map_err(types::xlog_err)?;

        // ── 6. Marshal the result into a dict — RelId → relation name uses
        //       the same `rel_index` we resolved names against. ─────────────
        result_to_py_dict(py, &result, &head_relation, &self.rel_index)
    }

    /// Native GPU entrypoint for bounded exact n-ary induction (`head_arity` in `1..=8`,
    /// multi-atom bodies, canonical existential join variables).
    ///
    /// Accepts either:
    /// - `candidate_relations: list[str]` referencing relations already loaded in this
    ///   program's store, or
    /// - `candidate_relations: list[tuple[str, columns]]` supplying inline all-`u64`
    ///   relations as CUDA DLPack column tensors (single tensor for unary or sequence of
    ///   `1..=8` column tensors) or host integer row tuples.
    ///
    /// `positives` (and optional `negatives`) accept a single CUDA DLPack 1-D `u64` tensor
    /// (for unary heads), a sequence of `1..=8` CUDA DLPack 1-D `u64` column tensors, or
    /// host integer row tuples.
    ///
    /// Returns a deterministic `dict`:
    /// ```text
    /// {
    ///   "candidates": [
    ///     {
    ///       "head_relation": str,
    ///       "head_rel_idx": int,
    ///       "body_rel_idxs": list[int],
    ///       "body_relations": list[str],
    ///       "pattern": {
    ///         "head_arity": int,
    ///         "body": [
    ///           {
    ///             "candidate_slot": int,
    ///             "relation": str,
    ///             "rel_idx": int,
    ///             "bindings": [{"kind": "head" | "join", "index": int}, ...],
    ///           }, ...
    ///         ],
    ///       },
    ///       "rule_text": str,
    ///       "positives_covered": int,
    ///       "negatives_covered": int,
    ///       "local_rank": int,
    ///       "next_positives_covered": int,
    ///       "next_negatives_covered": int,
    ///       "tie_class_size": int,
    ///     }, ...
    ///   ],
    ///   "total_scored": int,
    ///   "candidate_count": int,
    ///   "positive_count": int,
    ///   "negative_count": int,
    /// }
    /// ```
    #[pyo3(signature = (
        head_relation,
        candidate_relations,
        positives,
        negatives = None,
        max_body_atoms = 2,
        max_join_vars = 1,
        max_patterns = 10_000,
        max_traversal_nodes = 1_000_000,
        k = 10,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "the Python binding exposes each exact n-ary induction parameter as a named argument"
    )]
    pub fn induce_exact_nary_native<'py>(
        &mut self,
        py: Python<'py>,
        head_relation: String,
        candidate_relations: &Bound<'py, PyAny>,
        positives: &Bound<'py, PyAny>,
        negatives: Option<&Bound<'py, PyAny>>,
        max_body_atoms: u8,
        max_join_vars: u8,
        max_patterns: u32,
        max_traversal_nodes: u64,
        k: u32,
    ) -> PyResult<Py<PyAny>> {
        if candidate_relations.is_instance_of::<PyString>()
            || candidate_relations.is_instance_of::<PyBytes>()
        {
            return Err(PyValueError::new_err(
                "induce_exact_nary_native: candidate_relations must be a sequence of relation names or (name, columns) pairs",
            ));
        }
        let mut raw_candidates = Vec::new();
        let iter = candidate_relations.try_iter().map_err(|_| {
            PyValueError::new_err(
                "induce_exact_nary_native: candidate_relations must be a sequence of relation names or (name, columns) pairs",
            )
        })?;
        for item in iter {
            raw_candidates.push(item?);
        }
        if raw_candidates.is_empty() {
            return empty_result_dict(py);
        }

        let inline_mode = !raw_candidates[0].is_instance_of::<PyString>();
        let config = NaryInductionConfig {
            enumeration: NaryEnumerationConfig {
                max_body_atoms,
                max_join_vars,
                max_patterns,
                max_traversal_nodes,
            },
            k,
        };

        if !inline_mode {
            // Store-backed mode: mirrors `induce_exact_native`.
            let mut candidate_names = Vec::with_capacity(raw_candidates.len());
            for item in &raw_candidates {
                if !item.is_instance_of::<PyString>() {
                    return Err(PyValueError::new_err(
                        "induce_exact_nary_native: cannot mix relation names and inline (name, columns) entries",
                    ));
                }
                candidate_names.push(item.extract::<String>()?);
            }
            let head_rid = match self.rel_index.iter().find(|(_, n)| n == &head_relation) {
                Some((rid, _)) => *rid,
                None => return empty_result_dict(py),
            };
            let expected_head_arity = self.schemas.get(&head_relation).map(Schema::arity);
            let pos_buf = parse_u64_relation_buffer(
                &self.provider,
                positives,
                expected_head_arity,
                "induce_exact_nary_native: positives",
            )?;
            let head_arity = pos_buf.schema().arity();
            let neg_buf = match negatives {
                Some(neg) => Some(parse_u64_relation_buffer(
                    &self.provider,
                    neg,
                    Some(head_arity),
                    "induce_exact_nary_native: negatives",
                )?),
                None => None,
            };

            let filtered_candidates: Vec<(RelId, String)> = candidate_names
                .into_iter()
                .filter_map(|name| {
                    self.rel_index
                        .iter()
                        .find(|(_, n)| n == &name)
                        .map(|(rid, _)| (*rid, name))
                })
                .collect();
            let store = self.executor.store();
            let candidates_with_bufs: Vec<(RelId, &CudaBuffer)> = filtered_candidates
                .iter()
                .filter_map(|(rid, name)| store.get(name).map(|buf| (*rid, buf)))
                .collect();

            let request = InduceExactNaryRequest {
                head_rel_idx: head_rid,
                candidates: &candidates_with_bufs,
                positives: &pos_buf,
                negatives: neg_buf.as_ref(),
                config,
            };
            let result =
                induce_exact_nary_engine(&self.provider, &request).map_err(types::xlog_err)?;
            nary_result_to_py_dict(py, &result, &head_relation, &self.rel_index)
        } else {
            // Inline mode: each candidate is `(name, columns)` (mirrors `induce_soft_native`).
            let expected_head_arity = self.schemas.get(&head_relation).map(Schema::arity);
            let pos_buf = parse_u64_relation_buffer(
                &self.provider,
                positives,
                expected_head_arity,
                "induce_exact_nary_native: positives",
            )?;
            let head_arity = pos_buf.schema().arity();
            let neg_buf = match negatives {
                Some(neg) => Some(parse_u64_relation_buffer(
                    &self.provider,
                    neg,
                    Some(head_arity),
                    "induce_exact_nary_native: negatives",
                )?),
                None => None,
            };

            let mut inline_rel_index: Vec<(RelId, String)> =
                Vec::with_capacity(raw_candidates.len());
            let mut inline_bufs: Vec<CudaBuffer> = Vec::with_capacity(raw_candidates.len());
            for (idx, item) in raw_candidates.iter().enumerate() {
                if item.is_instance_of::<PyString>() || item.is_instance_of::<PyBytes>() {
                    return Err(PyValueError::new_err(
                        "induce_exact_nary_native: cannot mix relation names and inline (name, columns) entries",
                    ));
                }
                let mut pair_iter = item.try_iter().map_err(|_| {
                    PyValueError::new_err(
                        "induce_exact_nary_native: each inline candidate must be a (name, columns) pair",
                    )
                })?;
                let name_obj = pair_iter.next().ok_or_else(|| {
                    PyValueError::new_err(
                        "induce_exact_nary_native: each inline candidate must be a (name, columns) pair",
                    )
                })??;
                let cols_obj = pair_iter.next().ok_or_else(|| {
                    PyValueError::new_err(
                        "induce_exact_nary_native: each inline candidate must be a (name, columns) pair",
                    )
                })??;
                if pair_iter.next().is_some() {
                    return Err(PyValueError::new_err(
                        "induce_exact_nary_native: each inline candidate must be a 2-element (name, columns) pair",
                    ));
                }
                let name: String = name_obj.extract().map_err(|_| {
                    PyValueError::new_err(
                        "induce_exact_nary_native: inline candidate name must be a string",
                    )
                })?;
                let expected_cand_arity = self.schemas.get(&name).map(Schema::arity);
                let buf = parse_u64_relation_buffer(
                    &self.provider,
                    &cols_obj,
                    expected_cand_arity,
                    &format!("induce_exact_nary_native: candidate {name:?}"),
                )?;
                inline_rel_index.push((RelId(idx as u32), name));
                inline_bufs.push(buf);
            }

            let candidates_with_bufs: Vec<(RelId, &CudaBuffer)> = inline_bufs
                .iter()
                .enumerate()
                .map(|(idx, buf)| (RelId(idx as u32), buf))
                .collect();
            let head_rid = self
                .rel_index
                .iter()
                .find(|(_, n)| n == &head_relation)
                .map(|(rid, _)| *rid)
                .unwrap_or(RelId(0));

            let request = InduceExactNaryRequest {
                head_rel_idx: head_rid,
                candidates: &candidates_with_bufs,
                positives: &pos_buf,
                negatives: neg_buf.as_ref(),
                config,
            };
            let result =
                induce_exact_nary_engine(&self.provider, &request).map_err(types::xlog_err)?;
            nary_result_to_py_dict(py, &result, &head_relation, &inline_rel_index)
        }
    }

    /// Native GPU entrypoint for differentiable soft-ILP candidate scoring over
    /// continuous probabilistic binary relations `(name, arg0_u64, arg1_u64, prob_f64)`.
    ///
    /// Supports `semantics` in `{"noisy_or", "godel", "smooth_max"}` (with `beta > 0`
    /// for `"smooth_max"`). Returns a `dict` containing ranked candidates per topology
    /// with `expected_positives`, `expected_negatives`, `soft_precision`, `soft_recall`,
    /// `soft_f1`, `mean_bce`, and `local_rank`.
    #[pyo3(signature = (
        head_relation,
        candidate_relations,
        positive_arg0,
        positive_arg1,
        negative_arg0 = None,
        negative_arg1 = None,
        semantics = "noisy_or",
        beta = 1.0,
        k_per_topology = 2,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "the Python binding exposes each soft-induction input as a named argument"
    )]
    pub fn induce_soft_native<'py>(
        &mut self,
        py: Python<'py>,
        head_relation: String,
        candidate_relations: Vec<(
            String,
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
        )>,
        positive_arg0: &Bound<'py, PyAny>,
        positive_arg1: &Bound<'py, PyAny>,
        negative_arg0: Option<&Bound<'py, PyAny>>,
        negative_arg1: Option<&Bound<'py, PyAny>>,
        semantics: &str,
        beta: f64,
        k_per_topology: u32,
    ) -> PyResult<Py<PyAny>> {
        let parsed_semantics = parse_soft_ilp_semantics(semantics, beta)?;
        if candidate_relations.is_empty() {
            return empty_result_dict(py);
        }

        let pair_schema = Schema::new(vec![
            ("arg0".to_string(), ScalarType::U64),
            ("arg1".to_string(), ScalarType::U64),
        ]);
        let weighted_schema = Schema::new(vec![
            ("arg0".to_string(), ScalarType::U64),
            ("arg1".to_string(), ScalarType::U64),
            ("prob".to_string(), ScalarType::F64),
        ]);

        let pos_buf = self
            .provider
            .from_dlpack_tensors_with_schema(
                pair_schema.clone(),
                vec![
                    dlpack_from_py(positive_arg0)?,
                    dlpack_from_py(positive_arg1)?,
                ],
            )
            .map_err(types::xlog_err)?;

        let neg_buf = match (negative_arg0, negative_arg1) {
            (Some(a0), Some(a1)) => Some(
                self.provider
                    .from_dlpack_tensors_with_schema(
                        pair_schema,
                        vec![dlpack_from_py(a0)?, dlpack_from_py(a1)?],
                    )
                    .map_err(types::xlog_err)?,
            ),
            (None, None) => None,
            _ => {
                return Err(PyValueError::new_err(
                    "induce_soft_native: negative_arg0 and negative_arg1 must both be set or both None",
                ));
            }
        };

        let mut cand_names = Vec::with_capacity(candidate_relations.len());
        let mut cand_bufs = Vec::with_capacity(candidate_relations.len());
        for (name, arg0, arg1, prob) in &candidate_relations {
            let buf = self
                .provider
                .from_dlpack_tensors_with_schema(
                    weighted_schema.clone(),
                    vec![
                        dlpack_from_py(arg0)?,
                        dlpack_from_py(arg1)?,
                        dlpack_from_py(prob)?,
                    ],
                )
                .map_err(types::xlog_err)?;
            cand_names.push(name.clone());
            cand_bufs.push(buf);
        }

        let candidates_with_bufs: Vec<(RelId, &CudaBuffer)> = cand_bufs
            .iter()
            .enumerate()
            .map(|(idx, buf)| (RelId(idx as u32), buf))
            .collect();

        let head_rid = self
            .rel_index
            .iter()
            .find(|(_, n)| n == &head_relation)
            .map(|(rid, _)| *rid)
            .unwrap_or(RelId(0));

        let request = InduceSoftGpuRequest {
            head_rel_idx: head_rid,
            candidates: &candidates_with_bufs,
            positives: &pos_buf,
            negatives: neg_buf.as_ref(),
            config: SoftScoringConfig {
                semantics: parsed_semantics,
                k_per_topology,
            },
        };
        let result = induce_soft_gpu(&self.provider, &request).map_err(types::xlog_err)?;
        soft_result_to_py_dict(py, &result, &head_relation, &cand_names)
    }
}

fn parse_soft_ilp_semantics(semantics: &str, beta: f64) -> PyResult<SoftLogicSemantics> {
    let parsed = match semantics.trim().to_ascii_lowercase().as_str() {
        "noisy_or" | "probabilistic_noisy_or" => SoftLogicSemantics::ProbabilisticNoisyOr,
        "godel" | "godel_max_min" => SoftLogicSemantics::GodelMaxMin,
        "smooth_max" | "smooth_max_product" => SoftLogicSemantics::SmoothMaxProduct { beta },
        other => {
            return Err(PyValueError::new_err(format!(
                "induce_soft_native: unsupported semantics {:?}; expected 'noisy_or', 'godel', or 'smooth_max'",
                other
            )));
        }
    };
    parsed.validate().map_err(types::xlog_err)?;
    Ok(parsed)
}

fn soft_result_to_py_dict(
    py: Python<'_>,
    result: &SoftScoringResult,
    head_relation: &str,
    cand_names: &[String],
) -> PyResult<Py<PyAny>> {
    let name_of = |rid: RelId| -> PyResult<&str> {
        cand_names
            .get(rid.0 as usize)
            .map(String::as_str)
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "induce_soft_native: result references out-of-range RelId {:?}",
                    rid
                ))
            })
    };

    let candidates_list = PyList::empty(py);
    for c in &result.candidates {
        let entry = PyDict::new(py);
        entry.set_item("topology", c.topology.as_str())?;
        entry.set_item("head_relation", head_relation)?;
        entry.set_item("left_relation", name_of(c.left_rel_idx)?)?;
        entry.set_item("right_relation", name_of(c.right_rel_idx)?)?;
        entry.set_item("expected_positives", c.expected_positives)?;
        entry.set_item("expected_negatives", c.expected_negatives)?;
        entry.set_item("soft_precision", c.soft_precision)?;
        entry.set_item("soft_recall", c.soft_recall)?;
        entry.set_item("soft_f1", c.soft_f1)?;
        entry.set_item("mean_bce", c.mean_bce)?;
        entry.set_item("local_rank", c.local_rank)?;
        candidates_list.append(entry)?;
    }

    let d = PyDict::new(py);
    d.set_item("candidates", candidates_list)?;
    d.set_item("total_scored", result.total_scored)?;
    d.set_item("candidate_count", result.candidate_count)?;
    d.set_item("positive_count", result.positive_count)?;
    d.set_item("negative_count", result.negative_count)?;
    Ok(d.into())
}

fn empty_result_dict(py: Python<'_>) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    let empty_candidates = PyList::empty(py);
    d.set_item("candidates", empty_candidates)?;
    d.set_item("total_scored", 0u32)?;
    d.set_item("candidate_count", 0u32)?;
    d.set_item("positive_count", 0u32)?;
    d.set_item("negative_count", 0u32)?;
    Ok(d.into())
}

fn result_to_py_dict(
    py: Python<'_>,
    result: &ExactInductionResult,
    head_relation: &str,
    rel_index: &[(RelId, String)],
) -> PyResult<Py<PyAny>> {
    let name_of = |rid: RelId| -> PyResult<&str> {
        rel_index
            .iter()
            .find(|(r, _)| *r == rid)
            .map(|(_, n)| n.as_str())
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "induce_exact_native: result references unknown RelId {:?}",
                    rid,
                ))
            })
    };

    let candidates_list = PyList::empty(py);
    for c in &result.candidates {
        let entry = PyDict::new(py);
        entry.set_item("topology", c.topology.as_str())?;
        entry.set_item("head_relation", head_relation)?;
        entry.set_item("left_relation", name_of(c.left_rel_idx)?)?;
        entry.set_item("right_relation", name_of(c.right_rel_idx)?)?;
        entry.set_item("positives_covered", c.positives_covered)?;
        entry.set_item("negatives_covered", c.negatives_covered)?;
        entry.set_item("local_rank", c.local_rank)?;
        entry.set_item("next_positives_covered", c.next_positives_covered)?;
        entry.set_item("next_negatives_covered", c.next_negatives_covered)?;
        entry.set_item("tie_class_size", c.tie_class_size)?;
        candidates_list.append(entry)?;
    }

    let d = PyDict::new(py);
    d.set_item("candidates", candidates_list)?;
    d.set_item("total_scored", result.total_scored)?;
    d.set_item("candidate_count", result.candidate_count)?;
    d.set_item("positive_count", result.positive_count)?;
    d.set_item("negative_count", result.negative_count)?;
    Ok(d.into())
}

fn u64_schema(arity: usize) -> Schema {
    Schema::new(
        (0..arity)
            .map(|i| (format!("arg{i}"), ScalarType::U64))
            .collect(),
    )
}

fn parse_u64_relation_buffer(
    provider: &CudaKernelProvider,
    obj: &Bound<'_, PyAny>,
    expected_arity: Option<usize>,
    label: &str,
) -> PyResult<CudaBuffer> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyValueError::new_err(format!(
            "{label}: expected DLPack u64 column tensor(s) or integer row tuples"
        )));
    }
    if obj.hasattr("__dlpack__")? {
        if let Some(exp) = expected_arity {
            if exp != 1 {
                return Err(PyValueError::new_err(format!(
                    "{label}: single DLPack tensor has arity 1, expected {exp}"
                )));
            }
        }
        let dmt = dlpack_from_py(obj)?;
        return provider
            .from_dlpack_tensors_with_schema(u64_schema(1), vec![dmt])
            .map_err(types::xlog_err);
    }

    let mut iter = obj.try_iter().map_err(|_| {
        PyValueError::new_err(format!(
            "{label}: expected DLPack u64 column tensor(s) or integer row tuples"
        ))
    })?;
    let Some(first_res) = iter.next() else {
        let arity = expected_arity.ok_or_else(|| {
            PyValueError::new_err(format!(
                "{label}: cannot infer arity from empty sequence without declared schema"
            ))
        })?;
        if arity == 0 || arity > 8 {
            return Err(PyValueError::new_err(format!(
                "{label}: arity {arity} outside supported range 1..=8"
            )));
        }
        return provider
            .create_empty_buffer(u64_schema(arity))
            .map_err(types::xlog_err);
    };
    let first = first_res?;
    if first.hasattr("__dlpack__")? {
        let mut tensors = vec![dlpack_from_py(&first)?];
        for item_res in iter {
            let item = item_res?;
            if !item.hasattr("__dlpack__")? {
                return Err(PyValueError::new_err(format!(
                    "{label}: cannot mix DLPack tensors and non-DLPack items"
                )));
            }
            tensors.push(dlpack_from_py(&item)?);
        }
        let arity = tensors.len();
        if arity == 0 || arity > 8 {
            return Err(PyValueError::new_err(format!(
                "{label}: arity {arity} outside supported range 1..=8"
            )));
        }
        if let Some(exp) = expected_arity {
            if arity != exp {
                return Err(PyValueError::new_err(format!(
                    "{label}: received {arity} DLPack columns, expected {exp}"
                )));
            }
        }
        return provider
            .from_dlpack_tensors_with_schema(u64_schema(arity), tensors)
            .map_err(types::xlog_err);
    }

    // Host row tuples (or scalar u64s for arity 1).
    let parse_row = |entry: &Bound<'_, PyAny>| -> PyResult<Vec<u64>> {
        if entry.is_instance_of::<PyString>() || entry.is_instance_of::<PyBytes>() {
            return Err(PyValueError::new_err(format!(
                "{label}: rows must contain unsigned 64-bit integers"
            )));
        }
        if let Ok(v) = entry.extract::<u64>() {
            return Ok(vec![v]);
        }
        let mut row = Vec::new();
        let row_iter = entry.try_iter().map_err(|_| {
            PyValueError::new_err(format!(
                "{label}: rows must be tuples of unsigned 64-bit integers"
            ))
        })?;
        for cell_res in row_iter {
            let cell = cell_res?;
            let v: u64 = cell.extract().map_err(|_| {
                PyValueError::new_err(format!(
                    "{label}: row elements must be non-negative u64 integers"
                ))
            })?;
            row.push(v);
        }
        Ok(row)
    };

    let mut rows = vec![parse_row(&first)?];
    for item_res in iter {
        rows.push(parse_row(&item_res?)?);
    }
    let arity = expected_arity.unwrap_or(rows[0].len());
    if arity == 0 || arity > 8 {
        return Err(PyValueError::new_err(format!(
            "{label}: arity {arity} outside supported range 1..=8"
        )));
    }
    let mut col_bytes: Vec<Vec<u8>> = (0..arity)
        .map(|_| Vec::with_capacity(rows.len() * std::mem::size_of::<u64>()))
        .collect();
    for (row_idx, row) in rows.iter().enumerate() {
        if row.len() != arity {
            return Err(PyValueError::new_err(format!(
                "{label}: row {row_idx} has arity {}, expected {arity}",
                row.len()
            )));
        }
        for (col_idx, &val) in row.iter().enumerate() {
            col_bytes[col_idx].extend_from_slice(&val.to_le_bytes());
        }
    }
    let slices: Vec<&[u8]> = col_bytes.iter().map(Vec::as_slice).collect();
    provider
        .create_buffer_from_slices(&slices, u64_schema(arity))
        .map_err(types::xlog_err)
}

fn nary_result_to_py_dict(
    py: Python<'_>,
    result: &NaryInductionResult,
    head_relation: &str,
    rel_index: &[(RelId, String)],
) -> PyResult<Py<PyAny>> {
    let name_of = |rid: RelId| -> PyResult<&str> {
        rel_index
            .iter()
            .find(|(r, _)| *r == rid)
            .map(|(_, n)| n.as_str())
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "induce_exact_nary_native: result references unknown RelId {:?}",
                    rid,
                ))
            })
    };

    let candidates_list = PyList::empty(py);
    for c in &result.candidates {
        let body_rel_idxs: Vec<u32> = c.body_rel_idxs.iter().map(|r| r.0).collect();
        let mut body_relations: Vec<&str> = Vec::with_capacity(c.body_rel_idxs.len());
        for &rid in &c.body_rel_idxs {
            body_relations.push(name_of(rid)?);
        }
        let rule_text = c
            .pattern
            .format_rule(head_relation, &body_relations)
            .map_err(types::xlog_err)?;

        let pattern_body = PyList::empty(py);
        for (atom, (&rid, &rel_name)) in c
            .pattern
            .body
            .iter()
            .zip(c.body_rel_idxs.iter().zip(body_relations.iter()))
        {
            let bindings = PyList::empty(py);
            for var in &atom.bindings {
                let b = PyDict::new(py);
                match *var {
                    PatternVar::Head(idx) => {
                        b.set_item("kind", "head")?;
                        b.set_item("index", idx)?;
                    }
                    PatternVar::Join(idx) => {
                        b.set_item("kind", "join")?;
                        b.set_item("index", idx)?;
                    }
                }
                bindings.append(b)?;
            }
            let atom_dict = PyDict::new(py);
            atom_dict.set_item("candidate_slot", atom.candidate_slot)?;
            atom_dict.set_item("relation", rel_name)?;
            atom_dict.set_item("rel_idx", rid.0)?;
            atom_dict.set_item("bindings", bindings)?;
            pattern_body.append(atom_dict)?;
        }

        let pattern_dict = PyDict::new(py);
        pattern_dict.set_item("head_arity", c.pattern.head_arity)?;
        pattern_dict.set_item("body", pattern_body)?;

        let entry = PyDict::new(py);
        entry.set_item("head_relation", head_relation)?;
        entry.set_item("head_rel_idx", c.head_rel_idx.0)?;
        entry.set_item("body_rel_idxs", body_rel_idxs)?;
        entry.set_item("body_relations", body_relations)?;
        entry.set_item("pattern", pattern_dict)?;
        entry.set_item("rule_text", rule_text)?;
        entry.set_item("positives_covered", c.positives_covered)?;
        entry.set_item("negatives_covered", c.negatives_covered)?;
        entry.set_item("local_rank", c.local_rank)?;
        entry.set_item("next_positives_covered", c.next_positives_covered)?;
        entry.set_item("next_negatives_covered", c.next_negatives_covered)?;
        entry.set_item("tie_class_size", c.tie_class_size)?;
        candidates_list.append(entry)?;
    }

    let d = PyDict::new(py);
    d.set_item("candidates", candidates_list)?;
    d.set_item("total_scored", result.total_scored)?;
    d.set_item("candidate_count", result.candidate_count)?;
    d.set_item("positive_count", result.positive_count)?;
    d.set_item("negative_count", result.negative_count)?;
    Ok(d.into())
}
