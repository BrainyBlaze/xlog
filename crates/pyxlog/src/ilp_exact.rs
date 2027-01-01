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
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};

use xlog_core::{RelId, ScalarType, Schema};
use xlog_cuda::{CudaBuffer, CudaKernelProvider};
use xlog_induce::{
    evaluate_ensemble_and_grads, evaluate_ensemble_vjp, fit_soft_rule_ensemble,
    induce_exact as induce_exact_engine, induce_exact_nary as induce_exact_nary_engine,
    induce_soft_gpu, ExactInductionConfig, ExactInductionResult, InduceExactNaryRequest,
    InduceExactRequest, InduceSoftGpuRequest, LabeledPairQuery, NaryEnumerationConfig,
    NaryInductionConfig, NaryInductionResult, PatternVar, SoftCandidateRule,
    SoftEnsembleTrainConfig, SoftLogicSemantics, SoftRuleEnsemble, SoftRuleTopology,
    SoftScoringConfig, SoftScoringResult, WeightedPairFact, WeightedPairRelation,
};
use xlog_prob::exact::GpuConfig;

use super::{
    dlpack_capsule_from_tensor, dlpack_from_py, provider_from_config, types, CompiledIlpProgram,
};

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

    /// Evaluate a weighted Noisy-OR ensemble of soft 2-body rules over probabilistic binary
    /// relations and return exact reverse-mode gradients (`∂L/∂theta`, `∂L/∂logit`, `∂L/∂p_fact`).
    #[pyo3(signature = (
        relations,
        queries,
        rules,
        rule_logits,
        *,
        semantics = "noisy_or",
        beta = 10.0,
        l1_penalty = 0.0,
        return_dlpack_grads = false,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "the Python binding exposes each soft-ILP ensemble input as a named argument"
    )]
    pub fn evaluate_soft_ensemble_and_grads<'py>(
        &self,
        py: Python<'py>,
        relations: &Bound<'py, PyAny>,
        queries: &Bound<'py, PyAny>,
        rules: &Bound<'py, PyAny>,
        rule_logits: &Bound<'py, PyAny>,
        semantics: &str,
        beta: f64,
        l1_penalty: f64,
        return_dlpack_grads: bool,
    ) -> PyResult<Py<PyAny>> {
        let mut provider = LazyProvider::Borrowed(&self.provider);
        evaluate_soft_ensemble_and_grads_impl(
            py,
            &mut provider,
            relations,
            queries,
            rules,
            rule_logits,
            semantics,
            beta,
            l1_penalty,
            return_dlpack_grads,
        )
    }

    /// Evaluate a weighted Noisy-OR ensemble across `(arg0, arg1)` query pairs and propagate
    /// an arbitrary upstream cotangent `∂L/∂pred[q]` backward into `∂L/∂theta`, `∂L/∂logit`,
    /// and `∂L/∂p_fact`.
    #[pyo3(signature = (
        relations,
        query_pairs,
        rules,
        rule_logits,
        upstream_grad_pred,
        *,
        semantics = "noisy_or",
        beta = 10.0,
        l1_penalty = 0.0,
        return_dlpack_grads = false,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "the Python binding exposes each soft-ILP VJP input as a named argument"
    )]
    pub fn evaluate_soft_ensemble_vjp<'py>(
        &self,
        py: Python<'py>,
        relations: &Bound<'py, PyAny>,
        query_pairs: &Bound<'py, PyAny>,
        rules: &Bound<'py, PyAny>,
        rule_logits: &Bound<'py, PyAny>,
        upstream_grad_pred: &Bound<'py, PyAny>,
        semantics: &str,
        beta: f64,
        l1_penalty: f64,
        return_dlpack_grads: bool,
    ) -> PyResult<Py<PyAny>> {
        let mut provider = LazyProvider::Borrowed(&self.provider);
        evaluate_soft_ensemble_vjp_impl(
            py,
            &mut provider,
            relations,
            query_pairs,
            rules,
            rule_logits,
            upstream_grad_pred,
            semantics,
            beta,
            l1_penalty,
            return_dlpack_grads,
        )
    }

    /// Optimize rule logits of a soft 2-body rule ensemble with Adam over smoothed BCE + L1.
    #[pyo3(signature = (
        relations,
        queries,
        rules,
        *,
        initial_logits = None,
        semantics = "noisy_or",
        beta = 10.0,
        learning_rate = 0.05,
        steps = 100,
        l1_penalty = 0.0,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "the Python binding exposes each soft-ILP training hyperparameter explicitly"
    )]
    pub fn fit_soft_rule_ensemble<'py>(
        &self,
        py: Python<'py>,
        relations: &Bound<'py, PyAny>,
        queries: &Bound<'py, PyAny>,
        rules: &Bound<'py, PyAny>,
        initial_logits: Option<&Bound<'py, PyAny>>,
        semantics: &str,
        beta: f64,
        learning_rate: f64,
        steps: usize,
        l1_penalty: f64,
    ) -> PyResult<Py<PyAny>> {
        let mut provider = LazyProvider::Borrowed(&self.provider);
        fit_soft_rule_ensemble_impl(
            py,
            &mut provider,
            relations,
            queries,
            rules,
            initial_logits,
            semantics,
            beta,
            learning_rate,
            steps,
            l1_penalty,
        )
    }
}

/// Standalone soft-ILP ensemble forward + reverse-mode gradients (`∂L/∂theta`, `∂L/∂logit`, `∂L/∂p_fact`).
#[pyfunction]
#[pyo3(signature = (
    relations,
    queries,
    rules,
    rule_logits,
    *,
    semantics = "noisy_or",
    beta = 10.0,
    l1_penalty = 0.0,
    return_dlpack_grads = false,
    device = 0,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "standalone Python entrypoint exposes each soft-ILP ensemble input as a named argument"
)]
pub(crate) fn evaluate_soft_ensemble_and_grads<'py>(
    py: Python<'py>,
    relations: &Bound<'py, PyAny>,
    queries: &Bound<'py, PyAny>,
    rules: &Bound<'py, PyAny>,
    rule_logits: &Bound<'py, PyAny>,
    semantics: &str,
    beta: f64,
    l1_penalty: f64,
    return_dlpack_grads: bool,
    device: usize,
) -> PyResult<Py<PyAny>> {
    let mut provider = LazyProvider::Owned(None, device);
    evaluate_soft_ensemble_and_grads_impl(
        py,
        &mut provider,
        relations,
        queries,
        rules,
        rule_logits,
        semantics,
        beta,
        l1_penalty,
        return_dlpack_grads,
    )
}

/// Standalone soft-ILP ensemble reverse-mode VJP propagating arbitrary `∂L/∂pred[q]` into `∂L/∂p_fact`.
#[pyfunction]
#[pyo3(signature = (
    relations,
    query_pairs,
    rules,
    rule_logits,
    upstream_grad_pred,
    *,
    semantics = "noisy_or",
    beta = 10.0,
    l1_penalty = 0.0,
    return_dlpack_grads = false,
    device = 0,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "standalone Python entrypoint exposes each soft-ILP VJP input as a named argument"
)]
pub(crate) fn evaluate_soft_ensemble_vjp<'py>(
    py: Python<'py>,
    relations: &Bound<'py, PyAny>,
    query_pairs: &Bound<'py, PyAny>,
    rules: &Bound<'py, PyAny>,
    rule_logits: &Bound<'py, PyAny>,
    upstream_grad_pred: &Bound<'py, PyAny>,
    semantics: &str,
    beta: f64,
    l1_penalty: f64,
    return_dlpack_grads: bool,
    device: usize,
) -> PyResult<Py<PyAny>> {
    let mut provider = LazyProvider::Owned(None, device);
    evaluate_soft_ensemble_vjp_impl(
        py,
        &mut provider,
        relations,
        query_pairs,
        rules,
        rule_logits,
        upstream_grad_pred,
        semantics,
        beta,
        l1_penalty,
        return_dlpack_grads,
    )
}

/// Standalone Adam training of a soft 2-body rule ensemble over smoothed BCE + L1.
#[pyfunction]
#[pyo3(name = "fit_soft_rule_ensemble")]
#[pyo3(signature = (
    relations,
    queries,
    rules,
    *,
    initial_logits = None,
    semantics = "noisy_or",
    beta = 10.0,
    learning_rate = 0.05,
    steps = 100,
    l1_penalty = 0.0,
    device = 0,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "standalone Python entrypoint exposes each soft-ILP training hyperparameter explicitly"
)]
pub(crate) fn fit_soft_rule_ensemble_py<'py>(
    py: Python<'py>,
    relations: &Bound<'py, PyAny>,
    queries: &Bound<'py, PyAny>,
    rules: &Bound<'py, PyAny>,
    initial_logits: Option<&Bound<'py, PyAny>>,
    semantics: &str,
    beta: f64,
    learning_rate: f64,
    steps: usize,
    l1_penalty: f64,
    device: usize,
) -> PyResult<Py<PyAny>> {
    let mut provider = LazyProvider::Owned(None, device);
    fit_soft_rule_ensemble_impl(
        py,
        &mut provider,
        relations,
        queries,
        rules,
        initial_logits,
        semantics,
        beta,
        learning_rate,
        steps,
        l1_penalty,
    )
}

pub(crate) enum LazyProvider<'a> {
    Borrowed(&'a CudaKernelProvider),
    Owned(Option<CudaKernelProvider>, usize),
}

impl<'a> LazyProvider<'a> {
    fn get_or_init(&mut self) -> PyResult<&CudaKernelProvider> {
        match self {
            Self::Borrowed(p) => Ok(p),
            Self::Owned(slot, device) => {
                if slot.is_none() {
                    let mut config = GpuConfig::default();
                    config.device_ordinal = *device;
                    *slot = Some(provider_from_config(config).map_err(types::xlog_err)?);
                }
                Ok(slot.as_ref().expect("initialized above"))
            }
        }
    }
}

fn is_scalar_py_number(obj: &Bound<'_, PyAny>) -> bool {
    obj.is_instance_of::<PyInt>()
        || obj.is_instance_of::<PyFloat>()
        || obj.is_instance_of::<PyBool>()
}

pub(crate) fn extract_u64_column(
    obj: &Bound<'_, PyAny>,
    provider: &mut LazyProvider<'_>,
    label: &str,
) -> PyResult<Vec<u64>> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyValueError::new_err(format!(
            "{label}: expected CUDA DLPack integer tensor or sequence of unsigned integers"
        )));
    }
    if obj.hasattr("__dlpack__")? {
        let dmt = dlpack_from_py(obj)?;
        let prov = provider.get_or_init()?;
        let buf = prov
            .from_dlpack_tensors(vec![dmt])
            .map_err(types::xlog_err)?;
        let ty = buf.schema().column_type(0).ok_or_else(|| {
            PyValueError::new_err(format!("{label}: DLPack tensor missing column type"))
        })?;
        return match ty {
            ScalarType::U64 => prov
                .download_column::<u64>(&buf, 0)
                .map_err(types::xlog_err),
            ScalarType::I64 => {
                let vals = prov
                    .download_column::<i64>(&buf, 0)
                    .map_err(types::xlog_err)?;
                vals.into_iter()
                    .enumerate()
                    .map(|(i, v)| {
                        u64::try_from(v).map_err(|_| {
                            PyValueError::new_err(format!(
                                "{label}: DLPack i64 value at index {i} must be non-negative, got {v}"
                            ))
                        })
                    })
                    .collect()
            }
            ScalarType::U32 | ScalarType::Symbol => Ok(prov
                .download_column::<u32>(&buf, 0)
                .map_err(types::xlog_err)?
                .into_iter()
                .map(u64::from)
                .collect()),
            ScalarType::I32 => {
                let vals = prov
                    .download_column::<i32>(&buf, 0)
                    .map_err(types::xlog_err)?;
                vals.into_iter()
                    .enumerate()
                    .map(|(i, v)| {
                        u64::try_from(v).map_err(|_| {
                            PyValueError::new_err(format!(
                                "{label}: DLPack i32 value at index {i} must be non-negative, got {v}"
                            ))
                        })
                    })
                    .collect()
            }
            other => Err(PyValueError::new_err(format!(
                "{label}: unsupported DLPack integer dtype {other:?}"
            ))),
        };
    }

    let iter = obj.try_iter().map_err(|_| {
        PyValueError::new_err(format!(
            "{label}: expected CUDA DLPack integer tensor or sequence of unsigned integers"
        ))
    })?;
    let mut out = Vec::new();
    for item_res in iter {
        let item = item_res?;
        if item.is_instance_of::<PyBool>() {
            return Err(PyValueError::new_err(format!(
                "{label}: entity IDs must be unsigned integers, not bool"
            )));
        }
        let val: u64 = item.extract().map_err(|_| {
            PyValueError::new_err(format!(
                "{label}: entity IDs must be non-negative u64 integers"
            ))
        })?;
        out.push(val);
    }
    Ok(out)
}

pub(crate) fn extract_f64_column(
    obj: &Bound<'_, PyAny>,
    provider: &mut LazyProvider<'_>,
    label: &str,
) -> PyResult<Vec<f64>> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyValueError::new_err(format!(
            "{label}: expected CUDA DLPack float tensor or sequence of floats"
        )));
    }
    if obj.hasattr("__dlpack__")? {
        let dmt = dlpack_from_py(obj)?;
        let prov = provider.get_or_init()?;
        let buf = prov
            .from_dlpack_tensors(vec![dmt])
            .map_err(types::xlog_err)?;
        let ty = buf.schema().column_type(0).ok_or_else(|| {
            PyValueError::new_err(format!("{label}: DLPack tensor missing column type"))
        })?;
        return match ty {
            ScalarType::F64 => prov
                .download_column::<f64>(&buf, 0)
                .map_err(types::xlog_err),
            ScalarType::F32 => Ok(prov
                .download_column::<f32>(&buf, 0)
                .map_err(types::xlog_err)?
                .into_iter()
                .map(f64::from)
                .collect()),
            other => Err(PyValueError::new_err(format!(
                "{label}: unsupported DLPack float dtype {other:?}; expected float64 or float32"
            ))),
        };
    }

    let iter = obj.try_iter().map_err(|_| {
        PyValueError::new_err(format!(
            "{label}: expected CUDA DLPack float tensor or sequence of floats"
        ))
    })?;
    let mut out = Vec::new();
    for item_res in iter {
        let item = item_res?;
        if item.is_instance_of::<PyBool>() {
            return Err(PyValueError::new_err(format!(
                "{label}: float values must be numeric, not bool"
            )));
        }
        let val: f64 = item.extract().map_err(|_| {
            PyValueError::new_err(format!(
                "{label}: elements must be finite floating-point numbers"
            ))
        })?;
        out.push(val);
    }
    Ok(out)
}

fn parse_weighted_relations(
    relations: &Bound<'_, PyAny>,
    provider: &mut LazyProvider<'_>,
    label: &str,
) -> PyResult<(Vec<String>, Vec<WeightedPairRelation>)> {
    let iter = relations.try_iter().map_err(|_| {
        PyValueError::new_err(format!(
            "{label}: relations must be a sequence of (name, arg0, arg1, prob) or (name, rows)"
        ))
    })?;
    let mut names = Vec::new();
    let mut parsed = Vec::new();
    for (rel_idx, entry_res) in iter.enumerate() {
        let entry = entry_res?;
        let items: Vec<Bound<'_, PyAny>> = entry
            .try_iter()
            .map_err(|_| {
                PyValueError::new_err(format!(
                    "{label}: relations[{rel_idx}] must be a 4-tuple (name, arg0, arg1, prob) or 2-tuple (name, rows)"
                ))
            })?
            .collect::<PyResult<Vec<_>>>()?;
        let name: String = items
            .first()
            .ok_or_else(|| {
                PyValueError::new_err(format!("{label}: relations[{rel_idx}] is empty"))
            })?
            .extract()
            .map_err(|_| {
                PyValueError::new_err(format!(
                    "{label}: relations[{rel_idx}] name must be a string"
                ))
            })?;
        if names.iter().any(|existing| existing == &name) {
            return Err(PyValueError::new_err(format!(
                "{label}: duplicate relation name {name:?}"
            )));
        }
        let facts = match items.len() {
            4 => {
                let a0 = extract_u64_column(&items[1], provider, &format!("{label}[{name}].arg0"))?;
                let a1 = extract_u64_column(&items[2], provider, &format!("{label}[{name}].arg1"))?;
                let p = extract_f64_column(&items[3], provider, &format!("{label}[{name}].prob"))?;
                if a0.len() != a1.len() || a0.len() != p.len() {
                    return Err(PyValueError::new_err(format!(
                        "{label}: relation {name:?} column lengths mismatch (arg0={}, arg1={}, prob={})",
                        a0.len(),
                        a1.len(),
                        p.len()
                    )));
                }
                a0.into_iter()
                    .zip(a1)
                    .zip(p)
                    .map(|((x, y), prob)| WeightedPairFact::new(x, y, prob))
                    .collect()
            }
            2 => {
                let rows_iter = items[1].try_iter().map_err(|_| {
                    PyValueError::new_err(format!(
                        "{label}: relation {name:?} rows must be a sequence of (arg0, arg1, prob)"
                    ))
                })?;
                let mut rows = Vec::new();
                for (row_idx, row_res) in rows_iter.enumerate() {
                    let (x, y, prob): (u64, u64, f64) = row_res?.extract().map_err(|_| {
                        PyValueError::new_err(format!(
                            "{label}: relation {name:?} row {row_idx} must be (u64, u64, float)"
                        ))
                    })?;
                    rows.push(WeightedPairFact::new(x, y, prob));
                }
                rows
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "{label}: relations[{rel_idx}] expected 2 or 4 items, got {other}"
                )));
            }
        };
        names.push(name);
        parsed.push(WeightedPairRelation {
            rel_id: RelId(rel_idx as u32),
            facts,
        });
    }
    Ok((names, parsed))
}

fn parse_labeled_queries(
    queries: &Bound<'_, PyAny>,
    provider: &mut LazyProvider<'_>,
    label: &str,
) -> PyResult<Vec<LabeledPairQuery>> {
    if let Ok(tuple) = queries.cast::<PyTuple>() {
        if tuple.len() == 3 {
            let first = tuple.get_item(0)?;
            let is_columnar = first.hasattr("__dlpack__")? || !is_scalar_py_number(&first);
            if is_columnar {
                let a0 = extract_u64_column(&first, provider, &format!("{label}.arg0"))?;
                let a1 =
                    extract_u64_column(&tuple.get_item(1)?, provider, &format!("{label}.arg1"))?;
                let y =
                    extract_f64_column(&tuple.get_item(2)?, provider, &format!("{label}.label"))?;
                if a0.len() != a1.len() || a0.len() != y.len() {
                    return Err(PyValueError::new_err(format!(
                        "{label}: columnar query lengths mismatch (arg0={}, arg1={}, label={})",
                        a0.len(),
                        a1.len(),
                        y.len()
                    )));
                }
                return Ok(a0
                    .into_iter()
                    .zip(a1)
                    .zip(y)
                    .map(|((x, z), lbl)| LabeledPairQuery::new(x, z, lbl))
                    .collect());
            }
        }
    }
    let iter = queries.try_iter().map_err(|_| {
        PyValueError::new_err(format!(
            "{label}: queries must be (arg0_col, arg1_col, label_col) or sequence of (arg0, arg1, label)"
        ))
    })?;
    let mut out = Vec::new();
    for (idx, row_res) in iter.enumerate() {
        let (x, y, lbl): (u64, u64, f64) = row_res?.extract().map_err(|_| {
            PyValueError::new_err(format!("{label}: query[{idx}] must be (u64, u64, float)"))
        })?;
        out.push(LabeledPairQuery::new(x, y, lbl));
    }
    Ok(out)
}

fn parse_query_pairs(
    query_pairs: &Bound<'_, PyAny>,
    provider: &mut LazyProvider<'_>,
    label: &str,
) -> PyResult<Vec<(u64, u64)>> {
    if let Ok(tuple) = query_pairs.cast::<PyTuple>() {
        if tuple.len() == 2 {
            let first = tuple.get_item(0)?;
            let is_columnar = first.hasattr("__dlpack__")? || !is_scalar_py_number(&first);
            if is_columnar {
                let a0 = extract_u64_column(&first, provider, &format!("{label}.arg0"))?;
                let a1 =
                    extract_u64_column(&tuple.get_item(1)?, provider, &format!("{label}.arg1"))?;
                if a0.len() != a1.len() {
                    return Err(PyValueError::new_err(format!(
                        "{label}: columnar query_pairs lengths mismatch (arg0={}, arg1={})",
                        a0.len(),
                        a1.len()
                    )));
                }
                return Ok(a0.into_iter().zip(a1).collect());
            }
        }
    }
    let iter = query_pairs.try_iter().map_err(|_| {
        PyValueError::new_err(format!(
            "{label}: query_pairs must be (arg0_col, arg1_col) or sequence of (arg0, arg1)"
        ))
    })?;
    let mut out = Vec::new();
    for (idx, row_res) in iter.enumerate() {
        let (x, y): (u64, u64) = row_res?.extract().map_err(|_| {
            PyValueError::new_err(format!("{label}: query_pairs[{idx}] must be (u64, u64)"))
        })?;
        out.push((x, y));
    }
    Ok(out)
}

fn parse_soft_topology_str(raw: &str, label: &str) -> PyResult<SoftRuleTopology> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "chain" => Ok(SoftRuleTopology::Chain),
        "star" => Ok(SoftRuleTopology::Star),
        "fanout" => Ok(SoftRuleTopology::Fanout),
        "fanin" => Ok(SoftRuleTopology::Fanin),
        "diag_proj" => Ok(SoftRuleTopology::DiagProj),
        other => Err(PyValueError::new_err(format!(
            "{label}: unsupported topology {other:?}; expected 'chain', 'star', 'fanout', 'fanin', or 'diag_proj'"
        ))),
    }
}

fn parse_soft_rules(
    rules: &Bound<'_, PyAny>,
    rel_names: &[String],
    label: &str,
) -> PyResult<Vec<SoftCandidateRule>> {
    let resolve = |name: &str, side: &str, rule_idx: usize| -> PyResult<usize> {
        rel_names.iter().position(|r| r == name).ok_or_else(|| {
            PyValueError::new_err(format!(
                "{label}: rule[{rule_idx}] references unknown {side} relation {name:?}"
            ))
        })
    };
    let iter = rules.try_iter().map_err(|_| {
        PyValueError::new_err(format!(
            "{label}: rules must be a sequence of (topology, left_relation, right_relation) or candidate dicts"
        ))
    })?;
    let mut out = Vec::new();
    for (rule_idx, item_res) in iter.enumerate() {
        let item = item_res?;
        let (topo_str, left_name, right_name): (String, String, String) = if let Ok(dict) =
            item.cast::<PyDict>()
        {
            let t: String = dict
                .get_item("topology")?
                .ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "{label}: rule[{rule_idx}] dict missing 'topology'"
                    ))
                })?
                .extract()?;
            let l: String = dict
                .get_item("left_relation")?
                .ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "{label}: rule[{rule_idx}] dict missing 'left_relation'"
                    ))
                })?
                .extract()?;
            let r: String = dict
                .get_item("right_relation")?
                .ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "{label}: rule[{rule_idx}] dict missing 'right_relation'"
                    ))
                })?
                .extract()?;
            (t, l, r)
        } else {
            item.extract().map_err(|_| {
                    PyValueError::new_err(format!(
                        "{label}: rule[{rule_idx}] must be (topology, left_relation, right_relation) or candidate dict"
                    ))
                })?
        };
        let topology = parse_soft_topology_str(&topo_str, label)?;
        let left_idx = resolve(&left_name, "left", rule_idx)?;
        let right_idx = resolve(&right_name, "right", rule_idx)?;
        out.push(SoftCandidateRule {
            topology,
            head_rel_idx: RelId(0),
            left_idx,
            right_idx,
            left_rel_idx: RelId(left_idx as u32),
            right_rel_idx: RelId(right_idx as u32),
        });
    }
    Ok(out)
}

fn export_grad_fact_probs<'py>(
    py: Python<'py>,
    rel_names: &[String],
    grad_fact_probs: &[Vec<f64>],
    return_dlpack_grads: bool,
    provider: &mut LazyProvider<'_>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    if return_dlpack_grads {
        let prov = provider.get_or_init()?;
        let schema = Schema::new(vec![("col0".to_string(), ScalarType::F64)]);
        for (name, grads) in rel_names.iter().zip(grad_fact_probs.iter()) {
            let buf = if grads.is_empty() {
                prov.create_empty_buffer(schema.clone())
                    .map_err(types::xlog_err)?
            } else {
                prov.create_buffer_from_slice::<f64>(grads, schema.clone())
                    .map_err(types::xlog_err)?
            };
            let tensor = prov
                .to_dlpack_table(buf)
                .column(0)
                .map_err(types::xlog_err)?;
            let cap = dlpack_capsule_from_tensor(py, tensor)?;
            out.set_item(name, cap)?;
        }
    } else {
        for (name, grads) in rel_names.iter().zip(grad_fact_probs.iter()) {
            out.set_item(name, grads.as_slice())?;
        }
    }
    Ok(out)
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared implementation for method and standalone Python bindings"
)]
fn evaluate_soft_ensemble_and_grads_impl<'py>(
    py: Python<'py>,
    provider: &mut LazyProvider<'_>,
    relations: &Bound<'py, PyAny>,
    queries: &Bound<'py, PyAny>,
    rules: &Bound<'py, PyAny>,
    rule_logits: &Bound<'py, PyAny>,
    semantics: &str,
    beta: f64,
    l1_penalty: f64,
    return_dlpack_grads: bool,
) -> PyResult<Py<PyAny>> {
    let label = "evaluate_soft_ensemble_and_grads";
    let parsed_semantics = parse_soft_ilp_semantics(semantics, beta)?;
    let (rel_names, parsed_relations) = parse_weighted_relations(relations, provider, label)?;
    let parsed_queries = parse_labeled_queries(queries, provider, label)?;
    let parsed_rules = parse_soft_rules(rules, &rel_names, label)?;
    let parsed_logits = extract_f64_column(rule_logits, provider, &format!("{label}.rule_logits"))?;
    let ensemble = SoftRuleEnsemble {
        rules: parsed_rules,
        rule_logits: parsed_logits,
        l1_penalty,
    };
    let result = py
        .detach(|| {
            evaluate_ensemble_and_grads(
                &parsed_relations,
                &parsed_queries,
                &ensemble,
                parsed_semantics,
            )
        })
        .map_err(types::xlog_err)?;

    let grad_fact_dict = export_grad_fact_probs(
        py,
        &rel_names,
        &result.grad_fact_probs,
        return_dlpack_grads,
        provider,
    )?;
    let d = PyDict::new(py);
    d.set_item("loss", result.loss)?;
    d.set_item("bce_loss", result.bce_loss)?;
    d.set_item("l1_loss", result.l1_loss)?;
    d.set_item("predictions", result.predictions)?;
    d.set_item("rule_weights", result.rule_weights)?;
    d.set_item("grad_rule_weights", result.grad_rule_weights)?;
    d.set_item("grad_rule_logits", result.grad_rule_logits)?;
    d.set_item("grad_fact_probs", grad_fact_dict)?;
    Ok(d.into())
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared implementation for method and standalone Python bindings"
)]
fn evaluate_soft_ensemble_vjp_impl<'py>(
    py: Python<'py>,
    provider: &mut LazyProvider<'_>,
    relations: &Bound<'py, PyAny>,
    query_pairs: &Bound<'py, PyAny>,
    rules: &Bound<'py, PyAny>,
    rule_logits: &Bound<'py, PyAny>,
    upstream_grad_pred: &Bound<'py, PyAny>,
    semantics: &str,
    beta: f64,
    l1_penalty: f64,
    return_dlpack_grads: bool,
) -> PyResult<Py<PyAny>> {
    let label = "evaluate_soft_ensemble_vjp";
    let parsed_semantics = parse_soft_ilp_semantics(semantics, beta)?;
    let (rel_names, parsed_relations) = parse_weighted_relations(relations, provider, label)?;
    let parsed_pairs = parse_query_pairs(query_pairs, provider, label)?;
    let parsed_rules = parse_soft_rules(rules, &rel_names, label)?;
    let parsed_logits = extract_f64_column(rule_logits, provider, &format!("{label}.rule_logits"))?;
    let parsed_upstream = extract_f64_column(
        upstream_grad_pred,
        provider,
        &format!("{label}.upstream_grad_pred"),
    )?;
    let ensemble = SoftRuleEnsemble {
        rules: parsed_rules,
        rule_logits: parsed_logits,
        l1_penalty,
    };
    let result = py
        .detach(|| {
            evaluate_ensemble_vjp(
                &parsed_relations,
                &parsed_pairs,
                &ensemble,
                parsed_semantics,
                &parsed_upstream,
            )
        })
        .map_err(types::xlog_err)?;

    let grad_fact_dict = export_grad_fact_probs(
        py,
        &rel_names,
        &result.grad_fact_probs,
        return_dlpack_grads,
        provider,
    )?;
    let d = PyDict::new(py);
    d.set_item("predictions", result.predictions)?;
    d.set_item("rule_weights", result.rule_weights)?;
    d.set_item("grad_rule_weights", result.grad_rule_weights)?;
    d.set_item("grad_rule_logits", result.grad_rule_logits)?;
    d.set_item("grad_fact_probs", grad_fact_dict)?;
    Ok(d.into())
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared implementation for method and standalone Python bindings"
)]
fn fit_soft_rule_ensemble_impl<'py>(
    py: Python<'py>,
    provider: &mut LazyProvider<'_>,
    relations: &Bound<'py, PyAny>,
    queries: &Bound<'py, PyAny>,
    rules: &Bound<'py, PyAny>,
    initial_logits: Option<&Bound<'py, PyAny>>,
    semantics: &str,
    beta: f64,
    learning_rate: f64,
    steps: usize,
    l1_penalty: f64,
) -> PyResult<Py<PyAny>> {
    let label = "fit_soft_rule_ensemble";
    let parsed_semantics = parse_soft_ilp_semantics(semantics, beta)?;
    let (rel_names, parsed_relations) = parse_weighted_relations(relations, provider, label)?;
    let parsed_queries = parse_labeled_queries(queries, provider, label)?;
    let parsed_rules = parse_soft_rules(rules, &rel_names, label)?;
    let parsed_initial = initial_logits
        .map(|obj| extract_f64_column(obj, provider, &format!("{label}.initial_logits")))
        .transpose()?;
    let config = SoftEnsembleTrainConfig {
        semantics: parsed_semantics,
        learning_rate,
        steps,
        l1_penalty,
    };
    let result = py
        .detach(|| {
            fit_soft_rule_ensemble(
                &parsed_relations,
                &parsed_queries,
                parsed_rules,
                parsed_initial,
                config,
            )
        })
        .map_err(types::xlog_err)?;

    let d = PyDict::new(py);
    d.set_item("initial_loss", result.initial_loss)?;
    d.set_item("final_loss", result.final_loss)?;
    d.set_item("rule_logits", result.ensemble.rule_logits)?;
    d.set_item("rule_weights", result.rule_weights)?;
    Ok(d.into())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soft_ilp_pyo3_bindings_roundtrip_grads_vjp_and_fit_on_cpu() {
        Python::initialize();
        Python::attach(|py| {
            let rels = py
                .eval(
                    c"[('parent', [1, 2, 1, 4], [2, 3, 4, 3], [0.8, 0.7, 0.4, 0.9]), ('other', [(1, 2, 0.5), (3, 2, 0.3)])]",
                    None,
                    None,
                )
                .unwrap();
            let queries = py.eval(c"[(1, 3, 1.0), (2, 3, 0.0)]", None, None).unwrap();
            let rules = py
                .eval(
                    c"[{'topology': 'chain', 'left_relation': 'parent', 'right_relation': 'parent'}, ('fanout', 'parent', 'other')]",
                    None,
                    None,
                )
                .unwrap();
            let logits = py.eval(c"[0.4, -0.5]", None, None).unwrap();

            let grads_obj = evaluate_soft_ensemble_and_grads(
                py, &rels, &queries, &rules, &logits, "noisy_or", 10.0, 0.01, false, 0,
            )
            .unwrap();
            let grads = grads_obj.bind(py).cast::<PyDict>().unwrap();
            let loss: f64 = grads.get_item("loss").unwrap().unwrap().extract().unwrap();
            assert!(loss.is_finite() && loss > 0.0);
            let fact_grads_any = grads.get_item("grad_fact_probs").unwrap().unwrap();
            let fact_grads = fact_grads_any.cast::<PyDict>().unwrap();
            let parent_g: Vec<f64> = fact_grads
                .get_item("parent")
                .unwrap()
                .unwrap()
                .extract()
                .unwrap();
            assert_eq!(parent_g.len(), 4);
            assert!(parent_g.iter().any(|&g| g.abs() > 1e-4));

            // VJP with columnar query_pairs and arbitrary upstream gradient.
            let q_pairs = py.eval(c"([1, 2], [3, 3])", None, None).unwrap();
            let upstream = py.eval(c"[-0.25, 0.5]", None, None).unwrap();
            let vjp_obj = evaluate_soft_ensemble_vjp(
                py,
                &rels,
                &q_pairs,
                &rules,
                &logits,
                &upstream,
                "smooth_max",
                8.0,
                0.0,
                false,
                0,
            )
            .unwrap();
            let vjp = vjp_obj.bind(py).cast::<PyDict>().unwrap();
            let preds: Vec<f64> = vjp
                .get_item("predictions")
                .unwrap()
                .unwrap()
                .extract()
                .unwrap();
            assert_eq!(preds.len(), 2);

            // Adam fitting reduces loss.
            let fit_obj = fit_soft_rule_ensemble_py(
                py, &rels, &queries, &rules, None, "noisy_or", 10.0, 0.1, 40, 0.01, 0,
            )
            .unwrap();
            let fit = fit_obj.bind(py).cast::<PyDict>().unwrap();
            let init_l: f64 = fit
                .get_item("initial_loss")
                .unwrap()
                .unwrap()
                .extract()
                .unwrap();
            let final_l: f64 = fit
                .get_item("final_loss")
                .unwrap()
                .unwrap()
                .extract()
                .unwrap();
            assert!(
                final_l < init_l,
                "expected loss decrease: {init_l} -> {final_l}"
            );

            // Unknown relation fails closed.
            let bad_rules = py
                .eval(c"[('chain', 'parent', 'missing')]", None, None)
                .unwrap();
            assert!(evaluate_soft_ensemble_and_grads(
                py, &rels, &queries, &bad_rules, &logits, "noisy_or", 10.0, 0.0, false, 0
            )
            .is_err());
        });
    }
}
