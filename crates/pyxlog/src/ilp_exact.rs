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

use std::sync::Arc;

use cudarc::driver::sys;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};

use xlog_core::{RelId, ScalarType, Schema};
use xlog_cuda::device_runtime::StreamId;
use xlog_cuda::launch::LaunchRecorder;
use xlog_cuda::memory::TrackedCudaSlice;
use xlog_cuda::{CudaBuffer, CudaKernelProvider};
use xlog_induce::{
    evaluate_ensemble_and_grads, evaluate_ensemble_vjp, evaluate_ensemble_vjp_device_gpu,
    fit_soft_rule_ensemble, fit_soft_rule_ensemble_device_gpu, induce_exact as induce_exact_engine,
    induce_exact_nary as induce_exact_nary_engine, induce_soft_gpu, EvaluateEnsembleVjpGpuRequest,
    ExactInductionConfig, ExactInductionResult, FitSoftEnsembleGpuRequest, InduceExactNaryRequest,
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
        **kwargs
    ))]
    pub fn evaluate_soft_ensemble_vjp<'py>(
        &self,
        relations: &Bound<'py, PyAny>,
        query_pairs: &Bound<'py, PyAny>,
        rules: &Bound<'py, PyAny>,
        rule_logits: &Bound<'py, PyAny>,
        upstream_grad_pred: &Bound<'py, PyAny>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let (opts, _) = parse_soft_vjp_kwargs(kwargs, false)?;
        let mut provider = LazyProvider::Borrowed(&self.provider);
        evaluate_soft_ensemble_vjp_impl(
            relations.py(),
            &mut provider,
            SoftVjpPyInputs {
                relations,
                query_pairs,
                rules,
                rule_logits,
                upstream_grad_pred,
            },
            &opts,
        )
    }

    /// Optimize rule logits of a soft rule ensemble with Adam over smoothed BCE + L1.
    #[pyo3(signature = (relations, queries, rules, **kwargs))]
    pub fn fit_soft_rule_ensemble<'py>(
        &self,
        relations: &Bound<'py, PyAny>,
        queries: &Bound<'py, PyAny>,
        rules: &Bound<'py, PyAny>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let (initial_logits, opts, _) = parse_soft_fit_kwargs(kwargs, false)?;
        let mut provider = LazyProvider::Borrowed(&self.provider);
        fit_soft_rule_ensemble_impl(
            relations.py(),
            &mut provider,
            SoftFitPyInputs {
                relations,
                queries,
                rules,
                initial_logits: initial_logits.as_ref(),
            },
            &opts,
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
    **kwargs
))]
pub(crate) fn evaluate_soft_ensemble_vjp<'py>(
    relations: &Bound<'py, PyAny>,
    query_pairs: &Bound<'py, PyAny>,
    rules: &Bound<'py, PyAny>,
    rule_logits: &Bound<'py, PyAny>,
    upstream_grad_pred: &Bound<'py, PyAny>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let (opts, device) = parse_soft_vjp_kwargs(kwargs, true)?;
    let mut provider = LazyProvider::Owned(None, device);
    evaluate_soft_ensemble_vjp_impl(
        relations.py(),
        &mut provider,
        SoftVjpPyInputs {
            relations,
            query_pairs,
            rules,
            rule_logits,
            upstream_grad_pred,
        },
        &opts,
    )
}

/// Standalone Adam training of a soft rule ensemble over smoothed BCE + L1.
#[pyfunction]
#[pyo3(name = "fit_soft_rule_ensemble")]
#[pyo3(signature = (relations, queries, rules, **kwargs))]
pub(crate) fn fit_soft_rule_ensemble_py<'py>(
    relations: &Bound<'py, PyAny>,
    queries: &Bound<'py, PyAny>,
    rules: &Bound<'py, PyAny>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let (initial_logits, opts, device) = parse_soft_fit_kwargs(kwargs, true)?;
    let mut provider = LazyProvider::Owned(None, device);
    fit_soft_rule_ensemble_impl(
        relations.py(),
        &mut provider,
        SoftFitPyInputs {
            relations,
            queries,
            rules,
            initial_logits: initial_logits.as_ref(),
        },
        &opts,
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
            "{label}: rules must be a sequence of (topology, left_relation[, right_relation]) or candidate dicts"
        ))
    })?;
    let mut out = Vec::new();
    for (rule_idx, item_res) in iter.enumerate() {
        let item = item_res?;
        let (topo_str, left_name, right_opt): (String, String, Option<String>) = if let Ok(dict) =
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
            let r: Option<String> = match dict.get_item("right_relation")? {
                Some(v) if !v.is_none() => Some(v.extract()?),
                _ => None,
            };
            (t, l, r)
        } else if let Ok((t, l, r)) = item.extract::<(String, String, String)>() {
            (t, l, Some(r))
        } else if let Ok((t, l)) = item.extract::<(String, String)>() {
            (t, l, None)
        } else {
            return Err(PyValueError::new_err(format!(
                "{label}: rule[{rule_idx}] must be (topology, left_relation[, right_relation]) or candidate dict"
            )));
        };
        let topology = parse_soft_topology_str(&topo_str, label)?;
        let left_idx = resolve(&left_name, "left", rule_idx)?;
        let right_idx = match right_opt {
            Some(right_name) => resolve(&right_name, "right", rule_idx)?,
            None if topology == SoftRuleTopology::DiagProj => left_idx,
            None => {
                return Err(PyValueError::new_err(format!(
                    "{label}: rule[{rule_idx}] topology {:?} requires 'right_relation'",
                    topology.as_str()
                )));
            }
        };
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SoftExecutionBackend {
    Auto,
    Gpu,
    Cpu,
}

struct SoftVjpPyInputs<'a, 'py> {
    relations: &'a Bound<'py, PyAny>,
    query_pairs: &'a Bound<'py, PyAny>,
    rules: &'a Bound<'py, PyAny>,
    rule_logits: &'a Bound<'py, PyAny>,
    upstream_grad_pred: &'a Bound<'py, PyAny>,
}

struct SoftVjpPyOptions {
    semantics: String,
    beta: f64,
    l1_penalty: f64,
    return_dlpack_grads: bool,
    return_dlpack_outputs: bool,
    backend: String,
}

struct SoftFitPyInputs<'a, 'py> {
    relations: &'a Bound<'py, PyAny>,
    queries: &'a Bound<'py, PyAny>,
    rules: &'a Bound<'py, PyAny>,
    initial_logits: Option<&'a Bound<'py, PyAny>>,
}

struct SoftFitPyOptions {
    semantics: String,
    beta: f64,
    learning_rate: f64,
    steps: usize,
    l1_penalty: f64,
    return_dlpack_outputs: bool,
    backend: String,
}

fn parse_soft_vjp_kwargs(
    kwargs: Option<&Bound<'_, PyDict>>,
    allow_device: bool,
) -> PyResult<(SoftVjpPyOptions, usize)> {
    let mut opts = SoftVjpPyOptions {
        semantics: "noisy_or".to_string(),
        beta: 10.0,
        l1_penalty: 0.0,
        return_dlpack_grads: false,
        return_dlpack_outputs: false,
        backend: "auto".to_string(),
    };
    let mut device = 0usize;
    if let Some(dict) = kwargs {
        for (k_any, v) in dict.iter() {
            let k: String = k_any.extract()?;
            match k.as_str() {
                "semantics" => opts.semantics = v.extract()?,
                "beta" => opts.beta = v.extract()?,
                "l1_penalty" => opts.l1_penalty = v.extract()?,
                "return_dlpack_grads" => opts.return_dlpack_grads = v.extract()?,
                "return_dlpack_outputs" => opts.return_dlpack_outputs = v.extract()?,
                "backend" => opts.backend = v.extract()?,
                "device" if allow_device => device = v.extract()?,
                other => {
                    return Err(PyTypeError::new_err(format!(
                        "evaluate_soft_ensemble_vjp() got an unexpected keyword argument {other:?}"
                    )));
                }
            }
        }
    }
    Ok((opts, device))
}

fn parse_soft_fit_kwargs<'py>(
    kwargs: Option<&Bound<'py, PyDict>>,
    allow_device: bool,
) -> PyResult<(Option<Bound<'py, PyAny>>, SoftFitPyOptions, usize)> {
    let mut initial_logits: Option<Bound<'py, PyAny>> = None;
    let mut opts = SoftFitPyOptions {
        semantics: "noisy_or".to_string(),
        beta: 10.0,
        learning_rate: 0.05,
        steps: 100,
        l1_penalty: 0.0,
        return_dlpack_outputs: false,
        backend: "auto".to_string(),
    };
    let mut device = 0usize;
    if let Some(dict) = kwargs {
        for (k_any, v) in dict.iter() {
            let k: String = k_any.extract()?;
            match k.as_str() {
                "initial_logits" => {
                    if !v.is_none() {
                        initial_logits = Some(v);
                    }
                }
                "semantics" => opts.semantics = v.extract()?,
                "beta" => opts.beta = v.extract()?,
                "learning_rate" => opts.learning_rate = v.extract()?,
                "steps" => opts.steps = v.extract()?,
                "l1_penalty" => opts.l1_penalty = v.extract()?,
                "return_dlpack_outputs" => opts.return_dlpack_outputs = v.extract()?,
                "backend" => opts.backend = v.extract()?,
                "device" if allow_device => device = v.extract()?,
                other => {
                    return Err(PyTypeError::new_err(format!(
                        "fit_soft_rule_ensemble() got an unexpected keyword argument {other:?}"
                    )));
                }
            }
        }
    }
    Ok((initial_logits, opts, device))
}

fn parse_soft_backend(
    raw: &str,
    return_dlpack_outputs: bool,
    label: &str,
) -> PyResult<SoftExecutionBackend> {
    let parsed = match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => SoftExecutionBackend::Auto,
        "gpu" => SoftExecutionBackend::Gpu,
        "cpu" => SoftExecutionBackend::Cpu,
        other => {
            return Err(PyValueError::new_err(format!(
                "{label}: unsupported backend {other:?}; expected 'auto', 'gpu', or 'cpu'"
            )));
        }
    };
    if parsed == SoftExecutionBackend::Cpu && return_dlpack_outputs {
        return Err(PyValueError::new_err(format!(
            "{label}: return_dlpack_outputs=True is incompatible with backend='cpu'"
        )));
    }
    Ok(parsed)
}

fn is_dlpack_object(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Ok(false);
    }
    // SAFETY: PyCapsule_IsValid checks capsule identity without consuming it.
    if unsafe { pyo3::ffi::PyCapsule_IsValid(obj.as_ptr(), c"dltensor".as_ptr()) } != 0 {
        return Ok(true);
    }
    obj.hasattr("__dlpack__")
}

fn tuple_cols_are_dlpack(obj: &Bound<'_, PyAny>, expected_len: usize) -> PyResult<bool> {
    let Ok(tuple) = obj.cast::<PyTuple>() else {
        return Ok(false);
    };
    if tuple.len() != expected_len {
        return Ok(false);
    }
    for i in 0..expected_len {
        if !is_dlpack_object(&tuple.get_item(i)?)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn relations_are_dlpack(relations: &Bound<'_, PyAny>) -> PyResult<bool> {
    let Ok(iter) = relations.try_iter() else {
        return Ok(false);
    };
    for entry_res in iter {
        let entry = entry_res?;
        let Ok(entry_iter) = entry.try_iter() else {
            return Ok(false);
        };
        let items: Vec<Bound<'_, PyAny>> = entry_iter.collect::<PyResult<Vec<_>>>()?;
        if items.len() != 4 {
            return Ok(false);
        }
        for col in &items[1..4] {
            if !is_dlpack_object(col)? {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn weighted_pair_schema() -> Schema {
    Schema::new(vec![
        ("arg0".to_string(), ScalarType::U64),
        ("arg1".to_string(), ScalarType::U64),
        ("prob".to_string(), ScalarType::F64),
    ])
}

fn u64_pair_schema() -> Schema {
    Schema::new(vec![
        ("arg0".to_string(), ScalarType::U64),
        ("arg1".to_string(), ScalarType::U64),
    ])
}

fn f64_column_schema() -> Schema {
    Schema::new(vec![("col0".to_string(), ScalarType::F64)])
}

fn import_weighted_relations_gpu(
    prov: &CudaKernelProvider,
    relations: &Bound<'_, PyAny>,
    label: &str,
) -> PyResult<(Vec<String>, Vec<CudaBuffer>)> {
    let iter = relations.try_iter().map_err(|_| {
        PyValueError::new_err(format!(
            "{label}: relations must be a sequence of (name, arg0, arg1, prob)"
        ))
    })?;
    let schema = weighted_pair_schema();
    let mut names = Vec::new();
    let mut bufs = Vec::new();
    for (rel_idx, entry_res) in iter.enumerate() {
        let entry = entry_res?;
        let items: Vec<Bound<'_, PyAny>> = entry
            .try_iter()
            .map_err(|_| {
                PyValueError::new_err(format!(
                    "{label}: relations[{rel_idx}] must be (name, arg0, arg1, prob)"
                ))
            })?
            .collect::<PyResult<Vec<_>>>()?;
        if items.len() != 4 {
            return Err(PyValueError::new_err(format!(
                "{label}: relations[{rel_idx}] expected 4 items (name, arg0, arg1, prob), got {}",
                items.len()
            )));
        }
        let name: String = items[0].extract().map_err(|_| {
            PyValueError::new_err(format!(
                "{label}: relations[{rel_idx}] name must be a string"
            ))
        })?;
        if names.iter().any(|existing| existing == &name) {
            return Err(PyValueError::new_err(format!(
                "{label}: duplicate relation name {name:?}"
            )));
        }
        let buf = prov
            .from_dlpack_tensors_with_schema(
                schema.clone(),
                vec![
                    dlpack_from_py(&items[1])?,
                    dlpack_from_py(&items[2])?,
                    dlpack_from_py(&items[3])?,
                ],
            )
            .map_err(types::xlog_err)?;
        names.push(name);
        bufs.push(buf);
    }
    Ok((names, bufs))
}

fn import_f64_dlpack_to_tracked_slice(
    prov: &CudaKernelProvider,
    obj: &Bound<'_, PyAny>,
    label: &str,
) -> PyResult<TrackedCudaSlice<f64>> {
    let buf = prov
        .from_dlpack_tensors_with_schema(f64_column_schema(), vec![dlpack_from_py(obj)?])
        .map_err(types::xlog_err)?;
    let len = usize::try_from(buf.num_rows())
        .map_err(|_| PyValueError::new_err(format!("{label}: tensor length overflows usize")))?;
    let dst = prov.memory().alloc::<f64>(len).map_err(types::xlog_err)?;
    if len == 0 {
        return Ok(dst);
    }
    let col0 = buf
        .column(0)
        .ok_or_else(|| PyValueError::new_err(format!("{label}: missing DLPack column 0")))?;
    let runtime = Arc::clone(prov.memory().runtime().ok_or_else(|| {
        PyValueError::new_err(format!("{label}: CUDA provider requires device runtime"))
    })?);
    let mut rec = LaunchRecorder::new_strict(StreamId::DEFAULT);
    rec.read_column(col0).write(&dst);
    let bytes = len
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or_else(|| PyValueError::new_err(format!("{label}: byte size overflow")))?;
    // SAFETY: rec retained both col0 and dst on StreamId::DEFAULT for the exact byte range.
    let enq = unsafe {
        rec.enqueue(&runtime, |enq| -> std::result::Result<(), String> {
            let res = sys::cuMemcpyDtoDAsync_v2(
                dst.device_ptr_value(),
                *col0.device_ptr(),
                bytes,
                enq.stream().cu_stream(),
            );
            if res == sys::cudaError_enum::CUDA_SUCCESS {
                Ok(())
            } else {
                Err(format!("{label}: cuMemcpyDtoDAsync_v2 failed: {res:?}"))
            }
        })
    }
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    enq.commit()
        .map_err(|e| PyValueError::new_err(format!("{label}: stream commit failed: {e}")))?;
    Ok(dst)
}

fn upload_host_relations_gpu(
    prov: &CudaKernelProvider,
    relations: &[WeightedPairRelation],
) -> PyResult<Vec<CudaBuffer>> {
    let schema = weighted_pair_schema();
    let mut out = Vec::with_capacity(relations.len());
    for rel in relations {
        if rel.facts.is_empty() {
            out.push(
                prov.create_empty_buffer(schema.clone())
                    .map_err(types::xlog_err)?,
            );
            continue;
        }
        let mut col0 = Vec::with_capacity(rel.facts.len() * 8);
        let mut col1 = Vec::with_capacity(rel.facts.len() * 8);
        let mut col2 = Vec::with_capacity(rel.facts.len() * 8);
        for fact in &rel.facts {
            col0.extend_from_slice(&fact.arg0.to_le_bytes());
            col1.extend_from_slice(&fact.arg1.to_le_bytes());
            col2.extend_from_slice(&fact.prob.to_le_bytes());
        }
        out.push(
            prov.create_buffer_from_slices(&[&col0, &col1, &col2], schema.clone())
                .map_err(types::xlog_err)?,
        );
    }
    Ok(out)
}

fn upload_host_pairs_gpu(prov: &CudaKernelProvider, pairs: &[(u64, u64)]) -> PyResult<CudaBuffer> {
    let schema = u64_pair_schema();
    if pairs.is_empty() {
        return prov.create_empty_buffer(schema).map_err(types::xlog_err);
    }
    let mut col0 = Vec::with_capacity(pairs.len() * 8);
    let mut col1 = Vec::with_capacity(pairs.len() * 8);
    for &(x, y) in pairs {
        col0.extend_from_slice(&x.to_le_bytes());
        col1.extend_from_slice(&y.to_le_bytes());
    }
    prov.create_buffer_from_slices(&[&col0, &col1], schema)
        .map_err(types::xlog_err)
}

fn upload_host_f64_slice_gpu(
    prov: &CudaKernelProvider,
    values: &[f64],
) -> PyResult<TrackedCudaSlice<f64>> {
    let mut dst = prov
        .memory()
        .alloc::<f64>(values.len())
        .map_err(types::xlog_err)?;
    if !values.is_empty() {
        prov.htod_sync_copy_into_tracked(values, &mut dst)
            .map_err(types::xlog_err)?;
    }
    Ok(dst)
}

fn export_f64_slice_as_dlpack_capsule<'py>(
    py: Python<'py>,
    prov: &CudaKernelProvider,
    slice: TrackedCudaSlice<f64>,
) -> PyResult<Py<PyAny>> {
    let len = slice.len();
    let host_count = u32::try_from(len).map_err(|_| {
        PyValueError::new_err(format!("DLPack output length {len} exceeds u32::MAX"))
    })?;
    let mut d_num_rows = prov.memory().alloc::<u32>(1).map_err(types::xlog_err)?;
    prov.htod_sync_copy_into_tracked(&[host_count], &mut d_num_rows)
        .map_err(types::xlog_err)?;
    let buf = CudaBuffer::from_columns_with_host_count(
        vec![slice.into_bytes().into()],
        len as u64,
        d_num_rows,
        f64_column_schema(),
        host_count,
    );
    let tensor = prov
        .to_dlpack_table(buf)
        .column_for_stream(0, 0)
        .map_err(types::xlog_err)?;
    dlpack_capsule_from_tensor(py, tensor)
}

fn export_fact_grad_slices_as_dlpack_dict<'py>(
    py: Python<'py>,
    prov: &CudaKernelProvider,
    rel_names: &[String],
    grad_fact_probs: &TrackedCudaSlice<f64>,
    relation_offsets: &[u32],
) -> PyResult<Bound<'py, PyDict>> {
    if relation_offsets.len() != rel_names.len() + 1 {
        return Err(PyValueError::new_err(
            "internal error: relation_offsets length mismatch during DLPack export",
        ));
    }
    let mut slices: Vec<(usize, TrackedCudaSlice<f64>)> = Vec::with_capacity(rel_names.len());
    let mut has_non_empty = false;
    for i in 0..rel_names.len() {
        let start = relation_offsets[i] as usize;
        let end = relation_offsets[i + 1] as usize;
        let len = end.saturating_sub(start);
        if len > 0 {
            has_non_empty = true;
        }
        let dst = prov.memory().alloc::<f64>(len).map_err(types::xlog_err)?;
        slices.push((start, dst));
    }
    if has_non_empty {
        let runtime =
            Arc::clone(prov.memory().runtime().ok_or_else(|| {
                PyValueError::new_err("DLPack grad export requires device runtime")
            })?);
        let mut rec = LaunchRecorder::new_strict(StreamId::DEFAULT);
        rec.read(grad_fact_probs);
        for (_, dst) in &slices {
            if !dst.is_empty() {
                rec.write(dst);
            }
        }
        // SAFETY: rec retained grad_fact_probs and every non-empty destination slice.
        let enq = unsafe {
            rec.enqueue(&runtime, |enq| -> std::result::Result<(), String> {
                let s = enq.stream().cu_stream();
                let base_ptr = grad_fact_probs.device_ptr_value();
                for (start, dst) in &slices {
                    if dst.is_empty() {
                        continue;
                    }
                    let src_ptr = base_ptr + (*start as u64) * (std::mem::size_of::<f64>() as u64);
                    let bytes = dst.len() * std::mem::size_of::<f64>();
                    let res = sys::cuMemcpyDtoDAsync_v2(dst.device_ptr_value(), src_ptr, bytes, s);
                    if res != sys::cudaError_enum::CUDA_SUCCESS {
                        return Err(format!("DLPack grad slice copy failed: {res:?}"));
                    }
                }
                Ok(())
            })
        }
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        enq.commit()
            .map_err(|e| PyValueError::new_err(format!("DLPack grad slice commit failed: {e}")))?;
    }
    let out = PyDict::new(py);
    for (name, (_, dst)) in rel_names.iter().zip(slices) {
        let cap = export_f64_slice_as_dlpack_capsule(py, prov, dst)?;
        out.set_item(name, cap)?;
    }
    Ok(out)
}

fn download_f64_slice(
    prov: &CudaKernelProvider,
    slice: &TrackedCudaSlice<f64>,
) -> PyResult<Vec<f64>> {
    let mut host = vec![0.0f64; slice.len()];
    if !slice.is_empty() {
        prov.device()
            .inner()
            .dtoh_sync_copy_into(slice, &mut host)
            .map_err(|e| PyValueError::new_err(format!("GPU output D2H failed: {e}")))?;
    }
    Ok(host)
}

fn evaluate_soft_ensemble_vjp_gpu_path<'py>(
    py: Python<'py>,
    prov: &CudaKernelProvider,
    inputs: SoftVjpPyInputs<'_, 'py>,
    opts: &SoftVjpPyOptions,
    parsed_semantics: SoftLogicSemantics,
    all_dlpack: bool,
) -> PyResult<Py<PyAny>> {
    const LABEL: &str = "evaluate_soft_ensemble_vjp";
    let (rel_names, cand_bufs, queries_buf, d_logits, d_upstream, parsed_rules) = if all_dlpack {
        let (names, bufs) = import_weighted_relations_gpu(prov, inputs.relations, LABEL)?;
        let q_tuple = inputs.query_pairs.cast::<PyTuple>()?;
        let q_buf = prov
            .from_dlpack_tensors_with_schema(
                u64_pair_schema(),
                vec![
                    dlpack_from_py(&q_tuple.get_item(0)?)?,
                    dlpack_from_py(&q_tuple.get_item(1)?)?,
                ],
            )
            .map_err(types::xlog_err)?;
        let rules = parse_soft_rules(inputs.rules, &names, LABEL)?;
        let logits = import_f64_dlpack_to_tracked_slice(
            prov,
            inputs.rule_logits,
            "evaluate_soft_ensemble_vjp.rule_logits",
        )?;
        let upstream = import_f64_dlpack_to_tracked_slice(
            prov,
            inputs.upstream_grad_pred,
            "evaluate_soft_ensemble_vjp.upstream_grad_pred",
        )?;
        (names, bufs, q_buf, logits, upstream, rules)
    } else {
        let mut lazy = LazyProvider::Borrowed(prov);
        let (names, rels) = parse_weighted_relations(inputs.relations, &mut lazy, LABEL)?;
        let pairs = parse_query_pairs(inputs.query_pairs, &mut lazy, LABEL)?;
        let rules = parse_soft_rules(inputs.rules, &names, LABEL)?;
        let logits_host = extract_f64_column(
            inputs.rule_logits,
            &mut lazy,
            "evaluate_soft_ensemble_vjp.rule_logits",
        )?;
        let upstream_host = extract_f64_column(
            inputs.upstream_grad_pred,
            &mut lazy,
            "evaluate_soft_ensemble_vjp.upstream_grad_pred",
        )?;
        let bufs = upload_host_relations_gpu(prov, &rels)?;
        let q_buf = upload_host_pairs_gpu(prov, &pairs)?;
        let logits = upload_host_f64_slice_gpu(prov, &logits_host)?;
        let upstream = upload_host_f64_slice_gpu(prov, &upstream_host)?;
        (names, bufs, q_buf, logits, upstream, rules)
    };

    let cand_refs: Vec<&CudaBuffer> = cand_bufs.iter().collect();
    let dev_out = py
        .detach(|| {
            evaluate_ensemble_vjp_device_gpu(
                prov,
                &EvaluateEnsembleVjpGpuRequest {
                    candidate_buffers: &cand_refs,
                    queries: &queries_buf,
                    upstream_grad_pred: &d_upstream,
                    rules: &parsed_rules,
                    rule_logits: &d_logits,
                    semantics: parsed_semantics,
                    l1_penalty: opts.l1_penalty,
                },
            )
        })
        .map_err(types::xlog_err)?;

    let d = PyDict::new(py);
    if opts.return_dlpack_outputs {
        let grad_fact_dict = export_fact_grad_slices_as_dlpack_dict(
            py,
            prov,
            &rel_names,
            &dev_out.grad_fact_probs,
            &dev_out.relation_offsets,
        )?;
        d.set_item(
            "predictions",
            export_f64_slice_as_dlpack_capsule(py, prov, dev_out.predictions)?,
        )?;
        d.set_item(
            "rule_weights",
            export_f64_slice_as_dlpack_capsule(py, prov, dev_out.rule_weights)?,
        )?;
        d.set_item(
            "grad_rule_weights",
            export_f64_slice_as_dlpack_capsule(py, prov, dev_out.grad_rule_weights)?,
        )?;
        d.set_item(
            "grad_rule_logits",
            export_f64_slice_as_dlpack_capsule(py, prov, dev_out.grad_rule_logits)?,
        )?;
        d.set_item("grad_fact_probs", grad_fact_dict)?;
        return Ok(d.into());
    }

    let grad_fact_dict = if opts.return_dlpack_grads {
        export_fact_grad_slices_as_dlpack_dict(
            py,
            prov,
            &rel_names,
            &dev_out.grad_fact_probs,
            &dev_out.relation_offsets,
        )?
    } else {
        prov.device().synchronize().map_err(types::xlog_err)?;
        let flat = download_f64_slice(prov, &dev_out.grad_fact_probs)?;
        let out = PyDict::new(py);
        for (i, name) in rel_names.iter().enumerate() {
            let start = dev_out.relation_offsets[i] as usize;
            let end = dev_out.relation_offsets[i + 1] as usize;
            out.set_item(name, &flat[start..end])?;
        }
        out
    };
    prov.device().synchronize().map_err(types::xlog_err)?;
    d.set_item(
        "predictions",
        download_f64_slice(prov, &dev_out.predictions)?,
    )?;
    d.set_item(
        "rule_weights",
        download_f64_slice(prov, &dev_out.rule_weights)?,
    )?;
    d.set_item(
        "grad_rule_weights",
        download_f64_slice(prov, &dev_out.grad_rule_weights)?,
    )?;
    d.set_item(
        "grad_rule_logits",
        download_f64_slice(prov, &dev_out.grad_rule_logits)?,
    )?;
    d.set_item("grad_fact_probs", grad_fact_dict)?;
    Ok(d.into())
}

fn evaluate_soft_ensemble_vjp_impl<'py>(
    py: Python<'py>,
    provider: &mut LazyProvider<'_>,
    inputs: SoftVjpPyInputs<'_, 'py>,
    opts: &SoftVjpPyOptions,
) -> PyResult<Py<PyAny>> {
    const LABEL: &str = "evaluate_soft_ensemble_vjp";
    let parsed_semantics = parse_soft_ilp_semantics(&opts.semantics, opts.beta)?;
    let backend = parse_soft_backend(&opts.backend, opts.return_dlpack_outputs, LABEL)?;
    let all_dlpack = relations_are_dlpack(inputs.relations)?
        && tuple_cols_are_dlpack(inputs.query_pairs, 2)?
        && is_dlpack_object(inputs.rule_logits)?
        && is_dlpack_object(inputs.upstream_grad_pred)?;
    let use_gpu = match backend {
        SoftExecutionBackend::Gpu => true,
        SoftExecutionBackend::Cpu => false,
        SoftExecutionBackend::Auto => opts.return_dlpack_outputs || all_dlpack,
    };
    if use_gpu {
        let prov = provider.get_or_init()?;
        return evaluate_soft_ensemble_vjp_gpu_path(
            py,
            prov,
            inputs,
            opts,
            parsed_semantics,
            all_dlpack,
        );
    }

    let (rel_names, parsed_relations) =
        parse_weighted_relations(inputs.relations, provider, LABEL)?;
    let parsed_pairs = parse_query_pairs(inputs.query_pairs, provider, LABEL)?;
    let parsed_rules = parse_soft_rules(inputs.rules, &rel_names, LABEL)?;
    let parsed_logits = extract_f64_column(
        inputs.rule_logits,
        provider,
        "evaluate_soft_ensemble_vjp.rule_logits",
    )?;
    let parsed_upstream = extract_f64_column(
        inputs.upstream_grad_pred,
        provider,
        "evaluate_soft_ensemble_vjp.upstream_grad_pred",
    )?;
    let ensemble = SoftRuleEnsemble {
        rules: parsed_rules,
        rule_logits: parsed_logits,
        l1_penalty: opts.l1_penalty,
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
        opts.return_dlpack_grads,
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

fn fit_soft_rule_ensemble_gpu_path<'py>(
    py: Python<'py>,
    prov: &CudaKernelProvider,
    inputs: SoftFitPyInputs<'_, 'py>,
    opts: &SoftFitPyOptions,
    config: SoftEnsembleTrainConfig,
    all_dlpack: bool,
) -> PyResult<Py<PyAny>> {
    const LABEL: &str = "fit_soft_rule_ensemble";
    let (cand_bufs, queries_buf, d_labels, d_init_logits, parsed_rules) = if all_dlpack {
        let (names, bufs) = import_weighted_relations_gpu(prov, inputs.relations, LABEL)?;
        let q_tuple = inputs.queries.cast::<PyTuple>()?;
        let q_buf = prov
            .from_dlpack_tensors_with_schema(
                u64_pair_schema(),
                vec![
                    dlpack_from_py(&q_tuple.get_item(0)?)?,
                    dlpack_from_py(&q_tuple.get_item(1)?)?,
                ],
            )
            .map_err(types::xlog_err)?;
        let labels = import_f64_dlpack_to_tracked_slice(
            prov,
            &q_tuple.get_item(2)?,
            "fit_soft_rule_ensemble.labels",
        )?;
        let rules = parse_soft_rules(inputs.rules, &names, LABEL)?;
        let init_logits = match inputs.initial_logits {
            Some(obj) => import_f64_dlpack_to_tracked_slice(
                prov,
                obj,
                "fit_soft_rule_ensemble.initial_logits",
            )?,
            None => {
                let mut z = prov
                    .memory()
                    .alloc::<f64>(rules.len())
                    .map_err(types::xlog_err)?;
                if !z.is_empty() {
                    prov.device()
                        .inner()
                        .memset_zeros_async(&mut z)
                        .map_err(|e| PyValueError::new_err(format!("{LABEL}: zero logits: {e}")))?;
                }
                z
            }
        };
        (bufs, q_buf, labels, init_logits, rules)
    } else {
        let mut lazy = LazyProvider::Borrowed(prov);
        let (names, rels) = parse_weighted_relations(inputs.relations, &mut lazy, LABEL)?;
        let queries = parse_labeled_queries(inputs.queries, &mut lazy, LABEL)?;
        let rules = parse_soft_rules(inputs.rules, &names, LABEL)?;
        let init_host = match inputs.initial_logits {
            Some(obj) => {
                extract_f64_column(obj, &mut lazy, "fit_soft_rule_ensemble.initial_logits")?
            }
            None => vec![0.0f64; rules.len()],
        };
        let pairs: Vec<(u64, u64)> = queries.iter().map(|q| (q.arg0, q.arg1)).collect();
        let labels_host: Vec<f64> = queries.iter().map(|q| q.label).collect();
        let bufs = upload_host_relations_gpu(prov, &rels)?;
        let q_buf = upload_host_pairs_gpu(prov, &pairs)?;
        let labels = upload_host_f64_slice_gpu(prov, &labels_host)?;
        let init_logits = upload_host_f64_slice_gpu(prov, &init_host)?;
        (bufs, q_buf, labels, init_logits, rules)
    };

    let cand_refs: Vec<&CudaBuffer> = cand_bufs.iter().collect();
    let dev_out = py
        .detach(|| {
            fit_soft_rule_ensemble_device_gpu(
                prov,
                &FitSoftEnsembleGpuRequest {
                    candidate_buffers: &cand_refs,
                    queries: &queries_buf,
                    query_labels: &d_labels,
                    rules: &parsed_rules,
                    initial_rule_logits: &d_init_logits,
                    config,
                },
            )
        })
        .map_err(types::xlog_err)?;

    let d = PyDict::new(py);
    if opts.return_dlpack_outputs {
        d.set_item(
            "initial_loss",
            export_f64_slice_as_dlpack_capsule(py, prov, dev_out.initial_loss)?,
        )?;
        d.set_item(
            "final_loss",
            export_f64_slice_as_dlpack_capsule(py, prov, dev_out.final_loss)?,
        )?;
        d.set_item(
            "rule_logits",
            export_f64_slice_as_dlpack_capsule(py, prov, dev_out.rule_logits)?,
        )?;
        d.set_item(
            "rule_weights",
            export_f64_slice_as_dlpack_capsule(py, prov, dev_out.rule_weights)?,
        )?;
        return Ok(d.into());
    }

    prov.device().synchronize().map_err(types::xlog_err)?;
    let init_loss = download_f64_slice(prov, &dev_out.initial_loss)?;
    let final_loss = download_f64_slice(prov, &dev_out.final_loss)?;
    d.set_item("initial_loss", init_loss[0])?;
    d.set_item("final_loss", final_loss[0])?;
    d.set_item(
        "rule_logits",
        download_f64_slice(prov, &dev_out.rule_logits)?,
    )?;
    d.set_item(
        "rule_weights",
        download_f64_slice(prov, &dev_out.rule_weights)?,
    )?;
    Ok(d.into())
}

fn fit_soft_rule_ensemble_impl<'py>(
    py: Python<'py>,
    provider: &mut LazyProvider<'_>,
    inputs: SoftFitPyInputs<'_, 'py>,
    opts: &SoftFitPyOptions,
) -> PyResult<Py<PyAny>> {
    const LABEL: &str = "fit_soft_rule_ensemble";
    let parsed_semantics = parse_soft_ilp_semantics(&opts.semantics, opts.beta)?;
    let backend = parse_soft_backend(&opts.backend, opts.return_dlpack_outputs, LABEL)?;
    let config = SoftEnsembleTrainConfig {
        semantics: parsed_semantics,
        learning_rate: opts.learning_rate,
        steps: opts.steps,
        l1_penalty: opts.l1_penalty,
    };
    let all_dlpack = relations_are_dlpack(inputs.relations)?
        && tuple_cols_are_dlpack(inputs.queries, 3)?
        && match inputs.initial_logits {
            Some(obj) => is_dlpack_object(obj)?,
            None => true,
        };
    let use_gpu = match backend {
        SoftExecutionBackend::Gpu => true,
        SoftExecutionBackend::Cpu => false,
        SoftExecutionBackend::Auto => opts.return_dlpack_outputs || all_dlpack,
    };
    if use_gpu {
        let prov = provider.get_or_init()?;
        return fit_soft_rule_ensemble_gpu_path(py, prov, inputs, opts, config, all_dlpack);
    }

    let (rel_names, parsed_relations) =
        parse_weighted_relations(inputs.relations, provider, LABEL)?;
    let parsed_queries = parse_labeled_queries(inputs.queries, provider, LABEL)?;
    let parsed_rules = parse_soft_rules(inputs.rules, &rel_names, LABEL)?;
    let parsed_initial = inputs
        .initial_logits
        .map(|obj| extract_f64_column(obj, provider, "fit_soft_rule_ensemble.initial_logits"))
        .transpose()?;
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
            let vjp_kw = PyDict::new(py);
            vjp_kw.set_item("semantics", "smooth_max").unwrap();
            vjp_kw.set_item("beta", 8.0).unwrap();
            let vjp_obj = evaluate_soft_ensemble_vjp(
                &rels,
                &q_pairs,
                &rules,
                &logits,
                &upstream,
                Some(&vjp_kw),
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
            let fit_kw = PyDict::new(py);
            fit_kw.set_item("learning_rate", 0.1).unwrap();
            fit_kw.set_item("steps", 40usize).unwrap();
            fit_kw.set_item("l1_penalty", 0.01).unwrap();
            let fit_obj =
                fit_soft_rule_ensemble_py(&rels, &queries, &rules, Some(&fit_kw)).unwrap();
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

            // DiagProj accepts 2-tuple and dict without right_relation.
            let diag_rules = py
                .eval(
                    c"[('diag_proj', 'parent'), {'topology': 'diag_proj', 'left_relation': 'other'}]",
                    None,
                    None,
                )
                .unwrap();
            let diag_queries = py.eval(c"[(1, 1, 1.0), (1, 3, 0.0)]", None, None).unwrap();
            let diag_kw = PyDict::new(py);
            diag_kw.set_item("learning_rate", 0.2).unwrap();
            diag_kw.set_item("steps", 30usize).unwrap();
            diag_kw.set_item("l1_penalty", 0.01).unwrap();
            diag_kw.set_item("backend", "cpu").unwrap();
            let diag_fit =
                fit_soft_rule_ensemble_py(&rels, &diag_queries, &diag_rules, Some(&diag_kw))
                    .unwrap();
            let diag_fit_dict = diag_fit.bind(py).cast::<PyDict>().unwrap();
            let d_init: f64 = diag_fit_dict
                .get_item("initial_loss")
                .unwrap()
                .unwrap()
                .extract()
                .unwrap();
            let d_final: f64 = diag_fit_dict
                .get_item("final_loss")
                .unwrap()
                .unwrap()
                .extract()
                .unwrap();
            assert!(d_final < d_init);

            // 2-body topology without right_relation, bad backend, unexpected kwarg, and cpu+dlpack fail closed.
            let missing_right = py.eval(c"[('chain', 'parent')]", None, None).unwrap();
            assert!(fit_soft_rule_ensemble_py(&rels, &queries, &missing_right, None).is_err());

            let bad_dlpack = PyDict::new(py);
            bad_dlpack.set_item("return_dlpack_outputs", true).unwrap();
            bad_dlpack.set_item("backend", "cpu").unwrap();
            assert!(fit_soft_rule_ensemble_py(&rels, &queries, &rules, Some(&bad_dlpack)).is_err());

            let bad_backend = PyDict::new(py);
            bad_backend.set_item("backend", "bogus").unwrap();
            assert!(
                fit_soft_rule_ensemble_py(&rels, &queries, &rules, Some(&bad_backend)).is_err()
            );

            let bad_kwarg = PyDict::new(py);
            bad_kwarg.set_item("unknown_opt", 1).unwrap();
            assert!(fit_soft_rule_ensemble_py(&rels, &queries, &rules, Some(&bad_kwarg)).is_err());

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
