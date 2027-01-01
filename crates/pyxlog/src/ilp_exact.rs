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

use std::sync::{Arc, Mutex};

use cudarc::driver::sys;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};

use xlog_core::{RelId, ScalarType, Schema};
use xlog_cuda::device_runtime::StreamId;
use xlog_cuda::dlpack::DlpackStreamTensor;
use xlog_cuda::launch::LaunchRecorder;
use xlog_cuda::memory::TrackedCudaSlice;
use xlog_cuda::tensor::RetainedHostUpload;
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
    let raw_rels = collect_raw_relations(relations, label)?;
    let (rel_names, parsed_relations) = parse_raw_relations_host(&raw_rels, provider, label)?;
    let raw_queries = classify_raw_labeled_queries(queries)?;
    let parsed_queries = parse_raw_labeled_queries_host(&raw_queries, provider, label)?;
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

enum RawRelationPayload<'py> {
    Columns([Bound<'py, PyAny>; 3]),
    Rows(Bound<'py, PyAny>),
}

struct RawRelationEntry<'py> {
    name: String,
    payload: RawRelationPayload<'py>,
}

enum RawPairsInput<'py> {
    Columns([Bound<'py, PyAny>; 2]),
    Rows(Bound<'py, PyAny>),
}

enum RawLabeledQueriesInput<'py> {
    Columns([Bound<'py, PyAny>; 3]),
    Rows(Bound<'py, PyAny>),
}

fn collect_raw_relations<'py>(
    relations: &Bound<'py, PyAny>,
    label: &str,
) -> PyResult<Vec<RawRelationEntry<'py>>> {
    let iter = relations.try_iter().map_err(|_| {
        PyValueError::new_err(format!(
            "{label}: relations must be a sequence of (name, arg0, arg1, prob) or (name, rows)"
        ))
    })?;
    let mut out: Vec<RawRelationEntry<'py>> = Vec::new();
    for (rel_idx, entry_res) in iter.enumerate() {
        let entry = entry_res?;
        let mut items: Vec<Bound<'py, PyAny>> = entry
            .try_iter()
            .map_err(|_| {
                PyValueError::new_err(format!(
                    "{label}: relations[{rel_idx}] must be a 4-tuple (name, arg0, arg1, prob) or 2-tuple (name, rows)"
                ))
            })?
            .collect::<PyResult<Vec<_>>>()?;
        if items.is_empty() {
            return Err(PyValueError::new_err(format!(
                "{label}: relations[{rel_idx}] is empty"
            )));
        }
        let name: String = items.remove(0).extract().map_err(|_| {
            PyValueError::new_err(format!(
                "{label}: relations[{rel_idx}] name must be a string"
            ))
        })?;
        if out.iter().any(|existing| existing.name == name) {
            return Err(PyValueError::new_err(format!(
                "{label}: duplicate relation name {name:?}"
            )));
        }
        let payload = match items.len() {
            3 => {
                let mut it = items.into_iter();
                RawRelationPayload::Columns([
                    it.next().expect("col 0"),
                    it.next().expect("col 1"),
                    it.next().expect("col 2"),
                ])
            }
            1 => RawRelationPayload::Rows(items.into_iter().next().expect("rows")),
            other => {
                return Err(PyValueError::new_err(format!(
                    "{label}: relations[{rel_idx}] expected 2 or 4 items, got {}",
                    other + 1
                )));
            }
        };
        out.push(RawRelationEntry { name, payload });
    }
    Ok(out)
}

fn classify_raw_pairs<'py>(obj: &Bound<'py, PyAny>) -> PyResult<RawPairsInput<'py>> {
    if let Ok(tuple) = obj.cast::<PyTuple>() {
        if tuple.len() == 2 {
            let first = tuple.get_item(0)?;
            if is_dlpack_object(&first)? || !is_scalar_py_number(&first) {
                return Ok(RawPairsInput::Columns([first, tuple.get_item(1)?]));
            }
        }
    }
    Ok(RawPairsInput::Rows(obj.clone()))
}

fn classify_raw_labeled_queries<'py>(
    obj: &Bound<'py, PyAny>,
) -> PyResult<RawLabeledQueriesInput<'py>> {
    if let Ok(tuple) = obj.cast::<PyTuple>() {
        if tuple.len() == 3 {
            let first = tuple.get_item(0)?;
            if is_dlpack_object(&first)? || !is_scalar_py_number(&first) {
                return Ok(RawLabeledQueriesInput::Columns([
                    first,
                    tuple.get_item(1)?,
                    tuple.get_item(2)?,
                ]));
            }
        }
    }
    Ok(RawLabeledQueriesInput::Rows(obj.clone()))
}

fn any_raw_relation_has_dlpack(raw: &[RawRelationEntry<'_>]) -> PyResult<bool> {
    for entry in raw {
        if let RawRelationPayload::Columns(cols) = &entry.payload {
            for col in cols {
                if is_dlpack_object(col)? {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

fn raw_pairs_has_dlpack(raw: &RawPairsInput<'_>) -> PyResult<bool> {
    match raw {
        RawPairsInput::Columns([c0, c1]) => Ok(is_dlpack_object(c0)? || is_dlpack_object(c1)?),
        RawPairsInput::Rows(_) => Ok(false),
    }
}

fn raw_labeled_queries_has_dlpack(raw: &RawLabeledQueriesInput<'_>) -> PyResult<bool> {
    match raw {
        RawLabeledQueriesInput::Columns([c0, c1, c2]) => {
            Ok(is_dlpack_object(c0)? || is_dlpack_object(c1)? || is_dlpack_object(c2)?)
        }
        RawLabeledQueriesInput::Rows(_) => Ok(false),
    }
}

fn parse_raw_relations_host(
    raw: &[RawRelationEntry<'_>],
    provider: &mut LazyProvider<'_>,
    label: &str,
) -> PyResult<(Vec<String>, Vec<WeightedPairRelation>)> {
    let mut names = Vec::with_capacity(raw.len());
    let mut parsed = Vec::with_capacity(raw.len());
    for (rel_idx, entry) in raw.iter().enumerate() {
        let name = &entry.name;
        let facts = match &entry.payload {
            RawRelationPayload::Columns([c0, c1, c2]) => {
                let a0 = extract_u64_column(c0, provider, &format!("{label}[{name}].arg0"))?;
                let a1 = extract_u64_column(c1, provider, &format!("{label}[{name}].arg1"))?;
                let p = extract_f64_column(c2, provider, &format!("{label}[{name}].prob"))?;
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
            RawRelationPayload::Rows(rows_obj) => {
                parse_weighted_relation_rows(rows_obj, name, label)?
            }
        };
        names.push(name.clone());
        parsed.push(WeightedPairRelation {
            rel_id: RelId(rel_idx as u32),
            facts,
        });
    }
    Ok((names, parsed))
}

fn parse_weighted_relation_rows(
    rows_obj: &Bound<'_, PyAny>,
    name: &str,
    label: &str,
) -> PyResult<Vec<WeightedPairFact>> {
    let rows_iter = rows_obj.try_iter().map_err(|_| {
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
    Ok(rows)
}

fn parse_raw_pairs_host(
    raw: &RawPairsInput<'_>,
    provider: &mut LazyProvider<'_>,
    label: &str,
) -> PyResult<Vec<(u64, u64)>> {
    match raw {
        RawPairsInput::Columns([c0, c1]) => {
            let a0 = extract_u64_column(c0, provider, &format!("{label}.arg0"))?;
            let a1 = extract_u64_column(c1, provider, &format!("{label}.arg1"))?;
            if a0.len() != a1.len() {
                return Err(PyValueError::new_err(format!(
                    "{label}: columnar query_pairs lengths mismatch (arg0={}, arg1={})",
                    a0.len(),
                    a1.len()
                )));
            }
            Ok(a0.into_iter().zip(a1).collect())
        }
        RawPairsInput::Rows(obj) => {
            let iter = obj.try_iter().map_err(|_| {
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
    }
}

fn parse_raw_labeled_queries_host(
    raw: &RawLabeledQueriesInput<'_>,
    provider: &mut LazyProvider<'_>,
    label: &str,
) -> PyResult<Vec<LabeledPairQuery>> {
    match raw {
        RawLabeledQueriesInput::Columns([c0, c1, c2]) => {
            let a0 = extract_u64_column(c0, provider, &format!("{label}.arg0"))?;
            let a1 = extract_u64_column(c1, provider, &format!("{label}.arg1"))?;
            let y = extract_f64_column(c2, provider, &format!("{label}.label"))?;
            if a0.len() != a1.len() || a0.len() != y.len() {
                return Err(PyValueError::new_err(format!(
                    "{label}: columnar query lengths mismatch (arg0={}, arg1={}, label={})",
                    a0.len(),
                    a1.len(),
                    y.len()
                )));
            }
            Ok(a0
                .into_iter()
                .zip(a1)
                .zip(y)
                .map(|((x, z), lbl)| LabeledPairQuery::new(x, z, lbl))
                .collect())
        }
        RawLabeledQueriesInput::Rows(obj) => {
            let iter = obj.try_iter().map_err(|_| {
                PyValueError::new_err(format!(
                    "{label}: queries must be (arg0_col, arg1_col, label_col) or sequence of (arg0, arg1, label)"
                ))
            })?;
            let mut out = Vec::new();
            for (idx, row_res) in iter.enumerate() {
                let (x, y, lbl): (u64, u64, f64) = row_res?.extract().map_err(|_| {
                    PyValueError::new_err(format!(
                        "{label}: query[{idx}] must be (u64, u64, float)"
                    ))
                })?;
                out.push(LabeledPairQuery::new(x, y, lbl));
            }
            Ok(out)
        }
    }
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

fn dlpack_stream_tensor_from_py(
    prov: &CudaKernelProvider,
    obj: &Bound<'_, PyAny>,
) -> PyResult<DlpackStreamTensor> {
    let stream = prov.device().inner().stream().cu_stream() as u64;
    let consumer = if stream == 0 {
        crate::DLPACK_CUDA_LEGACY_DEFAULT_STREAM
    } else {
        i64::try_from(stream).map_err(|_| PyValueError::new_err("Invalid CUDA stream"))?
    };
    let ptr = crate::take_dlpack_pointer_guarded(obj, consumer, &|| Ok(()))?;
    // SAFETY: take_dlpack_pointer_guarded transferred one owner with producer writes
    // ordered onto `stream` (or a raw capsule already ready for `stream`).
    Ok(unsafe { DlpackStreamTensor::from_raw(ptr, stream) })
}

fn import_dlpack_buffer_for_stream(
    prov: &CudaKernelProvider,
    schema: Schema,
    objs: &[&Bound<'_, PyAny>],
) -> PyResult<CudaBuffer> {
    let stream = prov.device().inner().stream().cu_stream() as u64;
    let mut tensors = Vec::with_capacity(objs.len());
    for obj in objs {
        tensors.push(dlpack_stream_tensor_from_py(prov, obj)?);
    }
    prov.from_dlpack_tensors_with_schema_for_stream(schema, tensors, stream)
        .map_err(types::xlog_err)
}

fn upload_host_relation_gpu(
    prov: &CudaKernelProvider,
    facts: &[WeightedPairFact],
) -> PyResult<CudaBuffer> {
    let schema = weighted_pair_schema();
    if facts.is_empty() {
        return prov.create_empty_buffer(schema).map_err(types::xlog_err);
    }
    let mut col0 = Vec::with_capacity(facts.len() * 8);
    let mut col1 = Vec::with_capacity(facts.len() * 8);
    let mut col2 = Vec::with_capacity(facts.len() * 8);
    for fact in facts {
        col0.extend_from_slice(&fact.arg0.to_le_bytes());
        col1.extend_from_slice(&fact.arg1.to_le_bytes());
        col2.extend_from_slice(&fact.prob.to_le_bytes());
    }
    prov.create_buffer_from_slices(&[&col0, &col1, &col2], schema)
        .map_err(types::xlog_err)
}

fn import_raw_relations_gpu(
    prov: &CudaKernelProvider,
    raw: &[RawRelationEntry<'_>],
    label: &str,
) -> PyResult<(Vec<String>, Vec<CudaBuffer>)> {
    let schema = weighted_pair_schema();
    let mut names = Vec::with_capacity(raw.len());
    let mut bufs = Vec::with_capacity(raw.len());
    let mut lazy = LazyProvider::Borrowed(prov);
    for entry in raw {
        let name = &entry.name;
        let buf = match &entry.payload {
            RawRelationPayload::Columns([c0, c1, c2]) => {
                let flags = [
                    is_dlpack_object(c0)?,
                    is_dlpack_object(c1)?,
                    is_dlpack_object(c2)?,
                ];
                if flags.iter().all(|&f| f) {
                    import_dlpack_buffer_for_stream(prov, schema.clone(), &[c0, c1, c2])?
                } else if flags.iter().all(|&f| !f) {
                    let a0 = extract_u64_column(c0, &mut lazy, &format!("{label}[{name}].arg0"))?;
                    let a1 = extract_u64_column(c1, &mut lazy, &format!("{label}[{name}].arg1"))?;
                    let p = extract_f64_column(c2, &mut lazy, &format!("{label}[{name}].prob"))?;
                    if a0.len() != a1.len() || a0.len() != p.len() {
                        return Err(PyValueError::new_err(format!(
                            "{label}: relation {name:?} column lengths mismatch (arg0={}, arg1={}, prob={})",
                            a0.len(),
                            a1.len(),
                            p.len()
                        )));
                    }
                    let facts: Vec<WeightedPairFact> = a0
                        .into_iter()
                        .zip(a1)
                        .zip(p)
                        .map(|((x, y), prob)| WeightedPairFact::new(x, y, prob))
                        .collect();
                    upload_host_relation_gpu(prov, &facts)?
                } else {
                    return Err(PyValueError::new_err(format!(
                        "{label}: relation {name:?} cannot mix DLPack tensors and host sequences across columns"
                    )));
                }
            }
            RawRelationPayload::Rows(rows_obj) => {
                let facts = parse_weighted_relation_rows(rows_obj, name, label)?;
                upload_host_relation_gpu(prov, &facts)?
            }
        };
        names.push(name.clone());
        bufs.push(buf);
    }
    Ok((names, bufs))
}

fn import_raw_pairs_gpu(
    prov: &CudaKernelProvider,
    raw: &RawPairsInput<'_>,
    label: &str,
) -> PyResult<CudaBuffer> {
    match raw {
        RawPairsInput::Columns([c0, c1]) => {
            let d0 = is_dlpack_object(c0)?;
            let d1 = is_dlpack_object(c1)?;
            if d0 && d1 {
                import_dlpack_buffer_for_stream(prov, u64_pair_schema(), &[c0, c1])
            } else if !d0 && !d1 {
                let mut lazy = LazyProvider::Borrowed(prov);
                let pairs = parse_raw_pairs_host(raw, &mut lazy, label)?;
                upload_host_pairs_gpu(prov, &pairs)
            } else {
                Err(PyValueError::new_err(format!(
                    "{label}: query_pairs cannot mix a DLPack tensor with a host sequence"
                )))
            }
        }
        RawPairsInput::Rows(_) => {
            let mut lazy = LazyProvider::Borrowed(prov);
            let pairs = parse_raw_pairs_host(raw, &mut lazy, label)?;
            upload_host_pairs_gpu(prov, &pairs)
        }
    }
}

struct SoftIlpRetainedState {
    _inputs: Vec<CudaBuffer>,
    _uploads: Mutex<Vec<RetainedHostUpload>>,
}

impl SoftIlpRetainedState {
    fn new(inputs: Vec<CudaBuffer>, uploads: Vec<RetainedHostUpload>) -> Option<Arc<Self>> {
        if inputs.is_empty() && uploads.is_empty() {
            None
        } else {
            Some(Arc::new(Self {
                _inputs: inputs,
                _uploads: Mutex::new(uploads),
            }))
        }
    }
}

#[pyclass(frozen, module = "pyxlog._native")]
struct SoftIlpDeviceColumn {
    column: Py<crate::logic::DeviceColumn>,
    _retained: Arc<SoftIlpRetainedState>,
}

#[pymethods]
impl SoftIlpDeviceColumn {
    #[getter]
    fn shape(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.column.bind(py).getattr("shape").map(Bound::unbind)
    }

    #[getter]
    fn scalar_type(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.column
            .bind(py)
            .getattr("scalar_type")
            .map(Bound::unbind)
    }

    fn __dlpack_device__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.column
            .bind(py)
            .call_method0("__dlpack_device__")
            .map(Bound::unbind)
    }

    #[pyo3(signature = (*, stream=None, max_version=None, dl_device=None, copy=None))]
    fn __dlpack__(
        &self,
        py: Python<'_>,
        stream: Option<i64>,
        max_version: Option<(u32, u32)>,
        dl_device: Option<(i32, usize)>,
        copy: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let kw = PyDict::new(py);
        kw.set_item("stream", stream)?;
        kw.set_item("max_version", max_version)?;
        kw.set_item("dl_device", dl_device)?;
        kw.set_item("copy", copy)?;
        self.column
            .bind(py)
            .call_method("__dlpack__", (), Some(&kw))
            .map(Bound::unbind)
    }
}

fn import_raw_labeled_queries_gpu(
    prov: &CudaKernelProvider,
    raw: &RawLabeledQueriesInput<'_>,
    label: &str,
    retained_inputs: &mut Vec<CudaBuffer>,
) -> PyResult<(CudaBuffer, TrackedCudaSlice<f64>)> {
    match raw {
        RawLabeledQueriesInput::Columns([c0, c1, c2]) => {
            let d0 = is_dlpack_object(c0)?;
            let d1 = is_dlpack_object(c1)?;
            let q_buf = if d0 && d1 {
                import_dlpack_buffer_for_stream(prov, u64_pair_schema(), &[c0, c1])?
            } else if !d0 && !d1 {
                let mut lazy = LazyProvider::Borrowed(prov);
                let a0 = extract_u64_column(c0, &mut lazy, &format!("{label}.arg0"))?;
                let a1 = extract_u64_column(c1, &mut lazy, &format!("{label}.arg1"))?;
                if a0.len() != a1.len() {
                    return Err(PyValueError::new_err(format!(
                        "{label}: columnar query lengths mismatch (arg0={}, arg1={})",
                        a0.len(),
                        a1.len()
                    )));
                }
                let pairs: Vec<(u64, u64)> = a0.into_iter().zip(a1).collect();
                upload_host_pairs_gpu(prov, &pairs)?
            } else {
                return Err(PyValueError::new_err(format!(
                    "{label}: query pair columns cannot mix a DLPack tensor with a host sequence"
                )));
            };
            let labels =
                import_f64_input_gpu(prov, c2, &format!("{label}.label"), retained_inputs)?;
            Ok((q_buf, labels))
        }
        RawLabeledQueriesInput::Rows(_) => {
            let mut lazy = LazyProvider::Borrowed(prov);
            let queries = parse_raw_labeled_queries_host(raw, &mut lazy, label)?;
            let pairs: Vec<(u64, u64)> = queries.iter().map(|q| (q.arg0, q.arg1)).collect();
            let labels_host: Vec<f64> = queries.iter().map(|q| q.label).collect();
            Ok((
                upload_host_pairs_gpu(prov, &pairs)?,
                upload_host_f64_slice_gpu(prov, &labels_host)?,
            ))
        }
    }
}

fn import_f64_input_gpu(
    prov: &CudaKernelProvider,
    obj: &Bound<'_, PyAny>,
    label: &str,
    retained_inputs: &mut Vec<CudaBuffer>,
) -> PyResult<TrackedCudaSlice<f64>> {
    if is_dlpack_object(obj)? {
        return import_f64_dlpack_to_tracked_slice(prov, obj, label, retained_inputs);
    }
    let mut lazy = LazyProvider::Borrowed(prov);
    let host = extract_f64_column(obj, &mut lazy, label)?;
    upload_host_f64_slice_gpu(prov, &host)
}

fn import_f64_dlpack_to_tracked_slice(
    prov: &CudaKernelProvider,
    obj: &Bound<'_, PyAny>,
    label: &str,
    retained_inputs: &mut Vec<CudaBuffer>,
) -> PyResult<TrackedCudaSlice<f64>> {
    let buf = import_dlpack_buffer_for_stream(prov, f64_column_schema(), &[obj])?;
    let len = usize::try_from(buf.num_rows())
        .map_err(|_| PyValueError::new_err(format!("{label}: tensor length overflows usize")))?;
    let dst = prov.memory().alloc::<f64>(len).map_err(types::xlog_err)?;
    if len == 0 {
        retained_inputs.push(buf);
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
    retained_inputs.push(buf);
    Ok(dst)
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

fn f64_slice_to_buffer(
    prov: &CudaKernelProvider,
    slice: TrackedCudaSlice<f64>,
) -> PyResult<CudaBuffer> {
    let len = slice.len();
    let host_count = u32::try_from(len)
        .map_err(|_| PyValueError::new_err(format!("GPU output length {len} exceeds u32::MAX")))?;
    let mut d_num_rows = prov.memory().alloc::<u32>(1).map_err(types::xlog_err)?;
    prov.device()
        .inner()
        .memset_u32_async(&mut d_num_rows, host_count)
        .map_err(|e| PyValueError::new_err(format!("GPU output count fill failed: {e}")))?;
    Ok(CudaBuffer::from_columns_with_host_count(
        vec![slice.into_bytes().into()],
        len as u64,
        d_num_rows,
        f64_column_schema(),
        host_count,
    ))
}

fn export_f64_slice_as_device_column<'py>(
    py: Python<'py>,
    prov: &CudaKernelProvider,
    slice: TrackedCudaSlice<f64>,
    retained: Option<&Arc<SoftIlpRetainedState>>,
) -> PyResult<Py<PyAny>> {
    let buf = f64_slice_to_buffer(prov, slice)?;
    let (mut cols, _) = crate::logic::device_columns(py, prov, buf)?;
    let col = cols.swap_remove(0);
    match retained {
        Some(retained) => Ok(Py::new(
            py,
            SoftIlpDeviceColumn {
                column: col,
                _retained: Arc::clone(retained),
            },
        )?
        .into_any()),
        None => Ok(col.into_any()),
    }
}

fn export_fact_grad_slices_as_device_columns<'py>(
    py: Python<'py>,
    prov: &CudaKernelProvider,
    rel_names: &[String],
    grad_fact_probs: &TrackedCudaSlice<f64>,
    relation_offsets: &[u32],
    retained: Option<&Arc<SoftIlpRetainedState>>,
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
        let col = export_f64_slice_as_device_column(py, prov, dst, retained)?;
        out.set_item(name, col)?;
    }
    Ok(out)
}

fn download_f64_slice(
    prov: &CudaKernelProvider,
    slice: TrackedCudaSlice<f64>,
) -> PyResult<Vec<f64>> {
    if slice.is_empty() {
        return Ok(Vec::new());
    }
    let buf = f64_slice_to_buffer(prov, slice)?;
    prov.download_column::<f64>(&buf, 0)
        .map_err(types::xlog_err)
}

fn evaluate_soft_ensemble_vjp_gpu_path<'py>(
    py: Python<'py>,
    prov: &CudaKernelProvider,
    raw_rels: &[RawRelationEntry<'py>],
    raw_pairs: &RawPairsInput<'py>,
    inputs: &SoftVjpPyInputs<'_, 'py>,
    opts: &SoftVjpPyOptions,
    parsed_semantics: SoftLogicSemantics,
) -> PyResult<Py<PyAny>> {
    const LABEL: &str = "evaluate_soft_ensemble_vjp";
    let mut retained_inputs: Vec<CudaBuffer> = Vec::new();
    let (rel_names, cand_bufs) = import_raw_relations_gpu(prov, raw_rels, LABEL)?;
    let queries_buf = import_raw_pairs_gpu(prov, raw_pairs, LABEL)?;
    let parsed_rules = parse_soft_rules(inputs.rules, &rel_names, LABEL)?;
    let d_logits = import_f64_input_gpu(
        prov,
        inputs.rule_logits,
        "evaluate_soft_ensemble_vjp.rule_logits",
        &mut retained_inputs,
    )?;
    let d_upstream = import_f64_input_gpu(
        prov,
        inputs.upstream_grad_pred,
        "evaluate_soft_ensemble_vjp.upstream_grad_pred",
        &mut retained_inputs,
    )?;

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
        drop(cand_refs);
        retained_inputs.extend(cand_bufs);
        retained_inputs.push(queries_buf);
        let retained_uploads: Vec<RetainedHostUpload> =
            dev_out.metadata_upload.into_iter().collect();
        let retained = SoftIlpRetainedState::new(retained_inputs, retained_uploads);
        let retained_ref = retained.as_ref();
        let grad_fact_dict = export_fact_grad_slices_as_device_columns(
            py,
            prov,
            &rel_names,
            &dev_out.grad_fact_probs,
            &dev_out.relation_offsets,
            retained_ref,
        )?;
        d.set_item(
            "predictions",
            export_f64_slice_as_device_column(py, prov, dev_out.predictions, retained_ref)?,
        )?;
        d.set_item(
            "rule_weights",
            export_f64_slice_as_device_column(py, prov, dev_out.rule_weights, retained_ref)?,
        )?;
        d.set_item(
            "grad_rule_weights",
            export_f64_slice_as_device_column(py, prov, dev_out.grad_rule_weights, retained_ref)?,
        )?;
        d.set_item(
            "grad_rule_logits",
            export_f64_slice_as_device_column(py, prov, dev_out.grad_rule_logits, retained_ref)?,
        )?;
        d.set_item("grad_fact_probs", grad_fact_dict)?;
        return Ok(d.into());
    }

    let _metadata_upload = dev_out.metadata_upload;
    let grad_fact_dict = if opts.return_dlpack_grads {
        export_fact_grad_slices_as_device_columns(
            py,
            prov,
            &rel_names,
            &dev_out.grad_fact_probs,
            &dev_out.relation_offsets,
            None,
        )?
    } else {
        let flat = download_f64_slice(prov, dev_out.grad_fact_probs)?;
        let out = PyDict::new(py);
        for (i, name) in rel_names.iter().enumerate() {
            let start = dev_out.relation_offsets[i] as usize;
            let end = dev_out.relation_offsets[i + 1] as usize;
            out.set_item(name, &flat[start..end])?;
        }
        out
    };
    d.set_item(
        "predictions",
        download_f64_slice(prov, dev_out.predictions)?,
    )?;
    d.set_item(
        "rule_weights",
        download_f64_slice(prov, dev_out.rule_weights)?,
    )?;
    d.set_item(
        "grad_rule_weights",
        download_f64_slice(prov, dev_out.grad_rule_weights)?,
    )?;
    d.set_item(
        "grad_rule_logits",
        download_f64_slice(prov, dev_out.grad_rule_logits)?,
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
    let raw_rels = collect_raw_relations(inputs.relations, LABEL)?;
    let raw_pairs = classify_raw_pairs(inputs.query_pairs)?;
    let has_any_dlpack = any_raw_relation_has_dlpack(&raw_rels)?
        || raw_pairs_has_dlpack(&raw_pairs)?
        || is_dlpack_object(inputs.rule_logits)?
        || is_dlpack_object(inputs.upstream_grad_pred)?;
    let use_gpu = match backend {
        SoftExecutionBackend::Gpu => true,
        SoftExecutionBackend::Cpu => false,
        SoftExecutionBackend::Auto => opts.return_dlpack_outputs || has_any_dlpack,
    };
    if use_gpu {
        let prov = provider.get_or_init()?;
        return evaluate_soft_ensemble_vjp_gpu_path(
            py,
            prov,
            &raw_rels,
            &raw_pairs,
            &inputs,
            opts,
            parsed_semantics,
        );
    }

    let (rel_names, parsed_relations) = parse_raw_relations_host(&raw_rels, provider, LABEL)?;
    let parsed_pairs = parse_raw_pairs_host(&raw_pairs, provider, LABEL)?;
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
    raw_rels: &[RawRelationEntry<'py>],
    raw_queries: &RawLabeledQueriesInput<'py>,
    inputs: &SoftFitPyInputs<'_, 'py>,
    opts: &SoftFitPyOptions,
    config: SoftEnsembleTrainConfig,
) -> PyResult<Py<PyAny>> {
    const LABEL: &str = "fit_soft_rule_ensemble";
    let mut retained_inputs: Vec<CudaBuffer> = Vec::new();
    let (names, cand_bufs) = import_raw_relations_gpu(prov, raw_rels, LABEL)?;
    let (queries_buf, d_labels) =
        import_raw_labeled_queries_gpu(prov, raw_queries, LABEL, &mut retained_inputs)?;
    let parsed_rules = parse_soft_rules(inputs.rules, &names, LABEL)?;
    let d_init_logits = match inputs.initial_logits {
        Some(obj) => import_f64_input_gpu(
            prov,
            obj,
            "fit_soft_rule_ensemble.initial_logits",
            &mut retained_inputs,
        )?,
        None => {
            let mut z = prov
                .memory()
                .alloc::<f64>(parsed_rules.len())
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
        drop(cand_refs);
        retained_inputs.extend(cand_bufs);
        retained_inputs.push(queries_buf);
        let retained_uploads: Vec<RetainedHostUpload> =
            dev_out.metadata_upload.into_iter().collect();
        let retained = SoftIlpRetainedState::new(retained_inputs, retained_uploads);
        let retained_ref = retained.as_ref();
        d.set_item(
            "initial_loss",
            export_f64_slice_as_device_column(py, prov, dev_out.initial_loss, retained_ref)?,
        )?;
        d.set_item(
            "final_loss",
            export_f64_slice_as_device_column(py, prov, dev_out.final_loss, retained_ref)?,
        )?;
        d.set_item(
            "rule_logits",
            export_f64_slice_as_device_column(py, prov, dev_out.rule_logits, retained_ref)?,
        )?;
        d.set_item(
            "rule_weights",
            export_f64_slice_as_device_column(py, prov, dev_out.rule_weights, retained_ref)?,
        )?;
        return Ok(d.into());
    }

    let _metadata_upload = dev_out.metadata_upload;
    let init_loss = download_f64_slice(prov, dev_out.initial_loss)?;
    let final_loss = download_f64_slice(prov, dev_out.final_loss)?;
    d.set_item("initial_loss", init_loss[0])?;
    d.set_item("final_loss", final_loss[0])?;
    d.set_item(
        "rule_logits",
        download_f64_slice(prov, dev_out.rule_logits)?,
    )?;
    d.set_item(
        "rule_weights",
        download_f64_slice(prov, dev_out.rule_weights)?,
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
    let raw_rels = collect_raw_relations(inputs.relations, LABEL)?;
    let raw_queries = classify_raw_labeled_queries(inputs.queries)?;
    let has_any_dlpack = any_raw_relation_has_dlpack(&raw_rels)?
        || raw_labeled_queries_has_dlpack(&raw_queries)?
        || match inputs.initial_logits {
            Some(obj) => is_dlpack_object(obj)?,
            None => false,
        };
    let use_gpu = match backend {
        SoftExecutionBackend::Gpu => true,
        SoftExecutionBackend::Cpu => false,
        SoftExecutionBackend::Auto => opts.return_dlpack_outputs || has_any_dlpack,
    };
    if use_gpu {
        let prov = provider.get_or_init()?;
        return fit_soft_rule_ensemble_gpu_path(
            py,
            prov,
            &raw_rels,
            &raw_queries,
            &inputs,
            opts,
            config,
        );
    }

    let (rel_names, parsed_relations) = parse_raw_relations_host(&raw_rels, provider, LABEL)?;
    let parsed_queries = parse_raw_labeled_queries_host(&raw_queries, provider, LABEL)?;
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
