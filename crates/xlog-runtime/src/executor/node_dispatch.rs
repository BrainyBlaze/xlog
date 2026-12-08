//! RIR node dispatch and per-node execution handlers.

use std::collections::HashMap;

use xlog_core::{AggOp, RelId, Result, ScalarType, Schema, XlogError};
use xlog_cuda::provider::NESTED_LOOP_TOTAL_THRESHOLD;
use xlog_cuda::{CudaBuffer, JoinType as CudaJoinType};
use xlog_ir::{JoinType, ProjectExpr, RirNode};

use crate::ilp_registry::{read_device_row_count, IlpMask, IlpTagEntry, IlpTaggedResult};

use super::join_cache::{estimate_join_index_bytes, JoinIndexKey};
use super::Executor;

/// Eligibility predicate for nested-loop join dispatch.
///
/// Returns `true` iff the join shape is admissible for the
/// `nested_loop_join_v2_inner_u32_1key` provider entry point.
/// The predicate is intentionally narrow for the nested-loop dispatch contract:
///   * `JoinType::Inner` only (Semi / Anti / LeftOuter fall back
///     to hash).
///   * Exactly one key column on each side.
///   * Both key columns share the same `ScalarType` AND that
///     shared type is `U32` or `Symbol` (Symbol is `u32` at the
///     byte level — same kernel applies). U32-on-Symbol or
///     other type mismatches return `false`, mirroring
///     `hash_join_v2`'s own type-mismatch rejection at
///     `crates/xlog-cuda/src/provider/relational.rs:3567-3576`.
///
/// Out-of-bounds key indices yield `Schema::column_type(_) = None`,
/// which fails the `matches!(...)` guard — falling back to hash
/// without a separate bounds check.
///
/// Cheap O(1): no kernel launches, no row-count reads, no device-to-host transfer.
/// The threshold check (`num_left * num_right <=
/// NESTED_LOOP_TOTAL_THRESHOLD`) is performed at the dispatch
/// site, not in this predicate.
//
fn eligible_for_nested_loop(
    left: &CudaBuffer,
    right: &CudaBuffer,
    left_keys: &[usize],
    right_keys: &[usize],
    join_type: JoinType,
) -> bool {
    if join_type != JoinType::Inner {
        return false;
    }
    if left_keys.len() != 1 || right_keys.len() != 1 {
        return false;
    }
    let lt = left.schema().column_type(left_keys[0]);
    let rt = right.schema().column_type(right_keys[0]);
    lt == rt && matches!(lt, Some(ScalarType::U32) | Some(ScalarType::Symbol))
}

fn is_join_index_mismatch(err: &XlogError) -> bool {
    matches!(
        err,
        XlogError::Kernel(msg)
            if msg.contains("Join index row count does not match right relation")
                || msg.contains("Join index key columns do not match requested right_keys")
    )
}

impl Executor {
    /// Execute a Scan node — looks up the relation by RelId and returns a clone.
    pub(super) fn execute_scan(&mut self, rel: RelId) -> Result<CudaBuffer> {
        let name = self
            .get_rel_name(rel)
            .ok_or_else(|| XlogError::Execution(format!("Unknown relation: RelId({})", rel.0)))?;

        let buffer = self
            .store
            .get(name)
            .ok_or_else(|| XlogError::Execution(format!("Relation not found: {}", name)))?;

        self.stats.record_access(rel);
        self.stats.update_cardinality(rel, buffer.num_rows());
        self.stats.update_byte_size(rel, buffer.estimated_bytes());

        self.provider.retain_buffer_shallow(buffer)
    }

    /// Execute a single RIR node tree
    ///
    /// Recursively evaluates the node and its children, returning
    /// the result as a GPU buffer.
    ///
    /// # Arguments
    /// * `node` - The RIR node to execute
    ///
    /// # Returns
    /// A CudaBuffer containing the result of the node execution
    ///
    /// # Errors
    /// Returns an error if the node execution fails
    pub fn execute_node(&mut self, node: &RirNode) -> Result<CudaBuffer> {
        if !self.common_subexpression_enabled()? || !Self::is_common_subexpression_cacheable(node) {
            return self.execute_node_uncached(node);
        }

        let Some(key) = self.common_subexpression_key(node) else {
            return self.execute_node_uncached(node);
        };

        if self.common_subexpression_cache.contains_key(&key) {
            let cached = self
                .common_subexpression_cache
                .remove(&key)
                .expect("cache key checked above");
            let result = self.provider.retain_buffer_shallow(&cached)?;
            self.common_subexpression_cache.insert(key, cached);
            self.common_subexpression_stats.hits =
                self.common_subexpression_stats.hits.saturating_add(1);
            return Ok(result);
        }

        self.common_subexpression_stats.misses =
            self.common_subexpression_stats.misses.saturating_add(1);
        let result = self.execute_node_uncached(node)?;
        let cached = self.provider.retain_buffer_shallow(&result)?;
        self.common_subexpression_cache.insert(key, cached);
        Ok(result)
    }

    fn execute_node_uncached(&mut self, node: &RirNode) -> Result<CudaBuffer> {
        self.check_eval_timeout("operator dispatch")?;
        let result = self.execute_node_uncached_inner(node)?;
        self.check_buffer_tuple_quota("intermediate operator", &result)?;
        Ok(result)
    }

    fn execute_node_uncached_inner(&mut self, node: &RirNode) -> Result<CudaBuffer> {
        match node {
            RirNode::Unit => self.get_or_create_unit_buffer(),

            RirNode::Scan { rel } => {
                let start = self.profiler.start_op();
                let result = self.execute_scan(*rel)?;
                if let Some(start) = start {
                    let mem = self.provider.memory().allocated_bytes();
                    self.profiler
                        .record_op("scan", 0, result.num_rows(), start, mem);
                    self.profiler.record_peak_memory(mem);
                }
                Ok(result)
            }

            RirNode::Filter { .. } => self.execute_filter_chain(node),

            RirNode::Project { .. } => self.execute_project_chain(node),

            RirNode::Join {
                left,
                right,
                left_keys,
                right_keys,
                join_type,
            } => {
                // Zero-key inner join: handles lifted zero-arity ground guards
                // `{()} × R = R` and `∅ × R = ∅` without launching any join kernel.
                if left_keys.is_empty() && right_keys.is_empty() && *join_type == JoinType::Inner {
                    let left_buf = self.execute_node(left)?;
                    let left_rows = self.buffer_row_count(&left_buf)?;
                    if left_rows == 0 {
                        if let Some(right_schema) = self.infer_rir_schema(right) {
                            let out_schema = if left_buf.arity() == 0 {
                                right_schema
                            } else {
                                Self::combine_join_schemas(left_buf.schema(), &right_schema)
                            };
                            let start = self.profiler.start_op();
                            let result = self.create_empty_buffer(out_schema)?;
                            if let Some(start) = start {
                                let mem = self.provider.memory().allocated_bytes();
                                self.profiler.record_op("join", 0, 0, start, mem);
                                self.profiler.record_peak_memory(mem);
                            }
                            return Ok(result);
                        }
                    } else if left_buf.arity() == 0 {
                        return self.execute_node(right);
                    }
                    let right_buf = self.execute_node(right)?;
                    let right_rows = self.buffer_row_count(&right_buf)?;
                    if left_rows == 0 || right_rows == 0 {
                        let out_schema = if left_buf.arity() == 0 {
                            right_buf.schema().clone()
                        } else if right_buf.arity() == 0 {
                            left_buf.schema().clone()
                        } else {
                            Self::combine_join_schemas(left_buf.schema(), right_buf.schema())
                        };
                        return self.create_empty_buffer(out_schema);
                    }
                    if right_buf.arity() == 0 {
                        return Ok(left_buf);
                    }
                    return Err(XlogError::Kernel(
                        "Join requires at least one key column".to_string(),
                    ));
                }

                // Fused anti-join dispatch for lowered stratified negation:
                // `Semi(L, Diff(Project(L, left_keys), neg))` is set-equivalent to
                // `Anti(L, neg)` while evaluating `L` once and avoiding sorting/diff.
                if *join_type == JoinType::Semi {
                    if let Some((neg_node, neg_keys)) =
                        Self::extract_fused_anti_join_right(left, right, left_keys, right_keys)
                    {
                        let left_rel = match left.as_ref() {
                            RirNode::Scan { rel } => Some(*rel),
                            _ => None,
                        };
                        let right_rel = match neg_node {
                            RirNode::Scan { rel } => Some(*rel),
                            _ => None,
                        };
                        let left_buf = self.execute_node(left)?;
                        if self.buffer_row_count(&left_buf)? == 0 {
                            if let Some(neg_schema) = self.infer_rir_schema(neg_node) {
                                if Self::join_keys_compatible(
                                    left_buf.schema(),
                                    &neg_schema,
                                    left_keys,
                                    &neg_keys,
                                ) {
                                    let start = self.profiler.start_op();
                                    let result =
                                        self.create_empty_buffer(left_buf.schema().clone())?;
                                    if let Some(start) = start {
                                        let mem = self.provider.memory().allocated_bytes();
                                        self.profiler.record_op("join", 0, 0, start, mem);
                                        self.profiler.record_peak_memory(mem);
                                    }
                                    return Ok(result);
                                }
                            }
                        }
                        let right_buf = self.execute_node(neg_node)?;
                        let right_cse_key = if self.config.resolved_persistent_hash_indexes()?
                            && self.common_subexpression_enabled()?
                        {
                            self.common_subexpression_key(neg_node)
                        } else {
                            None
                        };
                        let input_rows = left_buf.num_rows() + right_buf.num_rows();
                        let start = self.profiler.start_op();
                        let result = self.execute_join(
                            &left_buf,
                            &right_buf,
                            left_keys,
                            &neg_keys,
                            JoinType::Anti,
                            left_rel,
                            right_rel,
                            right_cse_key,
                        )?;
                        if let Some(start) = start {
                            let mem = self.provider.memory().allocated_bytes();
                            self.profiler.record_op(
                                "join",
                                input_rows,
                                result.num_rows(),
                                start,
                                mem,
                            );
                            self.profiler.record_peak_memory(mem);
                        }
                        return Ok(result);
                    }
                }

                let left_rel = match left.as_ref() {
                    RirNode::Scan { rel } => Some(*rel),
                    _ => None,
                };
                let right_rel = match right.as_ref() {
                    RirNode::Scan { rel } => Some(*rel),
                    _ => None,
                };
                let left_buf = self.execute_node(left)?;
                if self.buffer_row_count(&left_buf)? == 0 {
                    if let Some(right_schema) = self.infer_rir_schema(right) {
                        if Self::join_keys_compatible(
                            left_buf.schema(),
                            &right_schema,
                            left_keys,
                            right_keys,
                        ) {
                            let out_schema = match join_type {
                                JoinType::Semi | JoinType::Anti => left_buf.schema().clone(),
                                JoinType::Inner | JoinType::LeftOuter => {
                                    Self::combine_join_schemas(left_buf.schema(), &right_schema)
                                }
                            };
                            let start = self.profiler.start_op();
                            let result = self.create_empty_buffer(out_schema)?;
                            if let Some(start) = start {
                                let mem = self.provider.memory().allocated_bytes();
                                self.profiler.record_op("join", 0, 0, start, mem);
                                self.profiler.record_peak_memory(mem);
                            }
                            return Ok(result);
                        }
                    }
                }
                let right_buf = self.execute_node(right)?;
                let right_cse_key = if self.config.resolved_persistent_hash_indexes()?
                    && self.common_subexpression_enabled()?
                {
                    self.common_subexpression_key(right)
                } else {
                    None
                };
                let input_rows = left_buf.num_rows() + right_buf.num_rows();
                let start = self.profiler.start_op();
                let result = self.execute_join(
                    &left_buf,
                    &right_buf,
                    left_keys,
                    right_keys,
                    *join_type,
                    left_rel,
                    right_rel,
                    right_cse_key,
                )?;
                if let Some(start) = start {
                    let mem = self.provider.memory().allocated_bytes();
                    self.profiler
                        .record_op("join", input_rows, result.num_rows(), start, mem);
                    self.profiler.record_peak_memory(mem);
                }
                Ok(result)
            }

            RirNode::GroupBy {
                input,
                key_cols,
                aggs,
            } => {
                // Aggregate fusion: a count/sum/min/max-by-root over a
                // promoted triangle dispatches the fused kernels and never
                // materializes the join. Declines fall through to the
                // standard materialize+groupby path below.
                if let Some(fused) =
                    self.try_dispatch_wcoj_groupby_root_agg(input, key_cols, aggs)?
                {
                    return Ok(fused);
                }
                self.record_wcoj_groupby_fallback(input);
                let input_buf = self.execute_node(input)?;
                let input_rows = input_buf.num_rows();
                let start = self.profiler.start_op();
                let result = self.execute_groupby(&input_buf, key_cols, aggs)?;
                if let Some(start) = start {
                    let mem = self.provider.memory().allocated_bytes();
                    self.profiler
                        .record_op("groupby", input_rows, result.num_rows(), start, mem);
                    self.profiler.record_peak_memory(mem);
                }
                Ok(result)
            }

            RirNode::Union { inputs } => {
                let mut buffers = Vec::with_capacity(inputs.len());
                let mut input_rows = 0u64;
                for input in inputs {
                    let buf = self.execute_node(input)?;
                    input_rows += buf.num_rows();
                    buffers.push(buf);
                }
                let start = self.profiler.start_op();
                let result = self.execute_union(&buffers)?;
                if let Some(start) = start {
                    let mem = self.provider.memory().allocated_bytes();
                    self.profiler
                        .record_op("union", input_rows, result.num_rows(), start, mem);
                    self.profiler.record_peak_memory(mem);
                }
                Ok(result)
            }

            RirNode::Distinct { input, key_cols } => {
                let input_buf = self.execute_node(input)?;
                let input_rows = input_buf.num_rows();
                let start = self.profiler.start_op();
                let result = self.execute_distinct(&input_buf, key_cols)?;
                if let Some(start) = start {
                    let mem = self.provider.memory().allocated_bytes();
                    self.profiler
                        .record_op("dedup", input_rows, result.num_rows(), start, mem);
                    self.profiler.record_peak_memory(mem);
                }
                Ok(result)
            }

            RirNode::Diff { left, right } => {
                let left_buf = self.execute_node(left)?;
                if self.buffer_row_count(&left_buf)? == 0 {
                    if let Some(right_schema) = self.infer_rir_schema(right) {
                        if Self::schemas_type_compatible(left_buf.schema(), &right_schema) {
                            let start = self.profiler.start_op();
                            let result = self.create_empty_buffer(left_buf.schema().clone())?;
                            if let Some(start) = start {
                                let mem = self.provider.memory().allocated_bytes();
                                self.profiler.record_op("diff", 0, 0, start, mem);
                                self.profiler.record_peak_memory(mem);
                            }
                            return Ok(result);
                        }
                    }
                }
                let right_buf = self.execute_node(right)?;
                let input_rows = left_buf.num_rows() + right_buf.num_rows();
                let start = self.profiler.start_op();
                let result = self.execute_diff(&left_buf, &right_buf)?;
                if let Some(start) = start {
                    let mem = self.provider.memory().allocated_bytes();
                    self.profiler
                        .record_op("diff", input_rows, result.num_rows(), start, mem);
                    self.profiler.record_peak_memory(mem);
                }
                Ok(result)
            }

            RirNode::Fixpoint {
                scc_id,
                base,
                recursive,
                delta_rel,
                full_rel,
            } => {
                // Semi-naive fixpoint iteration
                self.execute_fixpoint(*scc_id, base, recursive, *delta_rel, *full_rel)
            }
            RirNode::TensorMaskedJoin {
                mask_name,
                schema_size,
                left_keys,
                right_keys,
                rel_index,
                head_rel_name,
                max_active_rules,
                head_projection,
                ..
            } => self.execute_tensor_masked_join(
                mask_name,
                *schema_size,
                left_keys,
                right_keys,
                rel_index,
                head_rel_name,
                *max_active_rules,
                head_projection,
            ),
            // Defensive fallback descent for any
            // `execute_node` caller that bypasses the WCOJ dispatch
            // hook (probabilistic eval, neural store walks, etc.).
            // The non-recursive arm in `recursive.rs` short-circuits
            // dispatch-eligible bodies before reaching here; this
            // arm is the safety net for everyone else.
            RirNode::MultiWayJoin { fallback, .. } | RirNode::ChainJoin { fallback, .. } => {
                self.record_wcoj_body_fallback(node);
                self.execute_node(fallback)
            }
        }
    }

    fn combine_join_schemas(left: &Schema, right: &Schema) -> Schema {
        let mut columns = left.columns.clone();
        columns.extend(right.columns.iter().cloned());
        let mut sort_labels = left.sort_labels().to_vec();
        sort_labels.extend(right.sort_labels().iter().cloned());
        Schema::new(columns)
            .with_sort_labels(sort_labels)
            .expect("combined schema sort labels match column arity")
    }

    fn schemas_type_compatible(a: &Schema, b: &Schema) -> bool {
        a.arity() == b.arity() && (0..a.arity()).all(|idx| a.column_type(idx) == b.column_type(idx))
    }

    fn join_keys_compatible(
        left: &Schema,
        right: &Schema,
        left_keys: &[usize],
        right_keys: &[usize],
    ) -> bool {
        left_keys.len() == right_keys.len()
            && left_keys.iter().zip(right_keys.iter()).all(|(&lk, &rk)| {
                matches!(
                    (left.column_type(lk), right.column_type(rk)),
                    (Some(lt), Some(rt)) if lt == rt
                )
            })
    }

    /// Infer the output schema of `node` from store metadata without executing it.
    ///
    /// Returns `None` if any referenced relation is absent or the node requires
    /// runtime schema computation, causing callers to fall back to normal execution.
    pub(crate) fn infer_rir_schema(&self, node: &RirNode) -> Option<Schema> {
        match node {
            RirNode::Unit => Some(Schema::new(vec![])),
            RirNode::Scan { rel } => self
                .get_rel_name(*rel)
                .and_then(|name| self.store.get(name))
                .map(|buf| buf.schema().clone()),
            RirNode::Filter { input, .. } | RirNode::Distinct { input, .. } => {
                self.infer_rir_schema(input)
            }
            RirNode::Project { input, columns } => {
                let input_schema = self.infer_rir_schema(input)?;
                self.project_schema(&input_schema, columns).ok()
            }
            RirNode::Join {
                left,
                right,
                join_type,
                ..
            } => {
                let left_schema = self.infer_rir_schema(left)?;
                let right_schema = self.infer_rir_schema(right)?;
                match join_type {
                    JoinType::Semi | JoinType::Anti => Some(left_schema),
                    JoinType::Inner | JoinType::LeftOuter => {
                        Some(Self::combine_join_schemas(&left_schema, &right_schema))
                    }
                }
            }
            RirNode::Diff { left, right } => {
                let left_schema = self.infer_rir_schema(left)?;
                let _ = self.infer_rir_schema(right)?;
                Some(left_schema)
            }
            RirNode::Union { inputs } => {
                let first = self.infer_rir_schema(inputs.first()?)?;
                for other in &inputs[1..] {
                    let _ = self.infer_rir_schema(other)?;
                }
                Some(first)
            }
            RirNode::MultiWayJoin { fallback, .. } | RirNode::ChainJoin { fallback, .. } => {
                self.infer_rir_schema(fallback)
            }
            RirNode::GroupBy { .. }
            | RirNode::Fixpoint { .. }
            | RirNode::TensorMaskedJoin { .. } => None,
        }
    }

    fn get_or_create_unit_buffer(&mut self) -> Result<CudaBuffer> {
        if let Some(cached) = &self.unit_buffer_cache {
            return self.provider.retain_buffer_shallow(cached);
        }
        let mut d_num_rows = self.provider.memory().alloc::<u32>(1)?;
        self.provider
            .htod_launch_metadata_sync_copy_into(&[1u32], &mut d_num_rows)
            .map_err(|e| XlogError::Kernel(format!("Failed to create unit row count: {}", e)))?;
        let buf = CudaBuffer::from_columns_with_host_count(
            Vec::new(),
            1,
            d_num_rows,
            Schema::new(vec![]),
            1,
        );
        let retained = self.provider.retain_buffer_shallow(&buf)?;
        self.unit_buffer_cache = Some(buf);
        Ok(retained)
    }

    fn get_or_create_empty_unit_buffer(&mut self) -> Result<CudaBuffer> {
        if let Some(cached) = &self.empty_unit_buffer_cache {
            return self.provider.retain_buffer_shallow(cached);
        }
        let buf = self.create_empty_buffer(Schema::new(vec![]))?;
        let retained = self.provider.retain_buffer_shallow(&buf)?;
        self.empty_unit_buffer_cache = Some(buf);
        Ok(retained)
    }

    /// Conservative structural equality check for standard relational RIR subtrees
    /// used to match the lowered stratified-negation idiom `Semi(L, Diff(Project(L, k), R))`.
    fn rir_nodes_equal(a: &RirNode, b: &RirNode) -> bool {
        match (a, b) {
            (RirNode::Unit, RirNode::Unit) => true,
            (RirNode::Scan { rel: a }, RirNode::Scan { rel: b }) => a == b,
            (
                RirNode::Filter {
                    input: ia,
                    predicate: pa,
                },
                RirNode::Filter {
                    input: ib,
                    predicate: pb,
                },
            ) => pa == pb && Self::rir_nodes_equal(ia, ib),
            (
                RirNode::Project {
                    input: ia,
                    columns: ca,
                },
                RirNode::Project {
                    input: ib,
                    columns: cb,
                },
            ) => ca == cb && Self::rir_nodes_equal(ia, ib),
            (
                RirNode::Join {
                    left: la,
                    right: ra,
                    left_keys: lka,
                    right_keys: rka,
                    join_type: jta,
                },
                RirNode::Join {
                    left: lb,
                    right: rb,
                    left_keys: lkb,
                    right_keys: rkb,
                    join_type: jtb,
                },
            ) => {
                jta == jtb
                    && lka == lkb
                    && rka == rkb
                    && Self::rir_nodes_equal(la, lb)
                    && Self::rir_nodes_equal(ra, rb)
            }
            (
                RirNode::Distinct {
                    input: ia,
                    key_cols: ka,
                },
                RirNode::Distinct {
                    input: ib,
                    key_cols: kb,
                },
            ) => ka == kb && Self::rir_nodes_equal(ia, ib),
            (
                RirNode::Diff {
                    left: la,
                    right: ra,
                },
                RirNode::Diff {
                    left: lb,
                    right: rb,
                },
            ) => Self::rir_nodes_equal(la, lb) && Self::rir_nodes_equal(ra, rb),
            (RirNode::Union { inputs: ia }, RirNode::Union { inputs: ib }) => {
                ia.len() == ib.len()
                    && ia
                        .iter()
                        .zip(ib.iter())
                        .all(|(x, y)| Self::rir_nodes_equal(x, y))
            }
            (
                RirNode::GroupBy {
                    input: ia,
                    key_cols: ka,
                    aggs: aa,
                },
                RirNode::GroupBy {
                    input: ib,
                    key_cols: kb,
                    aggs: ab,
                },
            ) => ka == kb && aa == ab && Self::rir_nodes_equal(ia, ib),
            _ => false,
        }
    }

    /// Match the lowered stratified-negation idiom:
    /// `Semi(left, Diff(Project(left, left_keys), neg))` with `right_keys == 0..k`.
    /// Returns `(neg_inner, neg_key_cols)` so the caller can dispatch a single
    /// `Anti(left, neg_inner)` join without duplicating `left` or running `Diff`.
    pub(crate) fn extract_fused_anti_join_right<'a>(
        left: &RirNode,
        right: &'a RirNode,
        left_keys: &[usize],
        right_keys: &[usize],
    ) -> Option<(&'a RirNode, Vec<usize>)> {
        if left_keys.is_empty()
            || right_keys.len() != left_keys.len()
            || !right_keys.iter().enumerate().all(|(i, &k)| k == i)
        {
            return None;
        }
        let RirNode::Diff {
            left: diff_left,
            right: diff_right,
        } = right
        else {
            return None;
        };
        let diff_left_matches = match diff_left.as_ref() {
            RirNode::Project { input, columns } => {
                Self::rir_nodes_equal(input.as_ref(), left)
                    && columns.len() == left_keys.len()
                    && columns
                        .iter()
                        .zip(left_keys.iter())
                        .all(|(expr, &k)| matches!(expr, ProjectExpr::Column(c) if *c == k))
            }
            other => {
                Self::rir_nodes_equal(other, left)
                    && left_keys.iter().enumerate().all(|(i, &k)| k == i)
            }
        };
        if !diff_left_matches {
            return None;
        }
        if let RirNode::Project {
            input: neg_inner,
            columns: neg_cols,
        } = diff_right.as_ref()
        {
            if neg_cols.len() == left_keys.len()
                && neg_cols
                    .iter()
                    .all(|expr| matches!(expr, ProjectExpr::Column(_)))
            {
                let keys: Vec<usize> = neg_cols
                    .iter()
                    .map(|expr| match expr {
                        ProjectExpr::Column(c) => *c,
                        ProjectExpr::Computed(_, _) => unreachable!(),
                    })
                    .collect();
                return Some((neg_inner.as_ref(), keys));
            }
        }
        Some((diff_right.as_ref(), (0..left_keys.len()).collect()))
    }

    fn filter_chain_parts(node: &RirNode) -> (&RirNode, Vec<&xlog_ir::Expr>) {
        let mut predicates = Vec::new();
        let mut base = node;
        while let RirNode::Filter { input, predicate } = base {
            predicates.push(predicate);
            base = input;
        }
        predicates.reverse();
        (base, predicates)
    }

    fn execute_filter_chain(&mut self, node: &RirNode) -> Result<CudaBuffer> {
        let (base, predicates) = Self::filter_chain_parts(node);
        let input_buf = self.execute_node(base)?;
        let input_rows = input_buf.num_rows();
        let start = self.profiler.start_op();
        let result = if predicates.len() == 1 {
            self.execute_filter(&input_buf, predicates[0])?
        } else {
            self.execute_filter_conjunction(&input_buf, &predicates)?
        };
        if let Some(start) = start {
            let mem = self.provider.memory().allocated_bytes();
            self.profiler
                .record_op("filter", input_rows, result.num_rows(), start, mem);
            self.profiler.record_peak_memory(mem);
        }
        Ok(result)
    }

    fn extract_single_u64_eq_guard(predicates: &[&xlog_ir::Expr]) -> Option<u64> {
        if predicates.len() != 1 {
            return None;
        }
        let xlog_ir::Expr::Compare {
            left,
            op: xlog_ir::CompareOp::Eq,
            right,
        } = predicates[0]
        else {
            return None;
        };
        let const_val = match (left.as_ref(), right.as_ref()) {
            (xlog_ir::Expr::Column(0), xlog_ir::Expr::Const(v))
            | (xlog_ir::Expr::Const(v), xlog_ir::Expr::Column(0)) => v,
            _ => return None,
        };
        match const_val {
            xlog_ir::ConstValue::U64(v) => Some(*v),
            _ => None,
        }
    }

    /// Evaluate a zero-column existence guard `Project([], Filter*(Scan(rel), ...))`
    /// without compacting any data columns. For tiny (<= 64 row) single-column `u64`
    /// sets (when strict D2H mode is off), caches the relation's host values by
    /// store version so repeated rule-enable and action-selector checks execute in O(1).
    fn try_execute_zero_arity_guard(&mut self, base: &RirNode) -> Result<Option<CudaBuffer>> {
        let (filter_base, predicates) = Self::filter_chain_parts(base);
        if predicates.is_empty() {
            return Ok(None);
        }

        const SMALL_U64_SET_CACHE_MAX_ROWS: u32 = 64;
        if let RirNode::Scan { rel } = filter_base {
            if !self.provider.strict_deterministic_d2h_enabled() {
                if let Some(target) = Self::extract_single_u64_eq_guard(&predicates) {
                    if let Some(rel_name) = self.get_rel_name(*rel).map(str::to_owned) {
                        if let (Some(buf), Some(version)) =
                            (self.store.get(&rel_name), self.store.version(&rel_name))
                        {
                            if buf.arity() == 1
                                && buf.schema().column_type(0) == Some(ScalarType::U64)
                            {
                                let row_count = self.buffer_row_count(buf)?;
                                if row_count == 0 {
                                    self.stats.record_access(*rel);
                                    return Ok(Some(self.get_or_create_empty_unit_buffer()?));
                                }
                                if row_count <= SMALL_U64_SET_CACHE_MAX_ROWS {
                                    self.stats.record_access(*rel);
                                    let exists = match self.small_u64_set_cache.get(&rel_name) {
                                        Some((cached_ver, vals)) if *cached_ver == version => {
                                            vals.contains(&target)
                                        }
                                        _ => {
                                            let vals =
                                                self.provider.download_column::<u64>(buf, 0)?;
                                            let hit = vals.contains(&target);
                                            self.small_u64_set_cache
                                                .insert(rel_name, (version, vals));
                                            hit
                                        }
                                    };
                                    return Ok(Some(if exists {
                                        self.get_or_create_unit_buffer()?
                                    } else {
                                        self.get_or_create_empty_unit_buffer()?
                                    }));
                                }
                            }
                        }
                    }
                }
            }
        }

        // General GPU existence count: evaluate the fused predicate mask and count
        // matching rows via `count_mask` without prefix-sum or column compaction.
        let input_buf = self.execute_node(filter_base)?;
        if input_buf.is_empty() || self.buffer_row_count(&input_buf)? == 0 {
            return Ok(Some(self.get_or_create_empty_unit_buffer()?));
        }
        let mask = self.eval_predicate_conjunction_mask_gpu(&input_buf, &predicates)?;
        let count = self.provider.count_device_mask(&input_buf, &mask)?;
        if count == 0 {
            Ok(Some(self.get_or_create_empty_unit_buffer()?))
        } else if count == 1 {
            Ok(Some(self.get_or_create_unit_buffer()?))
        } else {
            Ok(Some(
                self.provider
                    .create_zero_arity_buffer(Schema::new(vec![]), count)?,
            ))
        }
    }

    fn project_chain_parts(node: &RirNode) -> (&RirNode, Vec<&[ProjectExpr]>) {
        let mut projections = Vec::new();
        let mut base = node;
        while let RirNode::Project { input, columns } = base {
            projections.push(columns.as_slice());
            base = input;
        }
        projections.reverse();
        (base, projections)
    }

    fn execute_project_chain(&mut self, node: &RirNode) -> Result<CudaBuffer> {
        let (base, projections) = Self::project_chain_parts(node);
        if projections.len() == 1 && projections[0].is_empty() {
            if let Some(guard_result) = self.try_execute_zero_arity_guard(base)? {
                return Ok(guard_result);
            }
        }
        let mut result = self.execute_node(base)?;
        for columns in projections {
            let input = result;
            let input_rows = input.num_rows();
            let start = self.profiler.start_op();
            let projected = self.execute_project(&input, columns)?;
            if let Some(start) = start {
                let mem = self.provider.memory().allocated_bytes();
                self.profiler
                    .record_op("project", input_rows, projected.num_rows(), start, mem);
                self.profiler.record_peak_memory(mem);
            }
            result = projected;
        }
        Ok(result)
    }

    /// Execute a Join node
    ///
    /// Delegates to the kernel provider's hash_join_v2 which supports all join types natively.
    #[expect(
        clippy::too_many_arguments,
        reason = "join dispatch keeps the two inputs, key sets, join semantics, and optional relation identities explicit"
    )]
    fn execute_join(
        &mut self,
        left: &CudaBuffer,
        right: &CudaBuffer,
        left_keys: &[usize],
        right_keys: &[usize],
        join_type: JoinType,
        left_rel: Option<RelId>,
        right_rel: Option<RelId>,
        right_cse_key: Option<super::CommonSubexpressionKey>,
    ) -> Result<CudaBuffer> {
        // Convert IR JoinType to CUDA JoinType (used by adaptive
        // indexing and the hash fallback below).
        let cuda_join_type = match join_type {
            JoinType::Inner => CudaJoinType::Inner,
            JoinType::Semi => CudaJoinType::Semi,
            JoinType::Anti => CudaJoinType::Anti,
            JoinType::LeftOuter => CudaJoinType::LeftOuter,
        };

        // Output buffer set by nested-loop dispatch,
        // adaptive indexing, or the hash fallback. All three
        // paths flow through the shared `record_join_result`
        // feedback block at the end of this fn.
        let mut out: Option<CudaBuffer> = None;

        // Nested-loop dispatch precedes adaptive indexing
        // and hash fallback. On predicate + threshold pass,
        // route to `nested_loop_join_v2_inner_u32_1key` and
        // bump the dispatch counter; do NOT early-return —
        // leave the result in `out` so the shared feedback
        // block observes it. Otherwise leave `out` unchanged.
        //
        // Threshold check uses logical row counts via
        // `provider.device_row_count(...)` (NOT `row_cap`), with
        // `checked_mul` fail-closed on overflow before comparing
        // against the nested-loop total-row threshold.
        if eligible_for_nested_loop(left, right, left_keys, right_keys, join_type) {
            let num_left = self.provider.device_row_count(left)? as u64;
            let num_right = self.provider.device_row_count(right)? as u64;
            let in_threshold = num_left
                .checked_mul(num_right)
                .map(|p| p <= NESTED_LOOP_TOTAL_THRESHOLD)
                .unwrap_or(false);
            if in_threshold {
                out = Some(self.provider.nested_loop_join_v2_inner_u32_1key(
                    left,
                    right,
                    left_keys[0],
                    right_keys[0],
                )?);
                self.nested_loop_dispatch_count += 1;
            }
        }

        // Adaptive indexing: opportunistically reuse cached
        // build-side hash tables when the right side is a base
        // relation scan and has become "hot" in runtime
        // statistics. Only runs if nested-loop dispatch did not
        // dispatch.
        if out.is_none() && self.config.resolved_persistent_hash_indexes()? {
            if let Some(build_rel) = right_rel {
                let build_heat = self
                    .stats
                    .get_relation_stats(build_rel)
                    .map(|s| s.heat)
                    .unwrap_or(0.0);
                let est_index_bytes = estimate_join_index_bytes(right, right_keys);
                let budget_bytes = self.provider.memory().budget().device_bytes;
                let remaining_bytes = self.provider.memory().remaining_bytes();

                let should_index = self.join_index_cache.should_build(
                    est_index_bytes,
                    build_heat,
                    remaining_bytes,
                    budget_bytes,
                );

                if let Some(build_name) = self.get_rel_name(build_rel).map(|s| s.to_string()) {
                    if let Some(version) = self.store.version(&build_name) {
                        let key = JoinIndexKey::new(
                            build_rel,
                            version,
                            right_keys.to_vec(),
                            right.schema(),
                            self.provider.device().ordinal() as u32,
                        );

                        let indexed_result = {
                            self.join_index_cache.get(&key).map(|index| {
                                self.provider.hash_join_v2_with_index(
                                    left,
                                    right,
                                    left_keys,
                                    right_keys,
                                    cuda_join_type,
                                    index,
                                    None,
                                )
                            })
                        };
                        if let Some(indexed_result) = indexed_result {
                            match indexed_result {
                                Ok(joined) => out = Some(joined),
                                Err(err) if is_join_index_mismatch(&err) => {
                                    self.join_index_cache.remove_stale(&key);
                                }
                                Err(err) => return Err(err),
                            }
                        } else if should_index {
                            let background_build = self
                                .config
                                .resolved_persistent_hash_index_background_build()?;
                            if background_build {
                                self.join_index_cache.record_background_build_request();
                            }
                            let build_result = if background_build {
                                self.provider
                                    .build_join_index_v2_background(right, right_keys)
                            } else {
                                self.provider.build_join_index_v2(right, right_keys)
                            };
                            match build_result {
                                Ok(index) => {
                                    if background_build {
                                        self.join_index_cache.record_background_build_complete();
                                        self.join_index_cache.insert(key, index);
                                        self.join_index_cache.record_background_build_deferred();
                                        if let Some(stats) =
                                            self.stats.get_relation_stats_mut(build_rel)
                                        {
                                            stats.has_index = true;
                                        }
                                    } else {
                                        match self.provider.hash_join_v2_with_index(
                                            left,
                                            right,
                                            left_keys,
                                            right_keys,
                                            cuda_join_type,
                                            &index,
                                            None,
                                        ) {
                                            Ok(joined) => {
                                                self.join_index_cache.insert(key, index);
                                                if let Some(stats) =
                                                    self.stats.get_relation_stats_mut(build_rel)
                                                {
                                                    stats.has_index = true;
                                                }
                                                out = Some(joined);
                                            }
                                            Err(err) if is_join_index_mismatch(&err) => {}
                                            Err(err) => return Err(err),
                                        }
                                    }
                                }
                                Err(_) => {
                                    // If indexing fails (e.g., memory pressure), fall back to normal join.
                                }
                            }
                        }
                    }
                }
            }
            if out.is_none() {
                if let Some(cse_key) = right_cse_key {
                    const CSE_JOIN_INDEX_MIN_ROWS: u32 = 256;
                    const CSE_JOIN_INDEX_MAX_ENTRIES: usize = 32;
                    let right_rows = self.buffer_row_count(right)?;
                    if right_rows >= CSE_JOIN_INDEX_MIN_ROWS {
                        let cache_key = (cse_key, right_keys.to_vec());
                        let cached_res = self.cse_join_index_cache.get(&cache_key).map(|index| {
                            self.provider.hash_join_v2_with_index(
                                left,
                                right,
                                left_keys,
                                right_keys,
                                cuda_join_type,
                                index,
                                None,
                            )
                        });
                        if let Some(res) = cached_res {
                            match res {
                                Ok(joined) => out = Some(joined),
                                Err(err) if is_join_index_mismatch(&err) => {
                                    self.cse_join_index_cache.remove(&cache_key);
                                }
                                Err(err) => return Err(err),
                            }
                        } else if self.cse_join_index_cache.len() < CSE_JOIN_INDEX_MAX_ENTRIES {
                            let est_index_bytes = estimate_join_index_bytes(right, right_keys);
                            let budget_bytes = self.provider.memory().budget().device_bytes;
                            let remaining_bytes = self.provider.memory().remaining_bytes();
                            if remaining_bytes >= est_index_bytes.saturating_add(budget_bytes / 10)
                            {
                                if let Ok(index) =
                                    self.provider.build_join_index_v2(right, right_keys)
                                {
                                    match self.provider.hash_join_v2_with_index(
                                        left,
                                        right,
                                        left_keys,
                                        right_keys,
                                        cuda_join_type,
                                        &index,
                                        None,
                                    ) {
                                        Ok(joined) => {
                                            self.cse_join_index_cache.insert(cache_key, index);
                                            out = Some(joined);
                                        }
                                        Err(err) if is_join_index_mismatch(&err) => {}
                                        Err(err) => return Err(err),
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } // end adaptive-indexing gate

        let out = match out {
            Some(buf) => buf,
            None => {
                self.provider
                    .hash_join_v2(left, right, left_keys, right_keys, cuda_join_type)?
            }
        };

        if let (Some(l), Some(r)) = (left_rel, right_rel) {
            let input_rows = left.num_rows().saturating_mul(right.num_rows());
            self.record_adaptive_join_observation(
                l,
                r,
                left_keys,
                right_keys,
                input_rows,
                out.num_rows(),
            );
            self.stats.record_join_result(
                l,
                r,
                left_keys.to_vec(),
                right_keys.to_vec(),
                input_rows,
                out.num_rows(),
            );
        }

        Ok(out)
    }

    /// Execute a GroupBy node
    ///
    /// Delegates to the kernel provider's groupby_multi_agg for multi-aggregation support.
    fn execute_groupby(
        &self,
        input: &CudaBuffer,
        key_cols: &[usize],
        aggs: &[(usize, AggOp)],
    ) -> Result<CudaBuffer> {
        if aggs.is_empty() {
            // No aggregations: just distinct on key columns
            return self.provider.dedup(input, key_cols);
        }

        // Use multi-aggregation groupby
        self.provider.groupby_multi_agg(input, key_cols, aggs)
    }

    /// Execute a Union node
    ///
    /// Combines multiple input buffers into one using GPU-native operation.
    pub(super) fn execute_union(&self, inputs: &[CudaBuffer]) -> Result<CudaBuffer> {
        if inputs.is_empty() {
            return self.provider.create_empty_buffer(Schema::new(vec![]));
        }

        if inputs.len() == 1 {
            return self.clone_buffer(&inputs[0]);
        }

        // Multiway union: one concat + sort + dedup over all inputs instead
        // of re-sorting a growing accumulator per input.
        let input_refs: Vec<&CudaBuffer> = inputs.iter().collect();
        self.provider.union_many_gpu(&input_refs)
    }

    /// Execute a Distinct node
    ///
    /// Removes duplicate rows based on key columns.
    pub(super) fn execute_distinct(
        &self,
        input: &CudaBuffer,
        key_cols: &[usize],
    ) -> Result<CudaBuffer> {
        self.provider.dedup(input, key_cols)
    }

    /// Execute a Diff node
    ///
    /// Returns rows in left that are not in right using GPU-native operation.
    pub(super) fn execute_diff(&self, left: &CudaBuffer, right: &CudaBuffer) -> Result<CudaBuffer> {
        self.provider.diff_gpu(left, right)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "tensor-masked join dispatch keeps the registered mask, relation catalog, output identity, and projection contract explicit"
    )]
    fn execute_tensor_masked_join(
        &mut self,
        mask_name: &str,
        schema_size: usize,
        left_keys: &[usize],
        right_keys: &[usize],
        rel_index: &[(RelId, String)],
        head_rel_name: &str,
        max_active_rules: usize,
        head_projection: &[usize],
    ) -> Result<CudaBuffer> {
        // No-op when no mask is registered. Return an empty buffer with
        // the head relation's schema (not Schema::new(vec![])) to prevent
        // schema corruption when execute_non_recursive_scc stores the result.
        let ilp_mask = match self.ilp_registry.get_mask(mask_name) {
            Some(mask) => mask,
            None => {
                self.ilp_last_result = Some(IlpTaggedResult {
                    entries: Vec::new(),
                });
                // Fail hard if the head relation is missing from the store.
                let schema = self
                    .store
                    .get(head_rel_name)
                    .map(|buf| buf.schema().clone())
                    .ok_or_else(|| {
                        XlogError::Execution(format!(
                            "TensorMaskedJoin: head relation '{}' not found in store \
                         (was load_facts_into_store called?)",
                            head_rel_name
                        ))
                    })?;
                return self.provider.create_empty_buffer(schema);
            }
        };

        let start = self.profiler.start_op();

        let head_k = rel_index
            .iter()
            .position(|(_, name)| name == head_rel_name)
            .ok_or_else(|| {
                XlogError::Execution(format!(
                    "TensorMaskedJoin: head relation '{}' not found in rel_index",
                    head_rel_name
                ))
            })? as u32;

        let mut tag_entries: Vec<IlpTagEntry> = Vec::new();
        let mut process_rule = |i: u32,
                                j: u32,
                                k: u32,
                                strict_candidate_idx: Option<usize>,
                                strict_flags: Option<&CudaBuffer>|
         -> Result<()> {
            if k != head_k {
                return Ok(());
            }

            let (_, left_name) = &rel_index[i as usize];
            let (_, right_name) = &rel_index[j as usize];

            let left_buf = match self.store.get(left_name) {
                Some(buf) if buf.arity() > 0 => buf,
                _ => return Ok(()),
            };
            let right_buf = match self.store.get(right_name) {
                Some(buf) if buf.arity() > 0 => buf,
                _ => return Ok(()),
            };

            // Skip arity-mismatched relations: the join keys are fixed by
            // the learnable rule template, so the mapped relation must have
            // enough columns for every key index. Relations with matching
            // arity but different semantic column meanings will join without
            // error; semantic correctness of the mask is the optimizer's
            // responsibility.
            let left_max_key = left_keys.iter().copied().max().unwrap_or(0);
            let right_max_key = right_keys.iter().copied().max().unwrap_or(0);
            if left_buf.arity() <= left_max_key || right_buf.arity() <= right_max_key {
                return Ok(());
            }

            let joined = self.provider.hash_join_v2(
                left_buf,
                right_buf,
                left_keys,
                right_keys,
                CudaJoinType::Inner,
            )?;

            // Project join result to head schema columns if projection is specified.
            // The join produces [left_cols..., right_cols...] but the head may only
            // need a subset (e.g. reach(X,Y) from b1(X,Z) join b2(Z,Y) needs cols 0,3).
            let projected = if !head_projection.is_empty() && head_projection.len() < joined.arity()
            {
                let proj_exprs: Vec<ProjectExpr> = head_projection
                    .iter()
                    .map(|&col| ProjectExpr::Column(col))
                    .collect();
                self.execute_project(&joined, &proj_exprs)?
            } else {
                joined
            };

            let projected = if let (Some(candidate_idx), Some(active_flags)) =
                (strict_candidate_idx, strict_flags)
            {
                self.provider.filter_buffer_by_candidate_flag(
                    &projected,
                    active_flags,
                    candidate_idx,
                )?
            } else {
                projected
            };

            // Use the public helper instead of the private device_row_count.
            let num_rows = read_device_row_count(&self.provider, &projected)? as u32;

            if num_rows > 0 {
                tag_entries.push(IlpTagEntry {
                    i,
                    j,
                    k,
                    num_rows,
                    buffer: Some(projected),
                });
            }
            Ok(())
        };

        let active_rule_count = match ilp_mask {
            IlpMask::Dense { hard, soft, .. } => {
                let active_rules = self.provider.extract_active_rule_indices(
                    hard,
                    soft,
                    schema_size,
                    max_active_rules,
                )?;
                let count = active_rules.len() as u64;
                for &(i, j, k) in &active_rules {
                    process_rule(i, j, k, None, None)?;
                }
                count
            }
            IlpMask::Sparse { active_entries, .. } => {
                let limit = max_active_rules.min(active_entries.len());
                for &(i, j, k) in &active_entries[..limit] {
                    process_rule(i, j, k, None, None)?;
                }
                limit as u64
            }
            IlpMask::SparseDevice {
                candidate_order,
                active_flags,
                selected_count,
                ..
            } => {
                if *selected_count > 0 {
                    for (candidate_idx, &(i, j, k)) in candidate_order.iter().enumerate() {
                        process_rule(i, j, k, Some(candidate_idx), Some(active_flags))?;
                    }
                }
                (*selected_count).min(max_active_rules) as u64
            }
        };

        // Union per-rule results by head relation index, borrowing buffers from tag_entries.
        let mut bufs_by_k: HashMap<u32, Vec<&CudaBuffer>> = HashMap::new();
        for entry in &tag_entries {
            if let Some(ref buf) = entry.buffer {
                bufs_by_k.entry(entry.k).or_default().push(buf);
            }
        }

        for (k, buffers) in bufs_by_k {
            let (_, target_name) = &rel_index[k as usize];

            // One multiway union per head instead of one union per buffer:
            // re-sorting a growing accumulator per rule goes quadratic in
            // rules per head. A single buffer deduplicates the same way the
            // old union-with-empty did.
            let union_buf = self.provider.union_many_gpu(&buffers)?;

            // Diff against existing and merge
            if let Some(existing) = self.store.get(target_name) {
                let delta = self.provider.diff_gpu(&union_buf, existing)?;
                if !delta.is_empty() {
                    let merged = self.provider.union_gpu(existing, &delta)?;
                    self.store_put(target_name, merged);
                }
            } else {
                let key_cols: Vec<usize> = (0..union_buf.arity()).collect();
                let deduped = self.provider.dedup(&union_buf, &key_cols)?;
                self.store_put(target_name, deduped);
            }
        }

        // Store tag entries with retained buffers.
        self.ilp_last_result = Some(IlpTaggedResult {
            entries: tag_entries,
        });

        if let Some(start) = start {
            let mem = self.provider.memory().allocated_bytes();
            self.profiler
                .record_op("TensorMaskedJoin", 0, active_rule_count, start, mem);
        }

        // Return empty with head schema (results routed via store).
        let schema = self
            .store
            .get(head_rel_name)
            .map(|buf| buf.schema().clone())
            .ok_or_else(|| {
                XlogError::Execution(format!(
                    "TensorMaskedJoin: head relation '{}' not found in store \
                 (was load_facts_into_store called?)",
                    head_rel_name
                ))
            })?;
        self.provider.create_empty_buffer(schema)
    }
}
