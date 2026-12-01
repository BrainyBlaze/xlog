//! GPU evaluator for XGCF circuits (CUDA).

use std::ffi::c_void;

use crate::memory::TrackedCudaSlice;
use crate::provider::{
    arith_kernels, d4_kernels, filter_kernels, ARITH_MODULE, D4_MODULE, FILTER_MODULE,
};
use crate::{circuit_kernels, AsKernelParam, CudaKernelProvider, LaunchAsync, CIRCUIT_MODULE};
use cudarc::driver::LaunchConfig;
use xlog_core::{Result, XlogError};

use crate::gpu_scan::exclusive_scan_u32_inplace;
use xlog_ir::circuit_numeric::validate_circuit_log_weight_pair;
#[cfg(feature = "host-io")]
use xlog_ir::circuit_numeric::{validate_circuit_gradient_values, validate_circuit_value};
use xlog_ir::semantic_measure::{SemiringKind, Xgcf, XgcfNodeType};

/// Device-resident circuit buffers produced by the GPU compiler.
///
/// This matches the XGCF node layout used by `kernels/circuit.cu` and the SAT verifier CNF encoder
/// in `kernels/sat.cu`.
pub struct GpuCircuitBuilder {
    /// Device opcode for every circuit node.
    pub node_type: TrackedCudaSlice<u8>,
    /// Device CSR offsets into [`Self::child_indices`].
    pub child_offsets: TrackedCudaSlice<u32>,
    /// Device-resident flattened child indices.
    pub child_indices: TrackedCudaSlice<u32>,
    /// Signed DIMACS literal for every literal node.
    pub lit: TrackedCudaSlice<i32>,
    /// Choice-variable identifier for every decision node.
    pub decision_var: TrackedCudaSlice<u32>,
    /// False-branch child for every decision node.
    pub decision_child_false: TrackedCudaSlice<u32>,
    /// True-branch child for every decision node.
    pub decision_child_true: TrackedCudaSlice<u32>,
}

/// Device layout metadata for XGCF construction.
pub struct GpuCircuitLayout {
    /// Node-buffer capacity.
    pub num_nodes: u32,
    /// Edge-buffer capacity.
    pub num_edges: u32,
    /// Number of topological evaluation levels.
    pub num_levels: u32,
    /// Device CSR offsets into [`Self::level_nodes`].
    pub level_offsets: TrackedCudaSlice<u32>,
    /// Device node indices ordered by evaluation level.
    pub level_nodes: TrackedCudaSlice<u32>,
    /// Circuit root node identifier.
    pub root: u32,
    /// Largest DIMACS variable represented by the circuit.
    pub max_var: u32,
    /// Optional device scalar containing the authoritative node count.
    pub num_nodes_device: Option<TrackedCudaSlice<u32>>,
    /// Optional device scalar containing the authoritative edge count.
    pub num_edges_device: Option<TrackedCudaSlice<u32>>,
}

/// Device-resident XGCF circuit and reusable evaluation workspaces.
pub struct GpuXgcf {
    node_type: TrackedCudaSlice<u8>,
    child_offsets: TrackedCudaSlice<u32>,
    child_indices: TrackedCudaSlice<u32>,
    lit: TrackedCudaSlice<i32>,
    decision_var: TrackedCudaSlice<u32>,
    decision_child_false: TrackedCudaSlice<u32>,
    decision_child_true: TrackedCudaSlice<u32>,
    level_nodes: TrackedCudaSlice<u32>,
    level_offsets: TrackedCudaSlice<u32>,
    /// Optional host mirror for efficient per-level launch sizing when the circuit was uploaded
    /// from host (`GpuXgcf::upload`). GPU-native compilation paths do not populate this.
    level_offsets_host: Option<Vec<u32>>,
    node_cap: u32,
    edge_cap: u32,
    num_levels: u32,
    root: u32,
    max_var: u32,
    meta_num_nodes: TrackedCudaSlice<u32>,
    meta_num_edges: TrackedCudaSlice<u32>,
    var_log_true: TrackedCudaSlice<f64>,
    var_log_false: TrackedCudaSlice<f64>,
    values: TrackedCudaSlice<f64>,
    adj: TrackedCudaSlice<f64>,
    grad_true: TrackedCudaSlice<f64>,
    grad_false: TrackedCudaSlice<f64>,
    free_var_mask: Option<TrackedCudaSlice<u8>>,
}

fn checked_gpu_u32_len(context: &str, len: usize) -> Result<u32> {
    u32::try_from(len)
        .map_err(|_| XlogError::Compilation(format!("{context} exceeds u32::MAX: {len}")))
}

fn checked_gpu_len_add_one(context: &str, len: usize) -> Result<usize> {
    len.checked_add(1)
        .ok_or_else(|| XlogError::Compilation(format!("{context} length overflow")))
}

fn checked_gpu_launch_blocks(context: &str, item_count: usize, block_size: u32) -> Result<u32> {
    let item_count = u32::try_from(item_count).map_err(|_| {
        XlogError::Kernel(format!(
            "{context} launch item count exceeds u32::MAX: {item_count}"
        ))
    })?;
    item_count
        .checked_add(block_size - 1)
        .map(|rounded| rounded / block_size)
        .ok_or_else(|| XlogError::Kernel(format!("{context} launch grid overflow")))
}

fn checked_host_level_width(level_offsets: &[u32], level: usize) -> Result<usize> {
    let start = level_offsets[level];
    let end = level_offsets[level + 1];
    if end < start {
        return Err(XlogError::Compilation(format!(
            "XGCF invariant violation: level_offsets decrease at level {} ({} > {})",
            level, start, end
        )));
    }
    Ok((end - start) as usize)
}

fn validate_xgcf_for_gpu_upload(circuit: &Xgcf) -> Result<(u32, u32, u32)> {
    let n = circuit.node_type.len();
    if n == 0 {
        return Err(XlogError::Compilation(
            "GPU XGCF upload requires at least one node".to_string(),
        ));
    }
    let node_count = checked_gpu_u32_len("GPU XGCF node count", n)?;
    let child_offsets_len = checked_gpu_len_add_one("GPU XGCF child_offsets", n)?;
    if circuit.child_offsets.len() != child_offsets_len {
        return Err(XlogError::Compilation(format!(
            "XGCF invariant violation: child_offsets len {} != num_nodes+1 ({})",
            circuit.child_offsets.len(),
            child_offsets_len
        )));
    }
    if circuit.lit.len() != n
        || circuit.decision_var.len() != n
        || circuit.decision_child_false.len() != n
        || circuit.decision_child_true.len() != n
    {
        return Err(XlogError::Compilation(
            "XGCF invariant violation: per-node arrays length mismatch".to_string(),
        ));
    }

    let edge_count = checked_gpu_u32_len("GPU XGCF edge count", circuit.child_indices.len())?;
    let mut previous_offset = 0u32;
    for (idx, &offset) in circuit.child_offsets.iter().enumerate() {
        if offset < previous_offset {
            return Err(XlogError::Compilation(format!(
                "XGCF invariant violation: child_offsets decrease at index {} ({} > {})",
                idx, previous_offset, offset
            )));
        }
        if offset > edge_count {
            return Err(XlogError::Compilation(format!(
                "XGCF invariant violation: child_offsets[{}] {} exceeds child_indices len {}",
                idx, offset, edge_count
            )));
        }
        previous_offset = offset;
    }
    if previous_offset != edge_count {
        return Err(XlogError::Compilation(format!(
            "XGCF invariant violation: final child offset {} != child_indices len {}",
            previous_offset, edge_count
        )));
    }
    for (edge, &child) in circuit.child_indices.iter().enumerate() {
        if child >= node_count {
            return Err(XlogError::Compilation(format!(
                "XGCF invariant violation: child_indices[{}] {} out of bounds (num_nodes={})",
                edge, child, node_count
            )));
        }
    }

    for (idx, &ty) in circuit.node_type.iter().enumerate() {
        match ty {
            XgcfNodeType::Const0 | XgcfNodeType::Const1 => {}
            XgcfNodeType::Lit => {
                if circuit.lit[idx] == 0 {
                    return Err(XlogError::Compilation(format!(
                        "XGCF invariant violation: LIT node {} has lit=0",
                        idx
                    )));
                }
            }
            XgcfNodeType::And | XgcfNodeType::Or => {
                if circuit.child_offsets[idx] == circuit.child_offsets[idx + 1] {
                    return Err(XlogError::Compilation(format!(
                        "XGCF invariant violation: {:?} node {} has no children",
                        ty, idx
                    )));
                }
            }
            XgcfNodeType::Decision => {
                if circuit.decision_var[idx] == 0 {
                    return Err(XlogError::Compilation(format!(
                        "XGCF invariant violation: DECISION node {} has var=0",
                        idx
                    )));
                }
                if circuit.decision_child_false[idx] >= node_count {
                    return Err(XlogError::Compilation(format!(
                        "XGCF invariant violation: DECISION node {} false child {} out of bounds",
                        idx, circuit.decision_child_false[idx]
                    )));
                }
                if circuit.decision_child_true[idx] >= node_count {
                    return Err(XlogError::Compilation(format!(
                        "XGCF invariant violation: DECISION node {} true child {} out of bounds",
                        idx, circuit.decision_child_true[idx]
                    )));
                }
            }
        }
    }

    if circuit.level_offsets.is_empty() || circuit.level_offsets[0] != 0 {
        return Err(XlogError::Compilation(
            "XGCF invariant violation: level_offsets must start at 0".to_string(),
        ));
    }
    let level_nodes_len =
        checked_gpu_u32_len("GPU XGCF level_nodes len", circuit.level_nodes.len())?;
    let mut previous_level_offset = 0u32;
    for (idx, &offset) in circuit.level_offsets.iter().enumerate() {
        if offset < previous_level_offset {
            return Err(XlogError::Compilation(format!(
                "XGCF invariant violation: level_offsets decrease at index {} ({} > {})",
                idx, previous_level_offset, offset
            )));
        }
        if offset > level_nodes_len {
            return Err(XlogError::Compilation(format!(
                "XGCF invariant violation: level_offsets[{}] {} exceeds level_nodes len {}",
                idx, offset, level_nodes_len
            )));
        }
        previous_level_offset = offset;
    }
    if previous_level_offset != level_nodes_len {
        return Err(XlogError::Compilation(format!(
            "XGCF invariant violation: level_offsets last {} != level_nodes.len {}",
            previous_level_offset, level_nodes_len
        )));
    }
    for (idx, &node) in circuit.level_nodes.iter().enumerate() {
        if node >= node_count {
            return Err(XlogError::Compilation(format!(
                "XGCF invariant violation: level_nodes[{}] {} out of bounds (num_nodes={})",
                idx, node, node_count
            )));
        }
    }
    let num_levels_usize = circuit.level_offsets.len() - 1;
    let num_levels = checked_gpu_u32_len("GPU XGCF level count", num_levels_usize)?;
    if num_levels == 0 {
        return Err(XlogError::Compilation(
            "GPU XGCF upload requires at least one level".to_string(),
        ));
    }

    if circuit.roots.len() != 1 {
        return Err(XlogError::Compilation(format!(
            "GPU XGCF eval expects exactly 1 root, got {}",
            circuit.roots.len()
        )));
    }
    if circuit.roots[0] >= node_count {
        return Err(XlogError::Compilation(format!(
            "XGCF invariant violation: root {} out of bounds (num_nodes={})",
            circuit.roots[0], node_count
        )));
    }

    Ok((node_count, edge_count, num_levels))
}

impl GpuXgcf {
    /// Constructs a validated GPU circuit from existing device buffers and layout metadata.
    pub fn from_device(
        builder: GpuCircuitBuilder,
        layout: GpuCircuitLayout,
        provider: &CudaKernelProvider,
    ) -> Result<GpuXgcf> {
        if layout.num_nodes == 0 {
            return Err(XlogError::Compilation(
                "GpuXgcf::from_device requires num_nodes > 0".to_string(),
            ));
        }
        if layout.root >= layout.num_nodes {
            return Err(XlogError::Compilation(format!(
                "GpuXgcf::from_device: root {} out of bounds (num_nodes={})",
                layout.root, layout.num_nodes
            )));
        }
        if layout.num_levels == 0 {
            return Err(XlogError::Compilation(
                "GpuXgcf::from_device requires num_levels > 0".to_string(),
            ));
        }

        let num_nodes = layout.num_nodes as usize;
        let num_edges = layout.num_edges as usize;
        let node_cap = builder.node_type.len();
        if num_nodes == 0 || num_nodes > node_cap {
            return Err(XlogError::Compilation(
                "GpuXgcf::from_device: num_nodes out of bounds".to_string(),
            ));
        }
        let child_offsets_len =
            checked_gpu_len_add_one("GpuXgcf::from_device child_offsets", node_cap)?;
        if builder.child_offsets.len() != child_offsets_len
            || builder.lit.len() != node_cap
            || builder.decision_var.len() != node_cap
            || builder.decision_child_false.len() != node_cap
            || builder.decision_child_true.len() != node_cap
        {
            return Err(XlogError::Compilation(
                "GpuXgcf::from_device: circuit buffer length mismatch".to_string(),
            ));
        }
        if num_edges > builder.child_indices.len() {
            return Err(XlogError::Compilation(
                "GpuXgcf::from_device: num_edges out of bounds".to_string(),
            ));
        }

        let num_levels = layout.num_levels as usize;
        let level_offsets_len =
            checked_gpu_len_add_one("GpuXgcf::from_device level_offsets", num_levels)?;
        if layout.level_offsets.len() != level_offsets_len {
            return Err(XlogError::Compilation(format!(
                "GpuXgcf::from_device: level_offsets len {} != num_levels+1 ({})",
                layout.level_offsets.len(),
                level_offsets_len
            )));
        }
        if layout.level_nodes.len() < num_nodes {
            return Err(XlogError::Compilation(format!(
                "GpuXgcf::from_device: level_nodes len {} < num_nodes ({})",
                layout.level_nodes.len(),
                num_nodes
            )));
        }

        let memory = provider.memory();

        let weights_len = (layout.max_var as usize) + 1;
        let var_log_true = memory.alloc::<f64>(weights_len)?;
        let var_log_false = memory.alloc::<f64>(weights_len)?;
        let values = memory.alloc::<f64>(num_nodes)?;
        let adj = memory.alloc::<f64>(num_nodes)?;
        let grad_true = memory.alloc::<f64>(weights_len)?;
        let grad_false = memory.alloc::<f64>(weights_len)?;

        let meta_num_nodes = match layout.num_nodes_device {
            Some(meta) => meta,
            None => {
                let mut meta = memory.alloc::<u32>(1)?;
                provider
                    .htod_launch_metadata_sync_copy_into(&[layout.num_nodes], &mut meta)
                    .map_err(|e| {
                        XlogError::Kernel(format!("Failed to upload num_nodes meta: {}", e))
                    })?;
                meta
            }
        };
        let meta_num_edges = match layout.num_edges_device {
            Some(meta) => meta,
            None => {
                let mut meta = memory.alloc::<u32>(1)?;
                provider
                    .htod_launch_metadata_sync_copy_into(&[layout.num_edges], &mut meta)
                    .map_err(|e| {
                        XlogError::Kernel(format!("Failed to upload num_edges meta: {}", e))
                    })?;
                meta
            }
        };

        Ok(Self {
            node_type: builder.node_type,
            child_offsets: builder.child_offsets,
            child_indices: builder.child_indices,
            lit: builder.lit,
            decision_var: builder.decision_var,
            decision_child_false: builder.decision_child_false,
            decision_child_true: builder.decision_child_true,
            level_nodes: layout.level_nodes,
            level_offsets: layout.level_offsets,
            level_offsets_host: None,
            node_cap: layout.num_nodes,
            edge_cap: layout.num_edges,
            num_levels: layout.num_levels,
            root: layout.root,
            max_var: layout.max_var,
            meta_num_nodes,
            meta_num_edges,
            var_log_true,
            var_log_false,
            values,
            adj,
            grad_true,
            grad_false,
            free_var_mask: None,
        })
    }

    /// GPU-native smoothing pass for random variables.
    ///
    /// Returns a new device-resident circuit that is smooth w.r.t. `random_var_list`.
    /// This method performs no device->host data-plane transfers and traps on capacity overflow.
    pub fn smooth_random_vars_device(
        &self,
        provider: &CudaKernelProvider,
        random_var_list: &TrackedCudaSlice<u32>,
        random_var_count: u32,
        smooth_node_cap: u32,
        smooth_edge_cap: u32,
    ) -> Result<GpuXgcf> {
        if smooth_node_cap == 0 || smooth_edge_cap == 0 {
            return Err(XlogError::Compilation(
                "GPU smoothing requires non-zero node/edge caps".to_string(),
            ));
        }

        let num_nodes = self.node_cap;
        if num_nodes == 0 {
            return Err(XlogError::Compilation(
                "GPU smoothing: num_nodes must be > 0".to_string(),
            ));
        }
        if self.child_offsets.len() < (num_nodes as usize + 1) {
            return Err(XlogError::Compilation(
                "GPU smoothing: child_offsets len mismatch".to_string(),
            ));
        }
        let num_edges = self.edge_cap;
        if num_edges == 0 {
            return Err(XlogError::Compilation(
                "GPU smoothing: num_edges must be > 0".to_string(),
            ));
        }

        let list_len = u32::try_from(random_var_list.len()).map_err(|_| {
            XlogError::Compilation("GPU smoothing: random var list len exceeds u32".to_string())
        })?;
        let num_random_vars = random_var_count;
        if num_random_vars > list_len {
            return Err(XlogError::Compilation(format!(
                "GPU smoothing: random var count {} exceeds list len {}",
                num_random_vars, list_len
            )));
        }

        let base_node = 2u32.checked_add(num_random_vars).ok_or_else(|| {
            XlogError::Compilation("GPU smoothing: base node overflow".to_string())
        })?;
        let base_nodes = (base_node as u64)
            .checked_add(num_nodes as u64)
            .ok_or_else(|| {
                XlogError::Compilation("GPU smoothing: base node overflow".to_string())
            })?;
        if base_nodes > smooth_node_cap as u64 {
            return Err(XlogError::Compilation(format!(
                "GPU smoothing: base nodes {} exceed smooth_node_cap {}",
                base_nodes, smooth_node_cap
            )));
        }

        let words_per_support = num_random_vars.div_ceil(32).max(1);

        let support_len = (num_nodes as u64)
            .checked_mul(words_per_support as u64)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| {
                XlogError::Compilation("GPU smoothing: support size overflow".to_string())
            })?;

        let dec_entries = (num_nodes as u64)
            .checked_mul(2)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| {
                XlogError::Compilation("GPU smoothing: decision array overflow".to_string())
            })?;
        let dec_entries_u32 = u32::try_from(dec_entries).map_err(|_| {
            XlogError::Compilation("GPU smoothing: decision entries exceed u32".to_string())
        })?;

        let device = provider.device().inner();
        let memory = provider.memory();
        let block_size: u32 = 256;

        let map_len = (self.max_var as usize)
            .checked_add(1)
            .ok_or_else(|| XlogError::Compilation("GPU smoothing: max_var overflow".to_string()))?;
        let map_len_u32 = u32::try_from(map_len).map_err(|_| {
            XlogError::Compilation("GPU smoothing: random map len exceeds u32".to_string())
        })?;
        let mut d_random_map = memory.alloc::<u32>(map_len)?;
        if map_len > 0 {
            let fill_const = device
                .get_func(FILTER_MODULE, filter_kernels::FILL_U32_CONST)
                .ok_or_else(|| XlogError::Kernel("fill_u32_const kernel not found".to_string()))?;
            let grid = map_len_u32.div_ceil(block_size);
            // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
            unsafe {
                fill_const.clone().launch(
                    LaunchConfig {
                        grid_dim: (grid, 1, 1),
                        block_dim: (block_size, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (&mut d_random_map, map_len_u32, u32::MAX),
                )
            }
            .map_err(|e| XlogError::Kernel(format!("fill_u32_const failed: {}", e)))?;
        }
        if num_random_vars > 0 {
            let map_kernel = device
                .get_func(FILTER_MODULE, filter_kernels::RANDOM_VAR_TO_BIT_FROM_LIST)
                .ok_or_else(|| {
                    XlogError::Kernel("random_var_to_bit_from_list kernel not found".to_string())
                })?;
            let grid = num_random_vars.div_ceil(block_size);
            // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
            unsafe {
                map_kernel.clone().launch(
                    LaunchConfig {
                        grid_dim: (grid, 1, 1),
                        block_dim: (block_size, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (
                        random_var_list,
                        num_random_vars,
                        map_len_u32,
                        &mut d_random_map,
                    ),
                )
            }
            .map_err(|e| XlogError::Kernel(format!("random_var_to_bit_from_list failed: {}", e)))?;
        }

        let mut support = memory.alloc::<u32>(support_len)?;
        device
            .memset_zeros(&mut support)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero support: {}", e)))?;

        let support_kernel = device
            .get_func(D4_MODULE, d4_kernels::D4_SUPPORT_LEVEL)
            .ok_or_else(|| XlogError::Kernel("d4_support_level kernel not found".to_string()))?;

        let num_levels = self.num_levels as usize;
        let random_map_len = map_len_u32;
        for level in 0..num_levels {
            let num_level_nodes: usize = match self.level_offsets_host.as_ref() {
                Some(off) => checked_host_level_width(off, level)?,
                None => self.level_nodes.len(),
            };
            if num_level_nodes == 0 {
                continue;
            }
            let num_blocks =
                checked_gpu_launch_blocks("d4_support_level", num_level_nodes, block_size)?;
            let config = LaunchConfig {
                grid_dim: (num_blocks, 1, 1),
                block_dim: (block_size, 1, 1),
                shared_mem_bytes: 0,
            };
            let level_u32 = level as u32;
            let mut params: Vec<*mut c_void> = vec![
                (&self.node_type).as_kernel_param(),
                (&self.child_offsets).as_kernel_param(),
                (&self.child_indices).as_kernel_param(),
                (&self.lit).as_kernel_param(),
                (&self.decision_var).as_kernel_param(),
                (&self.decision_child_false).as_kernel_param(),
                (&self.decision_child_true).as_kernel_param(),
                (&self.level_nodes).as_kernel_param(),
                (&self.level_offsets).as_kernel_param(),
                level_u32.as_kernel_param(),
                (&d_random_map).as_kernel_param(),
                random_map_len.as_kernel_param(),
                words_per_support.as_kernel_param(),
                (&support).as_kernel_param(),
            ];
            // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
            unsafe { support_kernel.clone().launch(config, &mut params) }
                .map_err(|e| XlogError::Kernel(format!("d4_support_level failed: {}", e)))?;
        }

        if num_random_vars > 0 {
            let root_kernel = device
                .get_func(D4_MODULE, d4_kernels::D4_SUPPORT_SET_ROOT_BITS)
                .ok_or_else(|| {
                    XlogError::Kernel("d4_support_set_root_bits kernel not found".to_string())
                })?;
            let num_words = num_random_vars.div_ceil(32);
            let grid = num_words.div_ceil(block_size);
            // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
            unsafe {
                root_kernel.clone().launch(
                    LaunchConfig {
                        grid_dim: (grid, 1, 1),
                        block_dim: (block_size, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (self.root, num_random_vars, words_per_support, &mut support),
                )
            }
            .map_err(|e| XlogError::Kernel(format!("d4_support_set_root_bits failed: {}", e)))?;
        }

        let mut wrap_prefix_or = memory.alloc::<u32>(num_edges as usize)?;
        let mut wrap_missing_or = memory.alloc::<u32>(num_edges as usize)?;
        let mut wrap_prefix_dec = memory.alloc::<u32>(dec_entries)?;
        let mut wrap_missing_dec = memory.alloc::<u32>(dec_entries)?;

        device
            .memset_zeros(&mut wrap_prefix_or)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero wrap_prefix_or: {}", e)))?;
        device
            .memset_zeros(&mut wrap_missing_or)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero wrap_missing_or: {}", e)))?;
        device
            .memset_zeros(&mut wrap_prefix_dec)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero wrap_prefix_dec: {}", e)))?;
        device
            .memset_zeros(&mut wrap_missing_dec)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero wrap_missing_dec: {}", e)))?;

        let mut out_edge_counts = memory.alloc::<u32>(smooth_node_cap as usize)?;
        device
            .memset_zeros(&mut out_edge_counts)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero edge_counts: {}", e)))?;

        let count_kernel = device
            .get_func(D4_MODULE, d4_kernels::D4_SMOOTH_COUNT)
            .ok_or_else(|| XlogError::Kernel("d4_smooth_count kernel not found".to_string()))?;
        let num_blocks = num_nodes.div_ceil(block_size);
        let mut params: Vec<*mut c_void> = vec![
            (&self.node_type).as_kernel_param(),
            (&self.child_offsets).as_kernel_param(),
            (&self.child_indices).as_kernel_param(),
            (&self.decision_var).as_kernel_param(),
            (&self.decision_child_false).as_kernel_param(),
            (&self.decision_child_true).as_kernel_param(),
            (&self.meta_num_nodes).as_kernel_param(),
            (&support).as_kernel_param(),
            words_per_support.as_kernel_param(),
            (&d_random_map).as_kernel_param(),
            random_map_len.as_kernel_param(),
            (&wrap_prefix_or).as_kernel_param(),
            (&wrap_missing_or).as_kernel_param(),
            (&wrap_prefix_dec).as_kernel_param(),
            (&wrap_missing_dec).as_kernel_param(),
            (&out_edge_counts).as_kernel_param(),
            base_node.as_kernel_param(),
            smooth_node_cap.as_kernel_param(),
        ];
        // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
        unsafe {
            count_kernel.clone().launch(
                LaunchConfig {
                    grid_dim: (num_blocks, 1, 1),
                    block_dim: (block_size, 1, 1),
                    shared_mem_bytes: 0,
                },
                &mut params,
            )
        }
        .map_err(|e| XlogError::Kernel(format!("d4_smooth_count failed: {}", e)))?;

        exclusive_scan_u32_inplace(provider, &mut wrap_prefix_or, num_edges)?;
        exclusive_scan_u32_inplace(provider, &mut wrap_prefix_dec, dec_entries_u32)?;

        let mut wrap_counts = memory.alloc::<u32>(3)?;
        device
            .memset_zeros(&mut wrap_counts)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero wrap_counts: {}", e)))?;

        let counts_kernel = device
            .get_func(D4_MODULE, d4_kernels::D4_SMOOTH_WRAPPER_COUNTS)
            .ok_or_else(|| {
                XlogError::Kernel("d4_smooth_wrapper_counts kernel not found".to_string())
            })?;
        // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
        unsafe {
            counts_kernel.clone().launch(
                LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                },
                (
                    &wrap_prefix_or,
                    &wrap_missing_or,
                    num_edges,
                    &wrap_prefix_dec,
                    &wrap_missing_dec,
                    dec_entries_u32,
                    base_node,
                    &self.meta_num_nodes,
                    u32::MAX,
                    &mut wrap_counts,
                ),
            )
        }
        .map_err(|e| XlogError::Kernel(format!("d4_smooth_wrapper_counts failed: {}", e)))?;

        let wrap_or_kernel = device
            .get_func(D4_MODULE, d4_kernels::D4_SMOOTH_WRAPPER_EDGE_COUNTS_OR)
            .ok_or_else(|| {
                XlogError::Kernel("d4_smooth_wrapper_edge_counts_or kernel not found".to_string())
            })?;
        if num_edges > 0 {
            let num_blocks = num_edges.div_ceil(block_size);
            // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
            unsafe {
                wrap_or_kernel.clone().launch(
                    LaunchConfig {
                        grid_dim: (num_blocks, 1, 1),
                        block_dim: (block_size, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (
                        &wrap_prefix_or,
                        &wrap_missing_or,
                        num_edges,
                        base_node,
                        &self.meta_num_nodes,
                        smooth_node_cap,
                        &mut out_edge_counts,
                    ),
                )
            }
            .map_err(|e| {
                XlogError::Kernel(format!("d4_smooth_wrapper_edge_counts_or failed: {}", e))
            })?;
        }

        let wrap_dec_kernel = device
            .get_func(D4_MODULE, d4_kernels::D4_SMOOTH_WRAPPER_EDGE_COUNTS_DEC)
            .ok_or_else(|| {
                XlogError::Kernel("d4_smooth_wrapper_edge_counts_dec kernel not found".to_string())
            })?;
        if dec_entries > 0 {
            let num_blocks = dec_entries_u32.div_ceil(block_size);
            // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
            unsafe {
                wrap_dec_kernel.clone().launch(
                    LaunchConfig {
                        grid_dim: (num_blocks, 1, 1),
                        block_dim: (block_size, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (
                        &wrap_prefix_dec,
                        &wrap_missing_dec,
                        dec_entries_u32,
                        base_node,
                        &self.meta_num_nodes,
                        &wrap_counts,
                        smooth_node_cap,
                        &mut out_edge_counts,
                    ),
                )
            }
            .map_err(|e| {
                XlogError::Kernel(format!("d4_smooth_wrapper_edge_counts_dec failed: {}", e))
            })?;
        }

        let mut out_child_offsets = memory.alloc::<u32>((smooth_node_cap as usize) + 1)?;
        device
            .memset_zeros(&mut out_child_offsets)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero child_offsets: {}", e)))?;
        if smooth_node_cap > 0 {
            device
                .dtod_copy(
                    &out_edge_counts,
                    &mut out_child_offsets.slice_mut(0..smooth_node_cap as usize),
                )
                .map_err(|e| XlogError::Kernel(format!("Failed to copy edge_counts: {}", e)))?;
        }
        let child_scan_len = smooth_node_cap.checked_add(1).ok_or_else(|| {
            XlogError::Compilation("GPU smoothing: child offset scan overflow".to_string())
        })?;
        exclusive_scan_u32_inplace(provider, &mut out_child_offsets, child_scan_len)?;

        let edge_cap_check = device
            .get_func(D4_MODULE, d4_kernels::D4_SMOOTH_CHECK_EDGE_CAP)
            .ok_or_else(|| {
                XlogError::Kernel("d4_smooth_check_edge_cap kernel not found".to_string())
            })?;
        let mut meta_num_nodes = memory.alloc::<u32>(1)?;
        let mut meta_num_edges = memory.alloc::<u32>(1)?;
        device
            .memset_zeros(&mut meta_num_nodes)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero smooth num_nodes: {}", e)))?;
        device
            .memset_zeros(&mut meta_num_edges)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero smooth num_edges: {}", e)))?;
        // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
        unsafe {
            edge_cap_check.clone().launch(
                LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                },
                (
                    &out_child_offsets,
                    smooth_node_cap,
                    smooth_edge_cap,
                    &wrap_counts,
                    &mut meta_num_nodes,
                    &mut meta_num_edges,
                ),
            )
        }
        .map_err(|e| XlogError::Kernel(format!("d4_smooth_check_edge_cap failed: {}", e)))?;

        let mut out_node_type = memory.alloc::<u8>(smooth_node_cap as usize)?;
        let mut out_child_indices = memory.alloc::<u32>(smooth_edge_cap as usize)?;
        let mut out_lit = memory.alloc::<i32>(smooth_node_cap as usize)?;
        let mut out_decision_var = memory.alloc::<u32>(smooth_node_cap as usize)?;
        let mut out_decision_child_false = memory.alloc::<u32>(smooth_node_cap as usize)?;
        let mut out_decision_child_true = memory.alloc::<u32>(smooth_node_cap as usize)?;
        let mut out_node_level = memory.alloc::<u32>(smooth_node_cap as usize)?;

        device
            .memset_zeros(&mut out_node_type)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero node_type: {}", e)))?;
        device
            .memset_zeros(&mut out_child_indices)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero child_indices: {}", e)))?;
        device
            .memset_zeros(&mut out_lit)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero lit: {}", e)))?;
        device
            .memset_zeros(&mut out_decision_var)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero decision_var: {}", e)))?;
        device
            .memset_zeros(&mut out_decision_child_false)
            .map_err(|e| {
                XlogError::Kernel(format!("Failed to zero decision_child_false: {}", e))
            })?;
        device
            .memset_zeros(&mut out_decision_child_true)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero decision_child_true: {}", e)))?;
        device
            .memset_zeros(&mut out_node_level)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero node_level: {}", e)))?;

        let init_kernel = device
            .get_func(D4_MODULE, d4_kernels::D4_SMOOTH_INIT_NODES)
            .ok_or_else(|| {
                XlogError::Kernel("d4_smooth_init_nodes kernel not found".to_string())
            })?;
        let init_blocks = checked_gpu_launch_blocks(
            "d4_smooth_init_nodes",
            num_random_vars.max(1) as usize,
            block_size,
        )?;
        // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
        unsafe {
            init_kernel.clone().launch(
                LaunchConfig {
                    grid_dim: (init_blocks, 1, 1),
                    block_dim: (block_size, 1, 1),
                    shared_mem_bytes: 0,
                },
                (
                    random_var_list,
                    num_random_vars,
                    smooth_node_cap,
                    &mut out_node_type,
                    &mut out_lit,
                    &mut out_decision_var,
                    &mut out_decision_child_false,
                    &mut out_decision_child_true,
                    &mut out_node_level,
                ),
            )
        }
        .map_err(|e| XlogError::Kernel(format!("d4_smooth_init_nodes failed: {}", e)))?;

        let num_levels_out = self
            .num_levels
            .checked_mul(2)
            .and_then(|levels| levels.checked_add(4))
            .ok_or_else(|| {
                XlogError::Compilation("GPU smoothing output level count overflow".to_string())
            })?;
        let num_levels_out_usize = num_levels_out as usize;
        let level_offsets_len =
            checked_gpu_len_add_one("GPU smoothing level offsets", num_levels_out_usize)?;

        let emit_kernel = device
            .get_func(D4_MODULE, d4_kernels::D4_SMOOTH_EMIT_LEVEL)
            .ok_or_else(|| {
                XlogError::Kernel("d4_smooth_emit_level kernel not found".to_string())
            })?;
        for level in 0..num_levels {
            let num_level_nodes: usize = match self.level_offsets_host.as_ref() {
                Some(off) => checked_host_level_width(off, level)?,
                None => self.level_nodes.len(),
            };
            if num_level_nodes == 0 {
                continue;
            }
            let num_blocks =
                checked_gpu_launch_blocks("xgcf_smooth_forward", num_level_nodes, block_size)?;
            let level_u32 = level as u32;
            let mut params: Vec<*mut c_void> = vec![
                (&self.node_type).as_kernel_param(),
                (&self.child_offsets).as_kernel_param(),
                (&self.child_indices).as_kernel_param(),
                (&self.lit).as_kernel_param(),
                (&self.decision_var).as_kernel_param(),
                (&self.decision_child_false).as_kernel_param(),
                (&self.decision_child_true).as_kernel_param(),
                (&self.level_nodes).as_kernel_param(),
                (&self.level_offsets).as_kernel_param(),
                level_u32.as_kernel_param(),
                (&support).as_kernel_param(),
                words_per_support.as_kernel_param(),
                (&wrap_prefix_or).as_kernel_param(),
                (&wrap_missing_or).as_kernel_param(),
                (&wrap_prefix_dec).as_kernel_param(),
                (&wrap_missing_dec).as_kernel_param(),
                base_node.as_kernel_param(),
                (&self.meta_num_nodes).as_kernel_param(),
                (&wrap_counts).as_kernel_param(),
                num_random_vars.as_kernel_param(),
                num_levels_out.as_kernel_param(),
                (&out_node_type).as_kernel_param(),
                (&out_child_offsets).as_kernel_param(),
                (&out_child_indices).as_kernel_param(),
                (&out_lit).as_kernel_param(),
                (&out_decision_var).as_kernel_param(),
                (&out_decision_child_false).as_kernel_param(),
                (&out_decision_child_true).as_kernel_param(),
                (&out_node_level).as_kernel_param(),
            ];
            // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
            unsafe {
                emit_kernel.clone().launch(
                    LaunchConfig {
                        grid_dim: (num_blocks, 1, 1),
                        block_dim: (block_size, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    &mut params,
                )
            }
            .map_err(|e| XlogError::Kernel(format!("d4_smooth_emit_level failed: {}", e)))?;
        }

        let mut level_counts = memory.alloc::<u32>(num_levels_out_usize)?;
        let mut level_offsets = memory.alloc::<u32>(level_offsets_len)?;
        let mut level_cursors = memory.alloc::<u32>(num_levels_out_usize)?;
        let mut level_nodes = memory.alloc::<u32>(smooth_node_cap as usize)?;

        device
            .memset_zeros(&mut level_counts)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero level_counts: {}", e)))?;
        device
            .memset_zeros(&mut level_offsets)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero level_offsets: {}", e)))?;
        device
            .memset_zeros(&mut level_cursors)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero level_cursors: {}", e)))?;
        device
            .memset_zeros(&mut level_nodes)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero level_nodes: {}", e)))?;

        let mut compile_needed = memory.alloc::<u32>(1)?;
        provider
            .htod_launch_metadata_sync_copy_into(&[1u32], &mut compile_needed)
            .map_err(|e| XlogError::Kernel(format!("Failed to upload compile_needed: {}", e)))?;

        let levelize_counts = device
            .get_func(D4_MODULE, d4_kernels::D4_LEVELIZE_COUNTS)
            .ok_or_else(|| XlogError::Kernel("d4_levelize_counts kernel not found".to_string()))?;
        let num_blocks =
            checked_gpu_launch_blocks("d4_smooth_levelize", smooth_node_cap as usize, block_size)?;
        // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
        unsafe {
            levelize_counts.clone().launch(
                LaunchConfig {
                    grid_dim: (num_blocks, 1, 1),
                    block_dim: (block_size, 1, 1),
                    shared_mem_bytes: 0,
                },
                (
                    &compile_needed,
                    &out_node_level,
                    &meta_num_nodes,
                    num_levels_out,
                    &mut level_counts,
                ),
            )
        }
        .map_err(|e| XlogError::Kernel(format!("d4_levelize_counts failed: {}", e)))?;

        device
            .dtod_copy(
                &level_counts,
                &mut level_offsets.slice_mut(0..num_levels_out_usize),
            )
            .map_err(|e| XlogError::Kernel(format!("Failed to copy level_counts: {}", e)))?;
        let level_scan_len = num_levels_out.checked_add(1).ok_or_else(|| {
            XlogError::Compilation("GPU smoothing: level offset scan overflow".to_string())
        })?;
        exclusive_scan_u32_inplace(provider, &mut level_offsets, level_scan_len)?;

        let levelize_emit = device
            .get_func(D4_MODULE, d4_kernels::D4_LEVELIZE_EMIT)
            .ok_or_else(|| XlogError::Kernel("d4_levelize_emit kernel not found".to_string()))?;
        // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
        unsafe {
            levelize_emit.clone().launch(
                LaunchConfig {
                    grid_dim: (num_blocks, 1, 1),
                    block_dim: (block_size, 1, 1),
                    shared_mem_bytes: 0,
                },
                (
                    &compile_needed,
                    &out_node_level,
                    &meta_num_nodes,
                    num_levels_out,
                    &level_offsets,
                    &mut level_cursors,
                    &mut level_nodes,
                ),
            )
        }
        .map_err(|e| XlogError::Kernel(format!("d4_levelize_emit failed: {}", e)))?;

        // No device synchronize: result is device buffers used by subsequent GPU ops.
        let builder = GpuCircuitBuilder {
            node_type: out_node_type,
            child_offsets: out_child_offsets,
            child_indices: out_child_indices,
            lit: out_lit,
            decision_var: out_decision_var,
            decision_child_false: out_decision_child_false,
            decision_child_true: out_decision_child_true,
        };
        let layout = GpuCircuitLayout {
            num_nodes: smooth_node_cap,
            num_edges: smooth_edge_cap,
            num_levels: num_levels_out,
            level_offsets,
            level_nodes,
            root: base_node + self.root,
            max_var: self.max_var,
            num_nodes_device: Some(meta_num_nodes),
            num_edges_device: Some(meta_num_edges),
        };

        let circuit = GpuXgcf::from_device(builder, layout, provider)?;
        // The smoothing kernels use scratch allocations that are intentionally
        // absent from the returned circuit. Release builds must complete the
        // final levelization launch before those owners enter physical
        // retirement. This is a cold topology pass and performs no D2H copy.
        provider.device().synchronize().map_err(|error| {
            XlogError::Kernel(format!("GPU circuit smoothing completion failed: {error}"))
        })?;
        Ok(circuit)
    }

    /// Validates and uploads a host XGCF circuit.
    pub fn upload(provider: &CudaKernelProvider, circuit: &Xgcf) -> Result<Self> {
        let (node_cap, edge_cap, num_levels) = validate_xgcf_for_gpu_upload(circuit)?;

        let memory = provider.memory().clone();

        let n = circuit.node_type.len();
        let mut host_node_type: Vec<u8> = Vec::with_capacity(n);
        for &ty in &circuit.node_type {
            host_node_type.push(ty as u8);
        }

        let mut max_var: u32 = 0;
        for (&ty, &lit) in circuit.node_type.iter().zip(circuit.lit.iter()) {
            if ty == XgcfNodeType::Lit && lit != 0 {
                max_var = max_var.max(lit.unsigned_abs());
            }
        }
        for &var in &circuit.decision_var {
            max_var = max_var.max(var);
        }

        let mut d_node_type = memory.alloc::<u8>(n)?;
        provider
            .htod_sync_copy_into_tracked(&host_node_type, &mut d_node_type)
            .map_err(|e| XlogError::Kernel(format!("Failed to upload circuit node_type: {}", e)))?;

        let mut d_child_offsets = memory.alloc::<u32>(circuit.child_offsets.len())?;
        provider
            .htod_sync_copy_into_tracked(&circuit.child_offsets, &mut d_child_offsets)
            .map_err(|e| {
                XlogError::Kernel(format!("Failed to upload circuit child_offsets: {}", e))
            })?;

        let mut d_child_indices = memory.alloc::<u32>(circuit.child_indices.len())?;
        provider
            .htod_sync_copy_into_tracked(&circuit.child_indices, &mut d_child_indices)
            .map_err(|e| {
                XlogError::Kernel(format!("Failed to upload circuit child_indices: {}", e))
            })?;

        let mut d_lit = memory.alloc::<i32>(circuit.lit.len())?;
        provider
            .htod_sync_copy_into_tracked(&circuit.lit, &mut d_lit)
            .map_err(|e| XlogError::Kernel(format!("Failed to upload circuit lit: {}", e)))?;

        let mut d_decision_var = memory.alloc::<u32>(circuit.decision_var.len())?;
        provider
            .htod_sync_copy_into_tracked(&circuit.decision_var, &mut d_decision_var)
            .map_err(|e| {
                XlogError::Kernel(format!("Failed to upload circuit decision_var: {}", e))
            })?;

        let mut d_decision_child_false = memory.alloc::<u32>(circuit.decision_child_false.len())?;
        provider
            .htod_sync_copy_into_tracked(&circuit.decision_child_false, &mut d_decision_child_false)
            .map_err(|e| {
                XlogError::Kernel(format!(
                    "Failed to upload circuit decision_child_false: {}",
                    e
                ))
            })?;

        let mut d_decision_child_true = memory.alloc::<u32>(circuit.decision_child_true.len())?;
        provider
            .htod_sync_copy_into_tracked(&circuit.decision_child_true, &mut d_decision_child_true)
            .map_err(|e| {
                XlogError::Kernel(format!(
                    "Failed to upload circuit decision_child_true: {}",
                    e
                ))
            })?;

        let mut d_level_nodes = memory.alloc::<u32>(circuit.level_nodes.len())?;
        provider
            .htod_sync_copy_into_tracked(&circuit.level_nodes, &mut d_level_nodes)
            .map_err(|e| {
                XlogError::Kernel(format!("Failed to upload circuit level_nodes: {}", e))
            })?;

        let mut d_level_offsets = memory.alloc::<u32>(circuit.level_offsets.len())?;
        provider
            .htod_sync_copy_into_tracked(&circuit.level_offsets, &mut d_level_offsets)
            .map_err(|e| {
                XlogError::Kernel(format!("Failed to upload circuit level_offsets: {}", e))
            })?;

        let weights_len = (max_var as usize) + 1;
        let var_log_true = memory.alloc::<f64>(weights_len)?;
        let var_log_false = memory.alloc::<f64>(weights_len)?;
        let values = memory.alloc::<f64>(n)?;
        let adj = memory.alloc::<f64>(n)?;
        let grad_true = memory.alloc::<f64>(weights_len)?;
        let grad_false = memory.alloc::<f64>(weights_len)?;
        let mut meta_num_nodes = memory.alloc::<u32>(1)?;
        provider
            .htod_launch_metadata_sync_copy_into(&[node_cap], &mut meta_num_nodes)
            .map_err(|e| XlogError::Kernel(format!("Failed to upload num_nodes meta: {}", e)))?;
        let mut meta_num_edges = memory.alloc::<u32>(1)?;
        provider
            .htod_launch_metadata_sync_copy_into(&[edge_cap], &mut meta_num_edges)
            .map_err(|e| XlogError::Kernel(format!("Failed to upload num_edges meta: {}", e)))?;

        Ok(Self {
            node_type: d_node_type,
            child_offsets: d_child_offsets,
            child_indices: d_child_indices,
            lit: d_lit,
            decision_var: d_decision_var,
            decision_child_false: d_decision_child_false,
            decision_child_true: d_decision_child_true,
            level_nodes: d_level_nodes,
            level_offsets: d_level_offsets,
            level_offsets_host: Some(circuit.level_offsets.clone()),
            node_cap,
            edge_cap,
            num_levels,
            root: circuit.roots[0],
            max_var,
            meta_num_nodes,
            meta_num_edges,
            var_log_true,
            var_log_false,
            values,
            adj,
            grad_true,
            grad_false,
            free_var_mask: None,
        })
    }

    /// Returns the largest DIMACS variable represented by the circuit.
    pub fn max_var(&self) -> u32 {
        self.max_var
    }

    /// Root node id of the circuit (XGCF requires exactly one root for evaluation/verification).
    pub fn root(&self) -> u32 {
        self.root
    }

    /// Capacity (upper bound) for XGCF nodes in the circuit buffers.
    pub fn num_nodes(&self) -> usize {
        self.node_cap as usize
    }

    /// Capacity (upper bound) for XGCF edges in the circuit buffers.
    pub fn num_edges(&self) -> usize {
        self.edge_cap as usize
    }

    /// Number of topological levels in the circuit.
    pub fn num_levels(&self) -> u32 {
        self.num_levels
    }

    /// Device-resident actual node count (len = 1).
    pub fn num_nodes_device(&self) -> &TrackedCudaSlice<u32> {
        &self.meta_num_nodes
    }

    /// Device-resident actual edge count (len = 1).
    pub fn num_edges_device(&self) -> &TrackedCudaSlice<u32> {
        &self.meta_num_edges
    }

    /// Device-resident level -> node index mapping (len = num_nodes).
    pub fn level_nodes(&self) -> &TrackedCudaSlice<u32> {
        &self.level_nodes
    }

    /// Device-resident offsets for each level (len = num_levels + 1).
    pub fn level_offsets(&self) -> &TrackedCudaSlice<u32> {
        &self.level_offsets
    }

    /// Device-resident node type tags (see `XgcfNodeType`).
    pub fn node_type(&self) -> &TrackedCudaSlice<u8> {
        &self.node_type
    }

    /// Device-resident CSR child offsets for AND/OR nodes (len = num_nodes + 1).
    pub fn child_offsets(&self) -> &TrackedCudaSlice<u32> {
        &self.child_offsets
    }

    /// Device-resident CSR child indices for AND/OR nodes.
    pub fn child_indices(&self) -> &TrackedCudaSlice<u32> {
        &self.child_indices
    }

    /// Device-resident literals for LIT nodes (signed DIMACS, 1-based var ids).
    pub fn lit(&self) -> &TrackedCudaSlice<i32> {
        &self.lit
    }

    /// Device-resident decision var ids for DECISION nodes (0 for non-decision).
    pub fn decision_var(&self) -> &TrackedCudaSlice<u32> {
        &self.decision_var
    }

    /// Returns the device false-branch child for every decision node.
    pub fn decision_child_false(&self) -> &TrackedCudaSlice<u32> {
        &self.decision_child_false
    }

    /// Returns the device true-branch child for every decision node.
    pub fn decision_child_true(&self) -> &TrackedCudaSlice<u32> {
        &self.decision_child_true
    }

    /// Device-resident per-node values buffer (log-space). Written by forward pass.
    pub fn values(&self) -> &TrackedCudaSlice<f64> {
        &self.values
    }

    /// Device-resident gradient buffer for ln(true-weight) per CNF variable.
    pub fn grad_true(&self) -> &TrackedCudaSlice<f64> {
        &self.grad_true
    }

    /// Device-resident gradient buffer for ln(false-weight) per CNF variable.
    pub fn grad_false(&self) -> &TrackedCudaSlice<f64> {
        &self.grad_false
    }

    /// Device-resident log(true-weight) table.
    pub fn var_log_true(&self) -> &TrackedCudaSlice<f64> {
        &self.var_log_true
    }

    /// Device-resident log(false-weight) table.
    pub fn var_log_false(&self) -> &TrackedCudaSlice<f64> {
        &self.var_log_false
    }

    /// Mutable access to both log-weight tables (true/false) at once.
    ///
    /// This is useful when passing both slices to a single CUDA kernel launch, avoiding
    /// overlapping mutable borrows of `self`.
    pub fn var_log_weights_mut(
        &mut self,
    ) -> (&mut TrackedCudaSlice<f64>, &mut TrackedCudaSlice<f64>) {
        (&mut self.var_log_true, &mut self.var_log_false)
    }

    /// Attach a device-resident free-variable mask (length = max_var + 1).
    pub fn set_free_var_mask_device(&mut self, mask: TrackedCudaSlice<u8>) -> Result<()> {
        if mask.len() != self.var_log_true.len() {
            return Err(XlogError::Compilation(format!(
                "GPU free-var mask len {} != weights len {}",
                mask.len(),
                self.var_log_true.len()
            )));
        }
        self.free_var_mask = Some(mask);
        Ok(())
    }

    /// Upload a host weight table into the device-resident `var_log_true/var_log_false` buffers.
    ///
    /// This is intended for one-time initialization of static weights (evidence + non-neural facts).
    /// Neural fast-path updates should overwrite only the relevant subset on GPU.
    /// The 1-based table prefix (1 through `max_var`) is validated before either upload: NaN is
    /// rejected with a typed compilation error, while positive and negative infinity remain valid
    /// for value evaluation. Reserved slot 0 is uploaded unchanged but is never consumed.
    pub fn set_base_weights(
        &mut self,
        provider: &CudaKernelProvider,
        var_log_weights: &[(f64, f64)],
    ) -> Result<()> {
        let weights_len = (self.max_var as usize) + 1;
        if var_log_weights.len() < weights_len {
            return Err(XlogError::Compilation(format!(
                "GPU XGCF weights init expects weight table len >= {}, got {}",
                weights_len,
                var_log_weights.len()
            )));
        }
        for &weights in &var_log_weights[1..weights_len] {
            validate_circuit_log_weight_pair(weights)?;
        }

        let mut host_true: Vec<f64> = Vec::with_capacity(weights_len);
        let mut host_false: Vec<f64> = Vec::with_capacity(weights_len);
        for &(t, f) in &var_log_weights[..weights_len] {
            host_true.push(t);
            host_false.push(f);
        }

        provider
            .htod_sync_copy_into_tracked(&host_true, &mut self.var_log_true)
            .map_err(|e| XlogError::Kernel(format!("Failed to upload log_true weights: {}", e)))?;
        provider
            .htod_sync_copy_into_tracked(&host_false, &mut self.var_log_false)
            .map_err(|e| XlogError::Kernel(format!("Failed to upload log_false weights: {}", e)))?;

        Ok(())
    }

    /// Evaluate logZ on the device using the currently loaded weights and write it into `out_log_z`.
    ///
    /// This method performs no device->host transfers. Callers that mutate the device weight
    /// buffers directly are responsible for numeric validity. NaN or undefined arithmetic that
    /// reaches circuit evaluation emits a NaN sentinel in `out_log_z`; a host boundary must
    /// validate that scalar after readback. Positive infinity is supported for value-only
    /// log-sum-exp evaluation.
    pub fn eval_log_wmc_device_inplace(
        &mut self,
        provider: &CudaKernelProvider,
        out_log_z: &mut TrackedCudaSlice<f64>,
    ) -> Result<()> {
        if out_log_z.len() != 1 {
            return Err(XlogError::Compilation(format!(
                "GPU device logZ output len {} != 1",
                out_log_z.len()
            )));
        }

        let device = provider.device().inner();
        let func = device
            .get_func(CIRCUIT_MODULE, circuit_kernels::XGCF_FORWARD_LEVEL)
            .ok_or_else(|| XlogError::Kernel("xgcf_forward_level kernel not found".to_string()))?;

        let block_size: u32 = 256;
        let num_levels: usize = self.num_levels as usize;
        for level in 0..num_levels {
            let num_level_nodes: usize = match self.level_offsets_host.as_ref() {
                Some(off) => checked_host_level_width(off, level)?,
                None => self.level_nodes.len(),
            };
            if num_level_nodes == 0 {
                continue;
            }

            let num_blocks =
                checked_gpu_launch_blocks("xgcf_forward_level", num_level_nodes, block_size)?;
            let config = LaunchConfig {
                grid_dim: (num_blocks, 1, 1),
                block_dim: (block_size, 1, 1),
                shared_mem_bytes: 0,
            };
            let level_u32: u32 = level as u32;

            let mut params: Vec<*mut c_void> = vec![
                (&self.node_type).as_kernel_param(),
                (&self.child_offsets).as_kernel_param(),
                (&self.child_indices).as_kernel_param(),
                (&self.lit).as_kernel_param(),
                (&self.decision_var).as_kernel_param(),
                (&self.decision_child_false).as_kernel_param(),
                (&self.decision_child_true).as_kernel_param(),
                (&self.level_nodes).as_kernel_param(),
                (&self.level_offsets).as_kernel_param(),
                level_u32.as_kernel_param(),
                (&self.var_log_true).as_kernel_param(),
                (&self.var_log_false).as_kernel_param(),
                (&self.values).as_kernel_param(),
            ];

            // SAFETY: xgcf_forward_level(...) writes values for the provided level nodes.
            unsafe { func.clone().launch(config, &mut params) }
                .map_err(|e| XlogError::Kernel(format!("xgcf_forward_level failed: {}", e)))?;
        }

        self.apply_free_var_correction(provider, true, false)?;

        let root_idx = self.root as usize;
        let root_view = self.values.slice(root_idx..(root_idx + 1));
        device
            .dtod_copy(&root_view, out_log_z)
            .map_err(|e| XlogError::Kernel(format!("Failed to copy device logZ: {}", e)))?;

        // No device synchronize: callers read back with a synchronous host copy
        // or pass the result to subsequent GPU operations (same-stream ordering).
        Ok(())
    }

    /// Evaluate logZ on the device and write it into `out_log_z` (uploads weights from host).
    ///
    /// Host weights are validated before launch. Undefined arithmetic can still produce a NaN
    /// sentinel in `out_log_z`, which the eventual host readback boundary must reject.
    pub fn eval_log_wmc_device_into(
        &mut self,
        provider: &CudaKernelProvider,
        var_log_weights: &[(f64, f64)],
        out_log_z: &mut TrackedCudaSlice<f64>,
    ) -> Result<()> {
        self.set_base_weights(provider, var_log_weights)?;
        self.eval_log_wmc_device_inplace(provider, out_log_z)
    }

    /// Evaluate logZ on the device and return a device-resident scalar (uploads weights from host).
    ///
    /// The returned scalar uses NaN as the device-only sentinel for undefined circuit arithmetic;
    /// callers that read it back must convert that sentinel to a typed error.
    pub fn eval_log_wmc_device(
        &mut self,
        provider: &CudaKernelProvider,
        var_log_weights: &[(f64, f64)],
    ) -> Result<TrackedCudaSlice<f64>> {
        let memory = provider.memory();
        let mut out_log_z = memory.alloc::<f64>(1)?;
        self.eval_log_wmc_device_into(provider, var_log_weights, &mut out_log_z)?;
        Ok(out_log_z)
    }

    fn apply_free_var_correction(
        &mut self,
        provider: &CudaKernelProvider,
        apply_log_z: bool,
        apply_grads: bool,
    ) -> Result<()> {
        let Some(mask) = self.free_var_mask.as_ref() else {
            return Ok(());
        };

        if mask.len() != self.var_log_true.len() {
            return Err(XlogError::Compilation(format!(
                "GPU free-var mask len {} != weights len {}",
                mask.len(),
                self.var_log_true.len()
            )));
        }

        let n = u32::try_from(mask.len())
            .map_err(|_| XlogError::Compilation("GPU free-var mask length overflow".to_string()))?;
        if n == 0 {
            return Ok(());
        }

        let device = provider.device().inner();
        let block_dim = 256u32;
        let grid_dim = n.div_ceil(block_dim);

        if apply_grads {
            let apply_grad = device
                .get_func(CIRCUIT_MODULE, circuit_kernels::XGCF_FREE_VAR_APPLY_GRAD)
                .ok_or_else(|| {
                    XlogError::Kernel("xgcf_free_var_apply_grad kernel not found".to_string())
                })?;
            // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
            unsafe {
                apply_grad.clone().launch(
                    LaunchConfig {
                        grid_dim: (grid_dim, 1, 1),
                        block_dim: (block_dim, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (
                        mask,
                        &self.var_log_true,
                        &self.var_log_false,
                        n,
                        &mut self.grad_true,
                        &mut self.grad_false,
                    ),
                )
            }
            .map_err(|e| XlogError::Kernel(format!("xgcf_free_var_apply_grad failed: {}", e)))?;
        }

        if apply_log_z {
            let reduce_stage = device
                .get_func(CIRCUIT_MODULE, circuit_kernels::XGCF_FREE_VAR_REDUCE_STAGE)
                .ok_or_else(|| {
                    XlogError::Kernel("xgcf_free_var_reduce_stage kernel not found".to_string())
                })?;
            let add_scalar = device
                .get_func(CIRCUIT_MODULE, circuit_kernels::XGCF_ADD_SCALAR)
                .ok_or_else(|| XlogError::Kernel("xgcf_add_scalar kernel not found".to_string()))?;

            let memory = provider.memory();
            let mut buf_a = memory.alloc::<f64>(mask.len())?;
            let mut buf_b = memory.alloc::<f64>(mask.len())?;

            let mut stage_n = n;
            let mut stage0 = true;
            let mut output_is_a = true;
            loop {
                let out_len = stage_n.div_ceil(2);
                let stage_grid = out_len.div_ceil(block_dim);

                let (in_buf, out_buf): (&TrackedCudaSlice<f64>, &mut TrackedCudaSlice<f64>) =
                    if output_is_a {
                        (&buf_b, &mut buf_a)
                    } else {
                        (&buf_a, &mut buf_b)
                    };
                let mode = if stage0 { 0u32 } else { 1u32 };

                // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
                unsafe {
                    reduce_stage.clone().launch(
                        LaunchConfig {
                            grid_dim: (stage_grid, 1, 1),
                            block_dim: (block_dim, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        (
                            mask,
                            &self.var_log_true,
                            &self.var_log_false,
                            in_buf,
                            stage_n,
                            mode,
                            out_buf,
                        ),
                    )
                }
                .map_err(|e| {
                    XlogError::Kernel(format!("xgcf_free_var_reduce_stage failed: {}", e))
                })?;

                if out_len == 1 {
                    let result_buf = if output_is_a { &buf_a } else { &buf_b };
                    // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
                    unsafe {
                        add_scalar.clone().launch(
                            LaunchConfig {
                                grid_dim: (1, 1, 1),
                                block_dim: (1, 1, 1),
                                shared_mem_bytes: 0,
                            },
                            (&mut self.values, self.root, result_buf),
                        )
                    }
                    .map_err(|e| XlogError::Kernel(format!("xgcf_add_scalar failed: {}", e)))?;
                    break;
                }

                stage_n = out_len;
                stage0 = false;
                output_is_a = !output_is_a;
            }
        }

        Ok(())
    }

    /// Evaluate the circuit and populate `grad_true/grad_false` on the device (no host reads).
    ///
    /// Preconditions:
    /// - `var_log_true/var_log_false` contain the current weights on device. Callers must validate
    ///   numeric outputs: NaN or undefined normalization that reaches evaluation is represented by
    ///   a non-finite device result because this API cannot return a host-side numeric error.
    /// - Caller may read back results for testing/debugging, but this API performs no dtoh transfers.
    pub fn eval_grads_inplace(&mut self, provider: &CudaKernelProvider) -> Result<()> {
        let device = provider.device().inner();

        // Forward pass (identical to eval_log_wmc, minus weight upload and root readback).
        let func = device
            .get_func(CIRCUIT_MODULE, circuit_kernels::XGCF_FORWARD_LEVEL)
            .ok_or_else(|| XlogError::Kernel("xgcf_forward_level kernel not found".to_string()))?;

        let block_size: u32 = 256;
        let num_levels: usize = self.num_levels as usize;
        for level in 0..num_levels {
            let num_level_nodes: usize = match self.level_offsets_host.as_ref() {
                Some(off) => checked_host_level_width(off, level)?,
                None => self.level_nodes.len(),
            };
            if num_level_nodes == 0 {
                continue;
            }

            let num_blocks =
                checked_gpu_launch_blocks("xgcf_forward_level", num_level_nodes, block_size)?;
            let config = LaunchConfig {
                grid_dim: (num_blocks, 1, 1),
                block_dim: (block_size, 1, 1),
                shared_mem_bytes: 0,
            };
            let level_u32: u32 = level as u32;

            let mut params: Vec<*mut c_void> = vec![
                (&self.node_type).as_kernel_param(),
                (&self.child_offsets).as_kernel_param(),
                (&self.child_indices).as_kernel_param(),
                (&self.lit).as_kernel_param(),
                (&self.decision_var).as_kernel_param(),
                (&self.decision_child_false).as_kernel_param(),
                (&self.decision_child_true).as_kernel_param(),
                (&self.level_nodes).as_kernel_param(),
                (&self.level_offsets).as_kernel_param(),
                level_u32.as_kernel_param(),
                (&self.var_log_true).as_kernel_param(),
                (&self.var_log_false).as_kernel_param(),
                (&self.values).as_kernel_param(),
            ];

            // SAFETY: xgcf_forward_level(...) writes values for the provided level nodes.
            unsafe { func.clone().launch(config, &mut params) }
                .map_err(|e| XlogError::Kernel(format!("xgcf_forward_level failed: {}", e)))?;
        }

        // Backward pass buffers.
        device
            .memset_zeros(&mut self.adj)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero adj buffer: {}", e)))?;
        device
            .memset_zeros(&mut self.grad_true)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero grad_true buffer: {}", e)))?;
        device
            .memset_zeros(&mut self.grad_false)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero grad_false buffer: {}", e)))?;

        // Set root adjoint to 1.0 via GPU kernel (avoid host copy).
        let root_idx = self.root as usize;
        let mut root_adj_view = self.adj.slice_mut(root_idx..(root_idx + 1));
        let fill_const = device
            .get_func(ARITH_MODULE, arith_kernels::ARITH_FILL_CONST_F64)
            .ok_or_else(|| {
                XlogError::Kernel("arith_fill_const_f64 kernel not found".to_string())
            })?;
        // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
        unsafe {
            fill_const.clone().launch(
                LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                },
                (1.0_f64, 1u32, &mut root_adj_view),
            )
        }
        .map_err(|e| XlogError::Kernel(format!("arith_fill_const_f64 failed: {}", e)))?;

        let propagate = device
            .get_func(
                CIRCUIT_MODULE,
                circuit_kernels::XGCF_BACKWARD_LEVEL_PROPAGATE,
            )
            .ok_or_else(|| {
                XlogError::Kernel("xgcf_backward_level_propagate kernel not found".to_string())
            })?;
        let decision_grad = device
            .get_func(
                CIRCUIT_MODULE,
                circuit_kernels::XGCF_BACKWARD_LEVEL_DECISION_GRAD,
            )
            .ok_or_else(|| {
                XlogError::Kernel("xgcf_backward_level_decision_grad kernel not found".to_string())
            })?;
        let lit_grad = device
            .get_func(
                CIRCUIT_MODULE,
                circuit_kernels::XGCF_BACKWARD_LEVEL_LIT_GRAD,
            )
            .ok_or_else(|| {
                XlogError::Kernel("xgcf_backward_level_lit_grad kernel not found".to_string())
            })?;

        let num_levels: usize = self.num_levels as usize;
        for level in (0..num_levels).rev() {
            let num_level_nodes: usize = match self.level_offsets_host.as_ref() {
                Some(off) => checked_host_level_width(off, level)?,
                None => self.level_nodes.len(),
            };
            if num_level_nodes == 0 {
                continue;
            }

            let num_blocks =
                checked_gpu_launch_blocks("xgcf_backward_level", num_level_nodes, block_size)?;
            let config = LaunchConfig {
                grid_dim: (num_blocks, 1, 1),
                block_dim: (block_size, 1, 1),
                shared_mem_bytes: 0,
            };
            let level_u32: u32 = level as u32;

            let mut params: Vec<*mut c_void> = vec![
                (&self.node_type).as_kernel_param(),
                (&self.child_offsets).as_kernel_param(),
                (&self.child_indices).as_kernel_param(),
                (&self.decision_var).as_kernel_param(),
                (&self.decision_child_false).as_kernel_param(),
                (&self.decision_child_true).as_kernel_param(),
                (&self.level_nodes).as_kernel_param(),
                (&self.level_offsets).as_kernel_param(),
                level_u32.as_kernel_param(),
                (&self.var_log_true).as_kernel_param(),
                (&self.var_log_false).as_kernel_param(),
                (&self.values).as_kernel_param(),
                (&self.adj).as_kernel_param(),
            ];

            // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
            unsafe { propagate.clone().launch(config, &mut params) }.map_err(|e| {
                XlogError::Kernel(format!("xgcf_backward_level_propagate failed: {}", e))
            })?;

            let mut params: Vec<*mut c_void> = vec![
                (&self.node_type).as_kernel_param(),
                (&self.decision_var).as_kernel_param(),
                (&self.decision_child_false).as_kernel_param(),
                (&self.decision_child_true).as_kernel_param(),
                (&self.level_nodes).as_kernel_param(),
                (&self.level_offsets).as_kernel_param(),
                level_u32.as_kernel_param(),
                (&self.var_log_true).as_kernel_param(),
                (&self.var_log_false).as_kernel_param(),
                (&self.values).as_kernel_param(),
                (&self.adj).as_kernel_param(),
                (&self.grad_true).as_kernel_param(),
                (&self.grad_false).as_kernel_param(),
            ];

            // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
            unsafe { decision_grad.clone().launch(config, &mut params) }.map_err(|e| {
                XlogError::Kernel(format!("xgcf_backward_level_decision_grad failed: {}", e))
            })?;

            // SAFETY: kernel arguments match the PTX signature; device buffers were allocated with sufficient size
            unsafe {
                lit_grad.clone().launch(
                    config,
                    (
                        &self.node_type,
                        &self.lit,
                        &self.level_nodes,
                        &self.level_offsets,
                        level_u32,
                        &self.adj,
                        &self.grad_true,
                        &self.grad_false,
                    ),
                )
            }
            .map_err(|e| {
                XlogError::Kernel(format!("xgcf_backward_level_lit_grad failed: {}", e))
            })?;
        }

        self.apply_free_var_correction(provider, true, true)?;
        // No device synchronize: callers batch multiple eval/backward calls
        // before syncing at the query boundary.
        Ok(())
    }

    #[cfg(feature = "host-io")]
    /// Evaluates log weighted model count and returns the host scalar.
    pub fn eval_log_wmc(
        &mut self,
        provider: &CudaKernelProvider,
        var_log_weights: &[(f64, f64)],
    ) -> Result<f64> {
        let device = provider.device().inner();
        let mut out_log_z = provider.memory().alloc::<f64>(1)?;
        self.eval_log_wmc_device_into(provider, var_log_weights, &mut out_log_z)?;

        let mut host = [0.0_f64];
        device
            .dtoh_sync_copy_into(&out_log_z, &mut host)
            .map_err(|e| XlogError::Kernel(format!("Failed to read circuit root value: {}", e)))?;
        validate_circuit_value(host[0])
    }

    #[cfg(feature = "host-io")]
    /// Evaluates log weighted model count and returns host gradients.
    pub fn eval_log_wmc_and_grads(
        &mut self,
        provider: &CudaKernelProvider,
        var_log_weights: &[(f64, f64)],
    ) -> Result<(f64, Vec<f64>, Vec<f64>)> {
        let weights_len = (self.max_var as usize) + 1;
        if var_log_weights.len() < weights_len {
            return Err(XlogError::Compilation(format!(
                "GPU XGCF weights init expects weight table len >= {}, got {}",
                weights_len,
                var_log_weights.len()
            )));
        }
        self.set_base_weights(provider, var_log_weights)?;
        self.eval_grads_inplace(provider)?;

        let device = provider.device().inner();

        let mut host_grad_true: Vec<f64> = vec![0.0; weights_len];
        let mut host_grad_false: Vec<f64> = vec![0.0; weights_len];

        let root_idx = self.root as usize;
        let root_view = self.values.slice(root_idx..(root_idx + 1));
        let mut log_z = [0.0_f64];
        device
            .dtoh_sync_copy_into(&root_view, &mut log_z)
            .map_err(|e| XlogError::Kernel(format!("Failed to read circuit root value: {}", e)))?;
        let log_z = validate_circuit_value(log_z[0])?;

        device
            .dtoh_sync_copy_into(&self.grad_true, &mut host_grad_true)
            .map_err(|e| XlogError::Kernel(format!("Failed to download grad_true: {}", e)))?;
        device
            .dtoh_sync_copy_into(&self.grad_false, &mut host_grad_false)
            .map_err(|e| XlogError::Kernel(format!("Failed to download grad_false: {}", e)))?;
        validate_circuit_gradient_values(&host_grad_true, &host_grad_false)?;

        Ok((log_z, host_grad_true, host_grad_false))
    }

    /// Evaluate the circuit under an arbitrary differentiable [`SemiringKind`] and write
    /// the scalar root value into `out_val` without a host transfer.
    pub fn eval_semiring_device_inplace(
        &mut self,
        provider: &CudaKernelProvider,
        semiring: SemiringKind,
        out_val: &mut TrackedCudaSlice<f64>,
    ) -> Result<()> {
        semiring.validate()?;
        if out_val.len() != 1 {
            return Err(XlogError::Compilation(format!(
                "GPU device semiring output len {} != 1",
                out_val.len()
            )));
        }
        let semiring_mode = semiring.kernel_mode();
        let beta = semiring.kernel_beta();

        let device = provider.device().inner();
        let func = device
            .get_func(CIRCUIT_MODULE, circuit_kernels::XGCF_SEMIRING_FORWARD_LEVEL)
            .ok_or_else(|| {
                XlogError::Kernel("xgcf_semiring_forward_level kernel not found".to_string())
            })?;

        let block_size: u32 = 256;
        let num_levels: usize = self.num_levels as usize;
        for level in 0..num_levels {
            let num_level_nodes: usize = match self.level_offsets_host.as_ref() {
                Some(off) => checked_host_level_width(off, level)?,
                None => self.level_nodes.len(),
            };
            if num_level_nodes == 0 {
                continue;
            }
            let num_blocks = checked_gpu_launch_blocks(
                "xgcf_semiring_forward_level",
                num_level_nodes,
                block_size,
            )?;
            let config = LaunchConfig {
                grid_dim: (num_blocks, 1, 1),
                block_dim: (block_size, 1, 1),
                shared_mem_bytes: 0,
            };
            let level_u32: u32 = level as u32;
            let mut params: Vec<*mut c_void> = vec![
                (&self.node_type).as_kernel_param(),
                (&self.child_offsets).as_kernel_param(),
                (&self.child_indices).as_kernel_param(),
                (&self.lit).as_kernel_param(),
                (&self.decision_var).as_kernel_param(),
                (&self.decision_child_false).as_kernel_param(),
                (&self.decision_child_true).as_kernel_param(),
                (&self.level_nodes).as_kernel_param(),
                (&self.level_offsets).as_kernel_param(),
                level_u32.as_kernel_param(),
                (&self.var_log_true).as_kernel_param(),
                (&self.var_log_false).as_kernel_param(),
                semiring_mode.as_kernel_param(),
                beta.as_kernel_param(),
                (&self.values).as_kernel_param(),
            ];
            // SAFETY: kernel arguments match `xgcf_semiring_forward_level` in `kernels/circuit.cu`.
            unsafe { func.clone().launch(config, &mut params) }.map_err(|e| {
                XlogError::Kernel(format!("xgcf_semiring_forward_level failed: {}", e))
            })?;
        }

        self.apply_semiring_free_var_correction(provider, semiring, true, false)?;

        let root_idx = self.root as usize;
        let root_view = self.values.slice(root_idx..(root_idx + 1));
        device.dtod_copy(&root_view, out_val).map_err(|e| {
            XlogError::Kernel(format!("Failed to copy device semiring root: {}", e))
        })?;
        Ok(())
    }

    /// Upload variable additive weights and evaluate [`SemiringKind`] into `out_val`.
    pub fn eval_semiring_device_into(
        &mut self,
        provider: &CudaKernelProvider,
        semiring: SemiringKind,
        var_weights: &[(f64, f64)],
        out_val: &mut TrackedCudaSlice<f64>,
    ) -> Result<()> {
        semiring.validate()?;
        self.set_base_weights(provider, var_weights)?;
        self.eval_semiring_device_inplace(provider, semiring, out_val)
    }

    fn apply_semiring_free_var_correction(
        &mut self,
        provider: &CudaKernelProvider,
        semiring: SemiringKind,
        apply_value: bool,
        apply_grads: bool,
    ) -> Result<()> {
        let Some(mask) = self.free_var_mask.as_ref() else {
            return Ok(());
        };
        let n = checked_gpu_u32_len("free-var mask", mask.len())?;
        if n == 0 {
            return Ok(());
        }
        let semiring_mode = semiring.kernel_mode();
        let beta = semiring.kernel_beta();

        let device = provider.device().inner();
        let block_dim = 256u32;
        let grid_dim = n.div_ceil(block_dim);

        if apply_grads {
            let apply_grad = device
                .get_func(
                    CIRCUIT_MODULE,
                    circuit_kernels::XGCF_SEMIRING_FREE_VAR_APPLY_GRAD,
                )
                .ok_or_else(|| {
                    XlogError::Kernel(
                        "xgcf_semiring_free_var_apply_grad kernel not found".to_string(),
                    )
                })?;
            let mut params: Vec<*mut c_void> = vec![
                mask.as_kernel_param(),
                (&self.var_log_true).as_kernel_param(),
                (&self.var_log_false).as_kernel_param(),
                n.as_kernel_param(),
                semiring_mode.as_kernel_param(),
                beta.as_kernel_param(),
                (&self.grad_true).as_kernel_param(),
                (&self.grad_false).as_kernel_param(),
            ];
            // SAFETY: kernel arguments match `xgcf_semiring_free_var_apply_grad` in `kernels/circuit.cu`.
            unsafe {
                apply_grad.clone().launch(
                    LaunchConfig {
                        grid_dim: (grid_dim, 1, 1),
                        block_dim: (block_dim, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    &mut params,
                )
            }
            .map_err(|e| {
                XlogError::Kernel(format!("xgcf_semiring_free_var_apply_grad failed: {}", e))
            })?;
        }

        if apply_value {
            let reduce_stage = device
                .get_func(
                    CIRCUIT_MODULE,
                    circuit_kernels::XGCF_SEMIRING_FREE_VAR_REDUCE_STAGE,
                )
                .ok_or_else(|| {
                    XlogError::Kernel(
                        "xgcf_semiring_free_var_reduce_stage kernel not found".to_string(),
                    )
                })?;
            let add_scalar = device
                .get_func(CIRCUIT_MODULE, circuit_kernels::XGCF_ADD_SCALAR)
                .ok_or_else(|| XlogError::Kernel("xgcf_add_scalar kernel not found".to_string()))?;

            let memory = provider.memory();
            let mut buf_a = memory.alloc::<f64>(n as usize)?;
            let mut buf_b = memory.alloc::<f64>(n as usize)?;

            let mut stage_n = n;
            let mut stage0 = true;
            let mut output_is_a = true;
            loop {
                let out_len = stage_n.div_ceil(2);
                let stage_grid = out_len.div_ceil(block_dim);
                let (in_buf, out_buf): (&TrackedCudaSlice<f64>, &mut TrackedCudaSlice<f64>) =
                    if output_is_a {
                        (&buf_b, &mut buf_a)
                    } else {
                        (&buf_a, &mut buf_b)
                    };
                let mode = if stage0 { 0u32 } else { 1u32 };
                let mut params: Vec<*mut c_void> = vec![
                    mask.as_kernel_param(),
                    (&self.var_log_true).as_kernel_param(),
                    (&self.var_log_false).as_kernel_param(),
                    in_buf.as_kernel_param(),
                    stage_n.as_kernel_param(),
                    mode.as_kernel_param(),
                    semiring_mode.as_kernel_param(),
                    beta.as_kernel_param(),
                    out_buf.as_kernel_param(),
                ];
                // SAFETY: kernel arguments match `xgcf_semiring_free_var_reduce_stage` in `kernels/circuit.cu`.
                unsafe {
                    reduce_stage.clone().launch(
                        LaunchConfig {
                            grid_dim: (stage_grid, 1, 1),
                            block_dim: (block_dim, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        &mut params,
                    )
                }
                .map_err(|e| {
                    XlogError::Kernel(format!("xgcf_semiring_free_var_reduce_stage failed: {}", e))
                })?;

                if out_len == 1 {
                    let result_buf = if output_is_a { &buf_a } else { &buf_b };
                    // SAFETY: kernel arguments match `xgcf_add_scalar` in `kernels/circuit.cu`.
                    unsafe {
                        add_scalar.clone().launch(
                            LaunchConfig {
                                grid_dim: (1, 1, 1),
                                block_dim: (1, 1, 1),
                                shared_mem_bytes: 0,
                            },
                            (&mut self.values, self.root, result_buf),
                        )
                    }
                    .map_err(|e| XlogError::Kernel(format!("xgcf_add_scalar failed: {}", e)))?;
                    break;
                }

                stage_n = out_len;
                stage0 = false;
                output_is_a = !output_is_a;
            }
        }

        Ok(())
    }

    /// Evaluate the circuit and reverse-mode gradients (or tropical subgradients) under
    /// [`SemiringKind`] in place on the device with zero host readbacks.
    pub fn eval_semiring_grads_inplace(
        &mut self,
        provider: &CudaKernelProvider,
        semiring: SemiringKind,
    ) -> Result<()> {
        semiring.validate()?;
        let semiring_mode = semiring.kernel_mode();
        let beta = semiring.kernel_beta();
        let device = provider.device().inner();

        let func = device
            .get_func(CIRCUIT_MODULE, circuit_kernels::XGCF_SEMIRING_FORWARD_LEVEL)
            .ok_or_else(|| {
                XlogError::Kernel("xgcf_semiring_forward_level kernel not found".to_string())
            })?;

        let block_size: u32 = 256;
        let num_levels: usize = self.num_levels as usize;
        for level in 0..num_levels {
            let num_level_nodes: usize = match self.level_offsets_host.as_ref() {
                Some(off) => checked_host_level_width(off, level)?,
                None => self.level_nodes.len(),
            };
            if num_level_nodes == 0 {
                continue;
            }
            let num_blocks = checked_gpu_launch_blocks(
                "xgcf_semiring_forward_level",
                num_level_nodes,
                block_size,
            )?;
            let config = LaunchConfig {
                grid_dim: (num_blocks, 1, 1),
                block_dim: (block_size, 1, 1),
                shared_mem_bytes: 0,
            };
            let level_u32: u32 = level as u32;
            let mut params: Vec<*mut c_void> = vec![
                (&self.node_type).as_kernel_param(),
                (&self.child_offsets).as_kernel_param(),
                (&self.child_indices).as_kernel_param(),
                (&self.lit).as_kernel_param(),
                (&self.decision_var).as_kernel_param(),
                (&self.decision_child_false).as_kernel_param(),
                (&self.decision_child_true).as_kernel_param(),
                (&self.level_nodes).as_kernel_param(),
                (&self.level_offsets).as_kernel_param(),
                level_u32.as_kernel_param(),
                (&self.var_log_true).as_kernel_param(),
                (&self.var_log_false).as_kernel_param(),
                semiring_mode.as_kernel_param(),
                beta.as_kernel_param(),
                (&self.values).as_kernel_param(),
            ];
            // SAFETY: kernel arguments match `xgcf_semiring_forward_level` in `kernels/circuit.cu`.
            unsafe { func.clone().launch(config, &mut params) }.map_err(|e| {
                XlogError::Kernel(format!("xgcf_semiring_forward_level failed: {}", e))
            })?;
        }

        device
            .memset_zeros(&mut self.adj)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero adj buffer: {}", e)))?;
        device
            .memset_zeros(&mut self.grad_true)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero grad_true buffer: {}", e)))?;
        device
            .memset_zeros(&mut self.grad_false)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero grad_false buffer: {}", e)))?;

        let root_idx = self.root as usize;
        let mut root_adj_view = self.adj.slice_mut(root_idx..(root_idx + 1));
        let fill_const = device
            .get_func(ARITH_MODULE, arith_kernels::ARITH_FILL_CONST_F64)
            .ok_or_else(|| {
                XlogError::Kernel("arith_fill_const_f64 kernel not found".to_string())
            })?;
        // SAFETY: kernel arguments match `arith_fill_const_f64`.
        unsafe {
            fill_const.clone().launch(
                LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                },
                (1.0_f64, 1u32, &mut root_adj_view),
            )
        }
        .map_err(|e| XlogError::Kernel(format!("arith_fill_const_f64 failed: {}", e)))?;

        let propagate = device
            .get_func(
                CIRCUIT_MODULE,
                circuit_kernels::XGCF_SEMIRING_BACKWARD_LEVEL_PROPAGATE,
            )
            .ok_or_else(|| {
                XlogError::Kernel(
                    "xgcf_semiring_backward_level_propagate kernel not found".to_string(),
                )
            })?;
        let decision_grad = device
            .get_func(
                CIRCUIT_MODULE,
                circuit_kernels::XGCF_SEMIRING_BACKWARD_LEVEL_DECISION_GRAD,
            )
            .ok_or_else(|| {
                XlogError::Kernel(
                    "xgcf_semiring_backward_level_decision_grad kernel not found".to_string(),
                )
            })?;
        let lit_grad = device
            .get_func(
                CIRCUIT_MODULE,
                circuit_kernels::XGCF_SEMIRING_BACKWARD_LEVEL_LIT_GRAD,
            )
            .ok_or_else(|| {
                XlogError::Kernel(
                    "xgcf_semiring_backward_level_lit_grad kernel not found".to_string(),
                )
            })?;

        for level in (0..num_levels).rev() {
            let num_level_nodes: usize = match self.level_offsets_host.as_ref() {
                Some(off) => checked_host_level_width(off, level)?,
                None => self.level_nodes.len(),
            };
            if num_level_nodes == 0 {
                continue;
            }
            let num_blocks = checked_gpu_launch_blocks(
                "xgcf_semiring_backward_level",
                num_level_nodes,
                block_size,
            )?;
            let config = LaunchConfig {
                grid_dim: (num_blocks, 1, 1),
                block_dim: (block_size, 1, 1),
                shared_mem_bytes: 0,
            };
            let level_u32: u32 = level as u32;

            let mut params: Vec<*mut c_void> = vec![
                (&self.node_type).as_kernel_param(),
                (&self.child_offsets).as_kernel_param(),
                (&self.child_indices).as_kernel_param(),
                (&self.decision_var).as_kernel_param(),
                (&self.decision_child_false).as_kernel_param(),
                (&self.decision_child_true).as_kernel_param(),
                (&self.level_nodes).as_kernel_param(),
                (&self.level_offsets).as_kernel_param(),
                level_u32.as_kernel_param(),
                (&self.var_log_true).as_kernel_param(),
                (&self.var_log_false).as_kernel_param(),
                (&self.values).as_kernel_param(),
                semiring_mode.as_kernel_param(),
                beta.as_kernel_param(),
                (&self.adj).as_kernel_param(),
            ];
            // SAFETY: kernel arguments match `xgcf_semiring_backward_level_propagate`.
            unsafe { propagate.clone().launch(config, &mut params) }.map_err(|e| {
                XlogError::Kernel(format!(
                    "xgcf_semiring_backward_level_propagate failed: {}",
                    e
                ))
            })?;

            let mut params: Vec<*mut c_void> = vec![
                (&self.node_type).as_kernel_param(),
                (&self.decision_var).as_kernel_param(),
                (&self.decision_child_false).as_kernel_param(),
                (&self.decision_child_true).as_kernel_param(),
                (&self.level_nodes).as_kernel_param(),
                (&self.level_offsets).as_kernel_param(),
                level_u32.as_kernel_param(),
                (&self.var_log_true).as_kernel_param(),
                (&self.var_log_false).as_kernel_param(),
                (&self.values).as_kernel_param(),
                (&self.adj).as_kernel_param(),
                semiring_mode.as_kernel_param(),
                beta.as_kernel_param(),
                (&self.grad_true).as_kernel_param(),
                (&self.grad_false).as_kernel_param(),
            ];
            // SAFETY: kernel arguments match `xgcf_semiring_backward_level_decision_grad`.
            unsafe { decision_grad.clone().launch(config, &mut params) }.map_err(|e| {
                XlogError::Kernel(format!(
                    "xgcf_semiring_backward_level_decision_grad failed: {}",
                    e
                ))
            })?;

            let mut params: Vec<*mut c_void> = vec![
                (&self.node_type).as_kernel_param(),
                (&self.lit).as_kernel_param(),
                (&self.level_nodes).as_kernel_param(),
                (&self.level_offsets).as_kernel_param(),
                level_u32.as_kernel_param(),
                (&self.values).as_kernel_param(),
                (&self.adj).as_kernel_param(),
                semiring_mode.as_kernel_param(),
                beta.as_kernel_param(),
                (&self.grad_true).as_kernel_param(),
                (&self.grad_false).as_kernel_param(),
            ];
            // SAFETY: kernel arguments match `xgcf_semiring_backward_level_lit_grad`.
            unsafe { lit_grad.clone().launch(config, &mut params) }.map_err(|e| {
                XlogError::Kernel(format!(
                    "xgcf_semiring_backward_level_lit_grad failed: {}",
                    e
                ))
            })?;
        }

        self.apply_semiring_free_var_correction(provider, semiring, true, true)?;
        Ok(())
    }

    #[cfg(feature = "host-io")]
    /// Evaluate [`SemiringKind`] on GPU and return the host scalar root value.
    pub fn eval_semiring(
        &mut self,
        provider: &CudaKernelProvider,
        semiring: SemiringKind,
        var_weights: &[(f64, f64)],
    ) -> Result<f64> {
        let device = provider.device().inner();
        let mut out_val = provider.memory().alloc::<f64>(1)?;
        self.eval_semiring_device_into(provider, semiring, var_weights, &mut out_val)?;

        let mut host = [0.0_f64];
        device
            .dtoh_sync_copy_into(&out_val, &mut host)
            .map_err(|e| {
                XlogError::Kernel(format!("Failed to read semiring circuit root value: {}", e))
            })?;
        validate_circuit_value(host[0])
    }

    #[cfg(feature = "host-io")]
    /// Evaluate [`SemiringKind`] on GPU and return host root value plus variable gradients.
    pub fn eval_semiring_and_grads(
        &mut self,
        provider: &CudaKernelProvider,
        semiring: SemiringKind,
        var_weights: &[(f64, f64)],
    ) -> Result<(f64, Vec<f64>, Vec<f64>)> {
        semiring.validate()?;
        let weights_len = (self.max_var as usize) + 1;
        if var_weights.len() < weights_len {
            return Err(XlogError::Compilation(format!(
                "GPU XGCF weights init expects weight table len >= {}, got {}",
                weights_len,
                var_weights.len()
            )));
        }
        self.set_base_weights(provider, var_weights)?;
        self.eval_semiring_grads_inplace(provider, semiring)?;

        let device = provider.device().inner();
        let mut host_grad_true: Vec<f64> = vec![0.0; weights_len];
        let mut host_grad_false: Vec<f64> = vec![0.0; weights_len];

        let root_idx = self.root as usize;
        let root_view = self.values.slice(root_idx..(root_idx + 1));
        let mut root_val = [0.0_f64];
        device
            .dtoh_sync_copy_into(&root_view, &mut root_val)
            .map_err(|e| {
                XlogError::Kernel(format!("Failed to read semiring circuit root value: {}", e))
            })?;
        let root_val = validate_circuit_value(root_val[0])?;

        device
            .dtoh_sync_copy_into(&self.grad_true, &mut host_grad_true)
            .map_err(|e| XlogError::Kernel(format!("Failed to download grad_true: {}", e)))?;
        device
            .dtoh_sync_copy_into(&self.grad_false, &mut host_grad_false)
            .map_err(|e| XlogError::Kernel(format!("Failed to download grad_false: {}", e)))?;
        validate_circuit_gradient_values(&host_grad_true, &host_grad_false)?;

        Ok((root_val, host_grad_true, host_grad_false))
    }

    /// Evaluate a batch of `batch_size` parallel variable-weight worlds against this
    /// circuit under [`SemiringKind`] in a single GPU launch (`1` block per world) with
    /// zero host transfers.
    ///
    /// Buffer layouts:
    /// - `var_true_batch` and `var_false_batch`: `[batch_size, max_var + 1]`
    /// - `values_batch`: `[batch_size, node_cap]`
    /// - `out_roots`: `[batch_size]`
    #[expect(
        clippy::too_many_arguments,
        reason = "batched device evaluation keeps the provider, semiring, weight tables, scratch workspace, output roots, and batch size explicit"
    )]
    pub fn eval_semiring_batched_device(
        &self,
        provider: &CudaKernelProvider,
        semiring: SemiringKind,
        var_true_batch: &TrackedCudaSlice<f64>,
        var_false_batch: &TrackedCudaSlice<f64>,
        values_batch: &mut TrackedCudaSlice<f64>,
        out_roots: &mut TrackedCudaSlice<f64>,
        batch_size: u32,
    ) -> Result<()> {
        semiring.validate()?;
        if batch_size == 0 {
            return Ok(());
        }
        let var_stride = self
            .max_var
            .checked_add(1)
            .ok_or_else(|| XlogError::Compilation("GPU XGCF var_stride overflow".to_string()))?;
        let value_stride = self.node_cap;
        let expected_vars = (batch_size as usize)
            .checked_mul(var_stride as usize)
            .ok_or_else(|| {
                XlogError::Compilation("GPU XGCF batched var buffer overflow".to_string())
            })?;
        let expected_vals = (batch_size as usize)
            .checked_mul(value_stride as usize)
            .ok_or_else(|| {
                XlogError::Compilation("GPU XGCF batched value buffer overflow".to_string())
            })?;
        if var_true_batch.len() != expected_vars || var_false_batch.len() != expected_vars {
            return Err(XlogError::Compilation(format!(
                "GPU XGCF batched weight buffers must have len {}",
                expected_vars
            )));
        }
        if values_batch.len() != expected_vals {
            return Err(XlogError::Compilation(format!(
                "GPU XGCF batched values buffer must have len {}",
                expected_vals
            )));
        }
        if out_roots.len() != batch_size as usize {
            return Err(XlogError::Compilation(format!(
                "GPU XGCF batched out_roots len {} != batch_size {}",
                out_roots.len(),
                batch_size
            )));
        }

        let semiring_mode = semiring.kernel_mode();
        let beta = semiring.kernel_beta();
        let device = provider.device().inner();
        let eval_all = device
            .get_func(
                CIRCUIT_MODULE,
                circuit_kernels::XGCF_SEMIRING_EVAL_ALL_LEVELS_BATCHED,
            )
            .ok_or_else(|| {
                XlogError::Kernel(
                    "xgcf_semiring_eval_all_levels_batched kernel not found".to_string(),
                )
            })?;

        let null_free_mask: cudarc::driver::sys::CUdeviceptr = 0;
        let free_mask_param = match self.free_var_mask.as_ref() {
            Some(mask) => mask.as_kernel_param(),
            None => null_free_mask.as_kernel_param(),
        };

        let mut params: Vec<*mut c_void> = vec![
            (&self.node_type).as_kernel_param(),
            (&self.child_offsets).as_kernel_param(),
            (&self.child_indices).as_kernel_param(),
            (&self.lit).as_kernel_param(),
            (&self.decision_var).as_kernel_param(),
            (&self.decision_child_false).as_kernel_param(),
            (&self.decision_child_true).as_kernel_param(),
            (&self.level_nodes).as_kernel_param(),
            (&self.level_offsets).as_kernel_param(),
            self.num_levels.as_kernel_param(),
            self.root.as_kernel_param(),
            free_mask_param,
            var_true_batch.as_kernel_param(),
            var_false_batch.as_kernel_param(),
            var_stride.as_kernel_param(),
            values_batch.as_kernel_param(),
            value_stride.as_kernel_param(),
            out_roots.as_kernel_param(),
            batch_size.as_kernel_param(),
            semiring_mode.as_kernel_param(),
            beta.as_kernel_param(),
        ];
        // SAFETY: kernel arguments match `xgcf_semiring_eval_all_levels_batched`.
        unsafe {
            eval_all.clone().launch(
                LaunchConfig {
                    grid_dim: (batch_size, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                &mut params,
            )
        }
        .map_err(|e| {
            XlogError::Kernel(format!(
                "xgcf_semiring_eval_all_levels_batched failed: {}",
                e
            ))
        })?;
        Ok(())
    }

    /// Evaluate a batch of `batch_size` parallel variable-weight worlds and compute
    /// reverse-mode VJPs (scaled by optional per-world upstream cotangents `grad_out_batch`)
    /// under [`SemiringKind`] in two GPU launches (1 forward + 1 backward), zero host copies.
    #[expect(
        clippy::too_many_arguments,
        reason = "batched device forward+backward keeps all zero-copy device buffers explicit"
    )]
    pub fn eval_semiring_grads_batched_device(
        &self,
        provider: &CudaKernelProvider,
        semiring: SemiringKind,
        var_true_batch: &TrackedCudaSlice<f64>,
        var_false_batch: &TrackedCudaSlice<f64>,
        grad_out_batch: Option<&TrackedCudaSlice<f64>>,
        values_batch: &mut TrackedCudaSlice<f64>,
        adj_batch: &mut TrackedCudaSlice<f64>,
        out_roots: &mut TrackedCudaSlice<f64>,
        grad_true_batch: &mut TrackedCudaSlice<f64>,
        grad_false_batch: &mut TrackedCudaSlice<f64>,
        batch_size: u32,
    ) -> Result<()> {
        semiring.validate()?;
        if batch_size == 0 {
            return Ok(());
        }
        if let Some(go) = grad_out_batch {
            if go.len() != batch_size as usize {
                return Err(XlogError::Compilation(format!(
                    "GPU XGCF batched grad_out len {} != batch_size {}",
                    go.len(),
                    batch_size
                )));
            }
        }
        let var_stride = self
            .max_var
            .checked_add(1)
            .ok_or_else(|| XlogError::Compilation("GPU XGCF var_stride overflow".to_string()))?;
        let value_stride = self.node_cap;
        let expected_vars = (batch_size as usize)
            .checked_mul(var_stride as usize)
            .ok_or_else(|| {
                XlogError::Compilation("GPU XGCF batched var buffer overflow".to_string())
            })?;
        let expected_vals = (batch_size as usize)
            .checked_mul(value_stride as usize)
            .ok_or_else(|| {
                XlogError::Compilation("GPU XGCF batched value buffer overflow".to_string())
            })?;
        if adj_batch.len() != expected_vals {
            return Err(XlogError::Compilation(format!(
                "GPU XGCF batched adj buffer must have len {}",
                expected_vals
            )));
        }
        if grad_true_batch.len() != expected_vars || grad_false_batch.len() != expected_vars {
            return Err(XlogError::Compilation(format!(
                "GPU XGCF batched grad buffers must have len {}",
                expected_vars
            )));
        }

        self.eval_semiring_batched_device(
            provider,
            semiring,
            var_true_batch,
            var_false_batch,
            values_batch,
            out_roots,
            batch_size,
        )?;

        let device = provider.device().inner();
        device
            .memset_zeros(adj_batch)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero batched adj: {}", e)))?;
        device
            .memset_zeros(grad_true_batch)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero batched grad_true: {}", e)))?;
        device
            .memset_zeros(grad_false_batch)
            .map_err(|e| XlogError::Kernel(format!("Failed to zero batched grad_false: {}", e)))?;

        let backward_all = device
            .get_func(
                CIRCUIT_MODULE,
                circuit_kernels::XGCF_SEMIRING_BACKWARD_ALL_LEVELS_BATCHED,
            )
            .ok_or_else(|| {
                XlogError::Kernel(
                    "xgcf_semiring_backward_all_levels_batched kernel not found".to_string(),
                )
            })?;

        let semiring_mode = semiring.kernel_mode();
        let beta = semiring.kernel_beta();
        let null_free_mask: cudarc::driver::sys::CUdeviceptr = 0;
        let null_grad_out: cudarc::driver::sys::CUdeviceptr = 0;
        let free_mask_param = match self.free_var_mask.as_ref() {
            Some(mask) => mask.as_kernel_param(),
            None => null_free_mask.as_kernel_param(),
        };
        let grad_out_param = match grad_out_batch {
            Some(go) => go.as_kernel_param(),
            None => null_grad_out.as_kernel_param(),
        };

        let mut params: Vec<*mut c_void> = vec![
            (&self.node_type).as_kernel_param(),
            (&self.child_offsets).as_kernel_param(),
            (&self.child_indices).as_kernel_param(),
            (&self.lit).as_kernel_param(),
            (&self.decision_var).as_kernel_param(),
            (&self.decision_child_false).as_kernel_param(),
            (&self.decision_child_true).as_kernel_param(),
            (&self.level_nodes).as_kernel_param(),
            (&self.level_offsets).as_kernel_param(),
            self.num_levels.as_kernel_param(),
            self.root.as_kernel_param(),
            free_mask_param,
            var_true_batch.as_kernel_param(),
            var_false_batch.as_kernel_param(),
            var_stride.as_kernel_param(),
            values_batch.as_kernel_param(),
            value_stride.as_kernel_param(),
            grad_out_param,
            adj_batch.as_kernel_param(),
            value_stride.as_kernel_param(),
            grad_true_batch.as_kernel_param(),
            grad_false_batch.as_kernel_param(),
            var_stride.as_kernel_param(),
            batch_size.as_kernel_param(),
            semiring_mode.as_kernel_param(),
            beta.as_kernel_param(),
        ];
        // SAFETY: kernel arguments match `xgcf_semiring_backward_all_levels_batched`.
        unsafe {
            backward_all.clone().launch(
                LaunchConfig {
                    grid_dim: (batch_size, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                &mut params,
            )
        }
        .map_err(|e| {
            XlogError::Kernel(format!(
                "xgcf_semiring_backward_all_levels_batched failed: {}",
                e
            ))
        })?;
        Ok(())
    }

    #[cfg(feature = "host-io")]
    /// Host convenience wrapper evaluating a batch of weight tables on GPU and returning
    /// root values plus VJP gradients scaled by optional per-world cotangents `grad_out`.
    pub fn eval_semiring_and_grads_batched(
        &self,
        provider: &CudaKernelProvider,
        semiring: SemiringKind,
        var_weights_batch: &[&[(f64, f64)]],
        grad_out: Option<&[f64]>,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>)> {
        semiring.validate()?;
        let batch_size = u32::try_from(var_weights_batch.len()).map_err(|_| {
            XlogError::Compilation("GPU XGCF batch_size exceeds u32::MAX".to_string())
        })?;
        if batch_size == 0 {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }
        let var_stride = (self.max_var as usize) + 1;
        let total_vars = (batch_size as usize)
            .checked_mul(var_stride)
            .ok_or_else(|| XlogError::Compilation("GPU XGCF batched var overflow".to_string()))?;
        let total_nodes = (batch_size as usize)
            .checked_mul(self.node_cap as usize)
            .ok_or_else(|| XlogError::Compilation("GPU XGCF batched node overflow".to_string()))?;

        let mut host_t = vec![0.0_f64; total_vars];
        let mut host_f = vec![0.0_f64; total_vars];
        for (q, weights) in var_weights_batch.iter().enumerate() {
            if weights.len() < var_stride {
                return Err(XlogError::Compilation(format!(
                    "GPU XGCF batched row {q} expects len >= {var_stride}, got {}",
                    weights.len()
                )));
            }
            let base = q * var_stride;
            for (v, &(wt, wf)) in weights.iter().take(var_stride).enumerate() {
                let (wt, wf) = validate_circuit_log_weight_pair((wt, wf))?;
                host_t[base + v] = wt;
                host_f[base + v] = wf;
            }
        }

        let memory = provider.memory();
        let mut dev_t = memory.alloc::<f64>(total_vars)?;
        let mut dev_f = memory.alloc::<f64>(total_vars)?;
        let device = provider.device().inner();
        device
            .htod_sync_copy_into(&host_t, &mut dev_t)
            .map_err(|e| XlogError::Kernel(format!("Failed to upload batched var_true: {}", e)))?;
        device
            .htod_sync_copy_into(&host_f, &mut dev_f)
            .map_err(|e| XlogError::Kernel(format!("Failed to upload batched var_false: {}", e)))?;

        let dev_grad_out = if let Some(cotangents) = grad_out {
            if cotangents.len() != batch_size as usize {
                return Err(XlogError::Compilation(format!(
                    "GPU XGCF batched grad_out len {} != batch_size {}",
                    cotangents.len(),
                    batch_size
                )));
            }
            let mut buf = memory.alloc::<f64>(batch_size as usize)?;
            device
                .htod_sync_copy_into(cotangents, &mut buf)
                .map_err(|e| {
                    XlogError::Kernel(format!("Failed to upload batched grad_out: {}", e))
                })?;
            Some(buf)
        } else {
            None
        };

        let mut dev_vals = memory.alloc::<f64>(total_nodes)?;
        let mut dev_adj = memory.alloc::<f64>(total_nodes)?;
        let mut dev_roots = memory.alloc::<f64>(batch_size as usize)?;
        let mut dev_gt = memory.alloc::<f64>(total_vars)?;
        let mut dev_gf = memory.alloc::<f64>(total_vars)?;

        self.eval_semiring_grads_batched_device(
            provider,
            semiring,
            &dev_t,
            &dev_f,
            dev_grad_out.as_ref(),
            &mut dev_vals,
            &mut dev_adj,
            &mut dev_roots,
            &mut dev_gt,
            &mut dev_gf,
            batch_size,
        )?;

        let mut host_roots = vec![0.0_f64; batch_size as usize];
        let mut host_gt = vec![0.0_f64; total_vars];
        let mut host_gf = vec![0.0_f64; total_vars];
        device
            .dtoh_sync_copy_into(&dev_roots, &mut host_roots)
            .map_err(|e| XlogError::Kernel(format!("Failed to download batched roots: {}", e)))?;
        device
            .dtoh_sync_copy_into(&dev_gt, &mut host_gt)
            .map_err(|e| {
                XlogError::Kernel(format!("Failed to download batched grad_true: {}", e))
            })?;
        device
            .dtoh_sync_copy_into(&dev_gf, &mut host_gf)
            .map_err(|e| {
                XlogError::Kernel(format!("Failed to download batched grad_false: {}", e))
            })?;

        for r in &mut host_roots {
            *r = validate_circuit_value(*r)?;
        }
        validate_circuit_gradient_values(&host_gt, &host_gf)?;

        let gts = host_gt
            .chunks_exact(var_stride)
            .map(|row| row.to_vec())
            .collect();
        let gfs = host_gf
            .chunks_exact(var_stride)
            .map(|row| row.to_vec())
            .collect();
        Ok((host_roots, gts, gfs))
    }
}

/// Returns the single declared cumulative mutation budget shared by the complete
/// context roster. Every image carries the same ceiling for a possible target;
/// those ceilings are not independent per-context allowances.
pub(crate) fn semantic_cumulative_mutation_capacity(
    programs: &[std::sync::Arc<crate::SemanticProgramAdmission>],
) -> Result<u32> {
    let first = programs
        .first()
        .ok_or_else(|| XlogError::Compilation("shared semantic source roster is empty".into()))?
        .image
        .mutation_capacity;
    if programs
        .iter()
        .any(|program| program.image.mutation_capacity != first)
    {
        return Err(XlogError::Compilation(
            "shared semantic images require one declared cumulative mutation capacity".into(),
        ));
    }
    Ok(first)
}

/// Computes the shared bounded resident workspace from the complete authored
/// program family without CUDA allocation or evaluation.
///
/// Initial roots and syntax occur once. The single cumulative edit allowance
/// reserves a shared append arena; untouched roots and retired versions retain
/// persistent references to existing nodes. Exact APPLY remains bounded by that
/// arena and the original native work/memory budget. An actual capacity
/// exhaustion cannot become a completed value or a different representation.
pub fn semantic_measure_capacity_requirements(
    programs: &[std::sync::Arc<crate::SemanticProgramAdmission>],
    event_nodes: &[xlog_ir::semantic_world::SemanticEventNode],
    measure_factors: &[xlog_ir::semantic_world::SemanticMeasureFactor],
) -> Result<xlog_ir::semantic_world::SemanticMeasureCapacities> {
    use xlog_ir::semantic_world::{
        SemanticEventNode, SemanticMeasureCapacities, SemanticMeasureFactor,
    };
    let overflow = || {
        XlogError::Compilation("shared semantic workspace exceeds the native index domain".into())
    };
    let add = |left: u64, right: u64| left.checked_add(right).ok_or_else(overflow);
    let mul = |left: u64, right: u64| left.checked_mul(right).ok_or_else(overflow);
    let mutations = u64::from(semantic_cumulative_mutation_capacity(programs)?);
    let base_variables = measure_factors
        .iter()
        .filter_map(|factor| match factor {
            SemanticMeasureFactor::Bernoulli { variable, .. } => Some(u64::from(*variable)),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    // A potential is represented by a selector constrained to its authored
    // event, weighted (potential, 1) in the same joint measure.
    let selectors = measure_factors
        .iter()
        .filter(|factor| matches!(factor, SemanticMeasureFactor::EventWeight { .. }))
        .count() as u64;
    let mut initial_rule_cells = 0u64;
    let mut roots = programs.len() as u64;
    let mut syntax_nodes = 0u64;
    let mut body_dependencies = 0u64;
    let mut largest_leaf_events = 0u64;
    for program in programs {
        program
            .validate()
            .map_err(|detail| XlogError::Compilation(detail.into()))?;
        let facts = program
            .fact_capacity()
            .map_err(|detail| XlogError::Compilation(detail.into()))? as u64;
        initial_rule_cells = add(initial_rule_cells, program.initial_rules.len() as u64)?;
        roots = add(
            roots,
            add(mul(facts, 2)?, mul(program.queries.len() as u64, 4)?)?,
        )?;
        syntax_nodes = add(
            syntax_nodes,
            program
                .image
                .nodes
                .iter()
                .filter(|node| !matches!(node, crate::SemanticProgramNode::Unused))
                .count() as u64,
        )?;
        for rule in &program.initial_rules {
            body_dependencies = add(body_dependencies, u64::from(rule.body_count))?;
        }
        for leaf in &program.image.leaves {
            if let crate::SemanticProgramLeaf::Evidence(events) = leaf {
                largest_leaf_events = largest_leaf_events.max(events.len() as u64);
            }
        }
    }
    let coefficient_cells = add(initial_rule_cells, mutations)?;
    let variables = add(add(base_variables, selectors)?, coefficient_cells)?;
    // The source grammar has at most three body atoms. Each signed rule effect
    // owns its body/gate/head references; evidence effects retain their complete
    // declared event vector. These are shared edit records, not root copies.
    let rule_effect_roots = mul(2, 3 + 2)?;
    let edit_roots = add(rule_effect_roots, mul(largest_leaf_events, 2)?)?;
    let append_nodes = mul(mutations, edit_roots)?;
    let initial_nodes = add(add(event_nodes.len() as u64, roots)?, syntax_nodes)?;
    // Both polarities of base variables and potential selectors participate in
    // authored complements, assignment restrictions and conditional guards.
    // The assignment's conjunction prefixes also live in this same arena.
    let literal_nodes = add(
        mul(add(add(base_variables, initial_rule_cells)?, selectors)?, 2)?,
        mul(base_variables, 2)?,
    )?;
    let nodes = add(add(initial_nodes, literal_nodes)?, append_nodes)?.max(2);
    let unique_slots = add(mul(nodes, 2)?, 1)?
        .checked_next_power_of_two()
        .ok_or_else(overflow)?;
    let event_edges = event_nodes.iter().try_fold(0u64, |count, node| {
        add(
            count,
            match node {
                SemanticEventNode::And(children) | SemanticEventNode::Or(children) => {
                    children.len() as u64
                }
                SemanticEventNode::Not(_) => 1,
                _ => 0,
            },
        )
    })?;
    let edges = add(event_edges, mul(nodes, 2)?)?;
    let dependencies = add(
        add(edges, mul(roots, 2)?)?,
        add(
            body_dependencies,
            mul(mutations, add(3, largest_leaf_events)?)?,
        )?,
    )?;
    // One depth-first APPLY traversal plus the affected-node queue. The fixed
    // order includes the full shared coefficient reserve and potential selectors.
    let frontier_entries = add(nodes, mul(add(variables, 1)?, 2)?)?;
    let narrow = |count: u64| u32::try_from(count).map_err(|_| overflow());
    Ok(SemanticMeasureCapacities {
        nodes: narrow(nodes)?,
        edges: narrow(edges)?,
        unique_slots: narrow(unique_slots)?,
        apply_entries: narrow(unique_slots)?,
        dependency_edges: narrow(dependencies)?,
        frontier_entries: narrow(frontier_entries)?,
        particles: 0,
        variables: narrow(variables)?,
    })
}
