//! ILP (Inductive Logic Programming) registry for tensor mask management.

use std::collections::{hash_map::Entry, HashMap};
use xlog_core::XlogError;
use xlog_cuda::{CudaBuffer, CudaKernelProvider};

/// Reads the device-side row count through the provider's public metadata API.
pub fn read_device_row_count(
    provider: &CudaKernelProvider,
    buffer: &CudaBuffer,
) -> Result<usize, XlogError> {
    provider.device_row_count(buffer)
}

/// Registry for ILP tensor masks.
pub struct IlpRegistry {
    masks: HashMap<String, IlpMask>,
}

/// A registered ILP mask — Dense (imported via DLPack) or Sparse (candidate entries only).
pub enum IlpMask {
    /// Dense mask with hard and soft weight buffers.
    Dense {
        /// Hard mask (binary on/off).
        hard: CudaBuffer,
        /// Soft mask (continuous weights).
        soft: CudaBuffer,
        /// Number of body relations in the schema.
        schema_size: usize,
    },
    /// Sparse mask listing active (i,j,k) entries on host.
    Sparse {
        /// Active rule entries.
        active_entries: Vec<(u32, u32, u32)>,
        /// Number of body relations in the schema.
        schema_size: usize,
    },
    /// Sparse mask with device-resident active flags.
    SparseDevice {
        /// Candidate (i,j,k) entries in evaluation order.
        candidate_order: Vec<(u32, u32, u32)>,
        /// Device-resident boolean flags per candidate.
        active_flags: CudaBuffer,
        /// Number of currently selected candidates.
        selected_count: usize,
        /// Number of body relations in the schema.
        schema_size: usize,
    },
}

impl IlpMask {
    /// Return the schema size (number of body relations).
    pub fn schema_size(&self) -> usize {
        match self {
            IlpMask::Dense { schema_size, .. } => *schema_size,
            IlpMask::Sparse { schema_size, .. } => *schema_size,
            IlpMask::SparseDevice { schema_size, .. } => *schema_size,
        }
    }
}

/// Tag metadata from TensorMaskedJoin execution.
/// Retains per-entry projected join buffers for batch credit queries.
pub struct IlpTaggedResult {
    /// Per-entry metadata and result buffers.
    pub entries: Vec<IlpTagEntry>,
}

/// Metadata for a single active rule (i,j,k), its result cardinality,
/// and the projected join result buffer (retained for batch credit queries).
pub struct IlpTagEntry {
    /// First body relation index.
    pub i: u32,
    /// Second body relation index.
    pub j: u32,
    /// Head relation index.
    pub k: u32,
    /// Projected rows for one contribution, or distinct rows in the union
    /// when multiple templates contribute this candidate.
    pub num_rows: u32,
    /// The projected join result buffer, retained for batch credit queries.
    pub buffer: Option<CudaBuffer>,
}

/// Credit accumulated during one execution plan. The usual single template
/// keeps its projected buffers and does not need a candidate index.
#[derive(Default)]
pub(crate) struct IlpPlanTags {
    result: Option<IlpTaggedResult>,
    positions: Option<HashMap<(u32, u32, u32), usize>>,
}

impl IlpPlanTags {
    pub(crate) fn record(
        &mut self,
        provider: &CudaKernelProvider,
        incoming: IlpTaggedResult,
    ) -> Result<(), XlogError> {
        let Some(result) = self.result.as_mut().filter(|tags| !tags.entries.is_empty()) else {
            self.result = Some(incoming);
            return Ok(());
        };
        if incoming.entries.is_empty() {
            return Ok(());
        }
        let positions = self.positions.get_or_insert_with(|| {
            result
                .entries
                .iter()
                .enumerate()
                .map(|(slot, tag)| (tag.candidate(), slot))
                .collect()
        });
        for tag in incoming.entries {
            match positions.entry(tag.candidate()) {
                Entry::Vacant(slot) => {
                    slot.insert(result.entries.len());
                    result.entries.push(tag);
                }
                Entry::Occupied(slot) => {
                    result.entries[*slot.get()].merge_projection(provider, tag)?
                }
            }
        }
        Ok(())
    }

    pub(crate) fn finish(self) -> Option<IlpTaggedResult> {
        self.result
    }
}

impl IlpTagEntry {
    fn candidate(&self) -> (u32, u32, u32) {
        (self.i, self.j, self.k)
    }

    // One candidate has one probability. Multiple templates can produce the
    // same fact, which must contribute that probability only once.
    fn merge_projection(
        &mut self,
        provider: &CudaKernelProvider,
        other: Self,
    ) -> Result<(), XlogError> {
        let (Some(left), Some(right)) = (&self.buffer, &other.buffer) else {
            return Err(XlogError::Execution(
                "Missing projected rows for an active rule".into(),
            ));
        };
        let merged = provider.union_gpu(left, right)?;
        self.num_rows = provider.validated_logical_row_count(&merged)? as u32;
        self.buffer = Some(merged);
        Ok(())
    }
}

impl IlpRegistry {
    /// Create an empty ILP registry.
    pub fn new() -> Self {
        Self {
            masks: HashMap::new(),
        }
    }

    /// Clear all registered masks, releasing GPU buffers.
    pub fn clear(&mut self) {
        self.masks.clear();
    }

    /// Register a dense ILP mask (hard + soft weight buffers).
    pub fn insert_mask(
        &mut self,
        name: String,
        hard: CudaBuffer,
        soft: CudaBuffer,
        schema_size: usize,
    ) {
        self.masks.insert(
            name,
            IlpMask::Dense {
                hard,
                soft,
                schema_size,
            },
        );
    }

    /// Insert a mask built from sparse candidate data.
    ///
    /// Performs deterministic top-k ranking (desc soft value, then lower index)
    /// and stores the selected (i,j,k) entries directly — no dense buffer.
    pub fn insert_mask_from_sparse(
        &mut self,
        name: String,
        schema_size: usize,
        active_ijk: &[(u32, u32, u32)],
        active_soft: &[f32],
        budget: usize,
    ) -> Result<(), XlogError> {
        if active_ijk.len() != active_soft.len() {
            return Err(XlogError::Execution(format!(
                "active_ijk length {} != active_soft length {}",
                active_ijk.len(),
                active_soft.len()
            )));
        }

        // Deterministic top-k over positive-probability candidates: descending
        // soft value, then ascending index for ties.
        let mut ranked: Vec<(usize, f32)> = active_soft.iter().copied().enumerate().collect();
        ranked.retain(|(_, soft)| *soft > 0.0);
        ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        ranked.truncate(budget.min(ranked.len()));

        let entries: Vec<(u32, u32, u32)> =
            ranked.iter().map(|&(idx, _)| active_ijk[idx]).collect();

        self.masks.insert(
            name,
            IlpMask::Sparse {
                active_entries: entries,
                schema_size,
            },
        );
        Ok(())
    }

    /// Insert an already-selected sparse mask, preserving caller order exactly.
    pub fn insert_selected_mask(
        &mut self,
        name: String,
        schema_size: usize,
        active_entries: &[(u32, u32, u32)],
    ) {
        self.masks.insert(
            name,
            IlpMask::Sparse {
                active_entries: active_entries.to_vec(),
                schema_size,
            },
        );
    }

    /// Insert a device-resident sparse mask with active flags on GPU.
    pub fn insert_selected_mask_device(
        &mut self,
        name: String,
        schema_size: usize,
        candidate_order: Vec<(u32, u32, u32)>,
        active_flags: CudaBuffer,
        selected_count: usize,
    ) {
        self.masks.insert(
            name,
            IlpMask::SparseDevice {
                candidate_order,
                active_flags,
                selected_count,
                schema_size,
            },
        );
    }

    /// Look up a registered mask by name.
    pub fn get_mask(&self, name: &str) -> Option<&IlpMask> {
        self.masks.get(name)
    }

    /// Dense selection returns rule indices to the host before execution.
    pub fn has_dense_mask(&self) -> bool {
        self.masks
            .values()
            .any(|mask| matches!(mask, IlpMask::Dense { .. }))
    }

    /// Returns true if any registered mask uses the sparse-device representation.
    pub fn has_sparse_device_mask(&self) -> bool {
        self.masks
            .values()
            .any(|mask| matches!(mask, IlpMask::SparseDevice { .. }))
    }
}

impl Default for IlpRegistry {
    fn default() -> Self {
        Self::new()
    }
}
