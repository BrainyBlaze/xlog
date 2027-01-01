//! Prepared batches of independent assumption searches.

use std::{collections::HashSet, sync::Arc};

use xlog_core::{Result, ScalarType, XlogError};
use xlog_cuda::device_runtime::StreamId;
use xlog_cuda::launch::LaunchRecorder;
use xlog_cuda::memory::TrackedCudaSlice;
use xlog_cuda::CudaBuffer;

use super::{
    read_formula, GpuCdclSolver, GpuCdclWorkspace, GpuCnf, GpuDeviceMus, SatInputs, SatInstance,
};

/// A fixed list of formulas with independent, reusable CDCL search arenas.
/// Each call supplies a new row of assumptions per formula. No formula,
/// metadata or workspace upload is needed to change the hypotheses.
pub struct GpuMusBatch {
    solver: GpuCdclSolver,
    workspace: GpuCdclWorkspace,
    formulas: Vec<Arc<GpuCnf>>,
    first: SatInstance,
    remaining: Option<TrackedCudaSlice<SatInstance>>,
}

fn checked_cells(rows: usize, capacity: u32) -> Result<u32> {
    let count = u32::try_from(rows)
        .ok()
        .filter(|n| (1..=i32::MAX as u32).contains(n))
        .ok_or_else(|| {
            XlogError::Compilation("GPU MUS batch must fit a nonempty CUDA grid".into())
        })?;
    count
        .checked_mul(capacity)
        .ok_or_else(|| XlogError::CapacityExceeded {
            context: "GPU MUS batch input exceeds the device row count".into(),
            required: u64::from(count) * u64::from(capacity),
            limit: u64::from(u32::MAX),
            unit: "literals".into(),
        })
}

impl GpuCdclSolver {
    /// Prepare one row per formula. Repeat an `Arc` to test different hypotheses
    /// on the same immutable CNF. Capacities can differ across formulas.
    /// `capacity` is the maximum number of signed assumptions in each row.
    /// The first formula is passed by value. Additional descriptors are uploaded once.
    pub fn prepare_mus_batch(
        &self,
        formulas: &[Arc<GpuCnf>],
        capacity: u32,
    ) -> Result<GpuMusBatch> {
        let rows = formulas.len();
        let cells = checked_cells(rows, capacity)?;
        let mut descriptors = Vec::with_capacity(rows);
        let mut retained = Vec::new();
        let mut seen = HashSet::new();
        let (mut vars, mut clauses) = (0usize, 0usize);
        for cnf in formulas {
            if seen.insert(Arc::as_ptr(cnf)) {
                cnf.require_provider_memory(&self.provider, "GPU MUS batch")?;
                if cnf.var_cap == 0 {
                    return Err(XlogError::Compilation(
                        "GPU MUS batch requires positive variable capacities".into(),
                    ));
                }
                retained.push(Arc::clone(cnf));
            }
            descriptors.push(SatInstance::new(cnf, capacity, vars, clauses));
            // rows <= i32::MAX and each capacity fits u32 on this 64-bit target.
            vars += cnf.var_cap as usize;
            clauses += cnf.clause_cap as usize;
        }
        let mut workspace = self.allocate_workspace(vars, clauses, rows)?;
        self.prepare_assumption_scratch(&mut workspace, (cells as usize).max(rows))?;
        let remaining = if rows > 1 {
            let mut table = self.provider.memory().alloc(rows - 1)?;
            self.provider
                .htod_launch_metadata_sync_copy_into(&descriptors[1..], &mut table)?;
            Some(table)
        } else {
            None
        };
        Ok(GpuMusBatch {
            solver: GpuCdclSolver::new(self.provider.clone(), self.config),
            workspace,
            formulas: retained,
            first: descriptors[0],
            remaining,
        })
    }
}

impl GpuMusBatch {
    /// Enqueue the batch in one launch. The i32 input is a flat, row-major
    /// array of signed DIMACS literals. The u32 input gives one valid prefix
    /// length per row. Both columns must be full at their device counts.
    /// Padding is ignored. Zero capacity accepts only zero-length rows.
    ///
    /// Each row gets its own conflict budget for the entire minimization.
    /// Zero means unlimited. Check each status before consuming its result.
    pub fn extract_mus_device(
        &mut self,
        literals: &CudaBuffer,
        lengths: &CudaBuffer,
        max_conflicts: u32,
    ) -> Result<GpuDeviceMus> {
        let rows = 1 + self.remaining.as_ref().map_or(0, |t| t.len());
        let (data, cells) = self.solver.assumption_column(literals, ScalarType::I32)?;
        let (counts, count) = self.solver.assumption_column(lengths, ScalarType::U32)?;
        if count as usize != rows || cells != checked_cells(rows, self.first.capacity)? {
            return Err(XlogError::Compilation(format!(
                "GPU MUS batch expects {rows} rows of width {} and {rows} lengths",
                self.first.capacity
            )));
        }
        let output =
            GpuDeviceMus::allocate_rows(&self.solver.provider, rows, self.first.capacity as usize)?;
        let mut rec = LaunchRecorder::new_strict(StreamId::DEFAULT);
        for cnf in &self.formulas {
            read_formula(&mut rec, cnf);
        }
        rec.read_column(data)
            .read_column(counts)
            .read(literals.num_rows_device())
            .read(lengths.num_rows_device());
        let remaining = self.remaining.as_ref().map_or(0, |t| {
            rec.read(t);
            *t.device_ptr()
        });
        let inputs = SatInputs {
            first: self.first,
            remaining,
            assumptions: *data.device_ptr(),
            num_assumptions: *counts.device_ptr(),
            data_rows: *literals.num_rows_device().device_ptr(),
            length_rows: *lengths.num_rows_device().device_ptr(),
        };
        self.solver.submit_assumptions(
            &self.workspace,
            rec,
            inputs,
            self.solver.assumption_limits(true, max_conflicts),
            &output,
        )?;
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn batch_extent_is_checked_before_allocating_device_storage() {
        assert!(checked_cells(0, 0).is_err());
        assert_eq!(checked_cells(7, 0).unwrap(), 0);
        assert!(checked_cells(i32::MAX as usize + 1, 0).is_err());
        assert_eq!(checked_cells(3, u32::MAX / 3).unwrap(), u32::MAX);
        assert!(
            matches!(checked_cells(2, 1<<31),Err(XlogError::CapacityExceeded{required, ..}) if required==1u64<<32)
        );
    }
}
