use std::collections::HashMap;

use xlog_core::{Result, XlogError};
use xlog_cuda::memory::TrackedCudaSlice;
use xlog_cuda::CudaKernelProvider;

use super::GpuCdclSolver;
use crate::Literal;

pub(super) fn validate_assumptions(
    assumptions: &[Literal],
    num_vars: u32,
    device_vars: u32,
    var_cap: u32,
) -> Result<()> {
    if num_vars == 0 || num_vars > i32::MAX as u32 || num_vars > var_cap || num_vars != device_vars
    {
        return Err(XlogError::Compilation(format!(
            "invalid assumption variable count {num_vars} for GPU CNF with {device_vars} variables and capacity {var_cap}"
        )));
    }
    if let Some(lit) = assumptions.iter().find(|lit| lit.var >= num_vars) {
        return Err(XlogError::Compilation(format!(
            "assumption variable {} out of range for num_vars={num_vars}",
            lit.var
        )));
    }
    Ok(())
}

/// Device storage shared by successive assumption solves on the same workspace.
/// The kernel reads only the input prefix and initializes the output length on every launch.
pub(super) struct AssumptionBuffers {
    pub(super) compile_needed: TrackedCudaSlice<u32>,
    pub(super) count: TrackedCudaSlice<u32>,
    pub(super) input: TrackedCudaSlice<i32>,
    pub(super) core: TrackedCudaSlice<i32>,
    pub(super) core_len: TrackedCudaSlice<u32>,
}

impl AssumptionBuffers {
    pub(super) fn prepare<'a>(
        storage: &'a mut Option<Self>,
        solver: &GpuCdclSolver,
        literals: &[i32],
    ) -> Result<&'a Self> {
        let count = u32::try_from(literals.len()).map_err(|_| XlogError::CapacityExceeded {
            context: "GPU CDCL assumption count exceeded u32".into(),
            required: literals.len() as u64,
            limit: u64::from(u32::MAX),
            unit: "assumptions".into(),
        })?;
        let capacity = literals.len().max(1);
        let provider = &solver.provider;
        if storage.as_ref().is_none_or(|b| b.input.len() < capacity) {
            // Release scratch before growth so a replacement fits the same memory budget.
            *storage = None;
            *storage = Some(Self {
                compile_needed: solver.alloc_u32_scalar(1)?,
                count: provider.memory().alloc(1)?,
                input: provider.memory().alloc(capacity)?,
                core: provider.memory().alloc(capacity)?,
                core_len: provider.memory().alloc(1)?,
            });
        }
        let buffers = storage
            .as_mut()
            .expect("assumption buffers allocated above");
        provider.htod_launch_metadata_sync_copy_into(&[count], &mut buffers.count)?;
        if !literals.is_empty() {
            provider.htod_sync_copy_into_tracked(
                literals,
                &mut buffers.input.slice_mut(..literals.len()),
            )?;
        }
        Ok(buffers)
    }

    pub(super) fn read_core(
        &self,
        provider: &CudaKernelProvider,
        signs: HashMap<u32, bool>,
    ) -> Result<Vec<Literal>> {
        let len = provider.dtoh_scalar_untracked(&self.core_len, 0)? as usize;
        if len > signs.len() {
            return Err(XlogError::Kernel(format!(
                "GPU CDCL returned core length {len} exceeding assumption count {}",
                signs.len()
            )));
        }
        if len == 0 {
            return Ok(Vec::new());
        }
        let mut host = vec![0i32; len];
        provider
            .device()
            .inner()
            .dtoh_sync_copy_into_slice(&self.core.slice(..len), &mut host)
            .map_err(|e| XlogError::Kernel(format!("Failed to copy GPU CDCL UNSAT core: {e}")))?;
        decode_core(&host, signs)
    }
}

fn decode_core(host: &[i32], mut signs: HashMap<u32, bool>) -> Result<Vec<Literal>> {
    host.iter()
        .map(|&dimacs| {
            if dimacs == 0 || dimacs == i32::MIN {
                return Err(XlogError::Kernel(format!(
                    "GPU CDCL returned invalid core literal {dimacs}"
                )));
            }
            let lit = Literal::from_dimacs(dimacs);
            if signs.remove(&lit.var) != Some(lit.negated) {
                return Err(XlogError::Kernel(format!(
                    "GPU CDCL returned a repeated or unknown assumption {dimacs}"
                )));
            }
            Ok(lit)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_assumptions_are_checked_before_a_complementary_pair_can_short_circuit() {
        let x = Literal::positive(0);
        let invalid = Literal::positive(1);
        for input in [[x, x.negate(), invalid], [invalid, x, x.negate()]] {
            assert!(matches!(
                validate_assumptions(&input, 1, 1, 1),
                Err(XlogError::Compilation(_))
            ));
        }
        assert!(validate_assumptions(&[x, x, x.negate()], 1, 1, 2).is_ok());
        assert!(validate_assumptions(&[x], 2, 1, 2).is_err());
    }

    #[test]
    fn core_must_be_a_signed_subset_without_duplicates() {
        let signs = HashMap::from([(0, false), (2, true)]);
        assert_eq!(
            decode_core(&[-3, 1], signs.clone()).unwrap(),
            [Literal::negative(2), Literal::positive(0)]
        );
        for invalid in [vec![0], vec![i32::MIN], vec![-1], vec![2], vec![1, 1]] {
            assert!(matches!(
                decode_core(&invalid, signs.clone()),
                Err(XlogError::Kernel(_))
            ));
        }
    }
}
