//! Executor-owned CUDA storage. All leases keep the original allocation and its access history.

use super::*;
use crate::memory::GpuMemoryManager;
use cudarc::driver::DeviceRepr;
use std::collections::HashMap;

#[derive(Default)]
pub(super) struct TensorWorkspace {
    buffers: HashMap<usize, Vec<TrackedCudaSlice<u8>>>,
    gather_indices: HashMap<Box<[usize]>, TrackedCudaSlice<u32>>,
}

impl TensorWorkspace {
    /// Reclaim scratch first so resident column indices survive a temporary increase in shape.
    fn release_idle(&mut self, shortage: u64) -> bool {
        fn keep<T: DeviceRepr>(buffer: &TrackedCudaSlice<T>, needed: &mut u64) -> bool {
            if *needed == 0 || !buffer.is_sole_storage_view() {
                return true;
            }
            // The memory manager checked and charged this byte extent at allocation.
            *needed = needed.saturating_sub((buffer.len() * std::mem::size_of::<T>()) as u64);
            false
        }

        let mut needed = shortage;
        self.buffers.retain(|_, buffers| {
            buffers.retain(|buffer| keep(buffer, &mut needed));
            !buffers.is_empty()
        });
        self.gather_indices
            .retain(|_, buffer| keep(buffer, &mut needed));
        needed < shortage
    }

    fn allocate<T: DeviceRepr>(
        &mut self,
        memory: &Arc<GpuMemoryManager>,
        len: usize,
    ) -> Result<TrackedCudaSlice<T>> {
        // The manager and the shared runtime can impose different budgets. Each
        // retry removes at least one resident allocation under the workspace lock.
        loop {
            match memory.alloc(len) {
                Err(XlogError::ResourceExhausted {
                    estimated_bytes,
                    budget_bytes,
                    ..
                }) if self.release_idle(estimated_bytes.saturating_sub(budget_bytes)) => continue,
                result => return result,
            }
        }
    }

    fn buffer<T: DeviceRepr>(
        &mut self,
        memory: &Arc<GpuMemoryManager>,
        len: usize,
    ) -> Result<TrackedCudaSlice<T>> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| failure("workspace byte extent overflow"))?;
        if let Some(storage) = self
            .buffers
            .get(&bytes)
            .and_then(|buffers| buffers.iter().find(|buffer| buffer.is_sole_storage_view()))
        {
            // Owning views pin the slot through tensor clones, DLPack exports and
            // captured launches. The mutex serializes slot selection and acquisition.
            return storage.try_owned_subslice(0..bytes).ok_or_else(|| {
                failure("workspace allocation cannot represent the requested elements")
            });
        }
        let buffer = self.allocate::<T>(memory, len)?;
        self.buffers
            .entry(bytes)
            .or_default()
            .push(buffer.retain().into_bytes());
        Ok(buffer)
    }
}

impl TensorExecutor {
    pub(super) fn workspace_buffer<T: DeviceRepr>(
        &self,
        len: usize,
    ) -> Result<TrackedCudaSlice<T>> {
        self.workspace
            .lock()
            .map_err(failure)?
            .buffer(self.provider.memory(), len)
    }

    pub(super) fn gather_indices(&self, columns: &[usize]) -> Result<TrackedCudaSlice<u32>> {
        let mut workspace = self.workspace.lock().map_err(failure)?;
        if let Some(indices) = workspace.gather_indices.get(columns) {
            return Ok(indices.retain());
        }
        let values = columns
            .iter()
            .map(|&column| u32::try_from(column).map_err(failure))
            .collect::<Result<Vec<_>>>()?;
        let mut indices = workspace.allocate(self.provider.memory(), values.len())?;
        self.provider
            .htod_sync_copy_into_tracked(&values, &mut indices)?;
        workspace
            .gather_indices
            .insert(columns.into(), indices.retain());
        Ok(indices)
    }
}
