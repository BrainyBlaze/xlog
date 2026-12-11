//! Dense supervision and normalized inference for two-by-two colour patches.

use super::*;

/// Public side length, including any padding.
pub const GRID_SIDE: usize = 64;
/// Number of public cells in one frame.
pub const GRID_CELLS: usize = GRID_SIDE * GRID_SIDE;
/// Number of colour classes; its value also encodes padding in a public frame.
pub const GRID_COLORS: usize = 16;
/// Spatial patches plus the single global action token.
pub const GRID_TOKENS: usize = 1 + GRID_CELLS / 4;
/// Four change/colour heads and one global progress coordinate.
pub const GRID_READOUT: usize = 4 * (GRID_COLORS + 1) + 1;

/// An observed transition and its per-cell objective weights before batch averaging.
#[derive(Clone, Copy)]
pub struct DenseGridTarget<'a> {
    /// Public frame immediately preceding the action.
    pub current: &'a [u8; GRID_CELLS],
    /// Last frame returned by the played action.
    pub next: &'a [u8; GRID_CELLS],
    /// Observed nonnegative progress for this action.
    pub progress: f32,
    /// Batch-normalized progress weight, zero for an unobserved horizon.
    pub progress_weight: f32,
    /// Weight per changed cell.
    pub changed_weight: f32,
    /// Weight per unchanged cell.
    pub kept_weight: f32,
    /// Binary positive-class weight multiplier. Its log shifts the training logit.
    pub change_loss_scale: f32,
    /// Positive calibrated multiplier on the conditional colour CE loss for changed cells.
    pub color_loss_scale: f32,
    /// Whether the program output appends two signed scalar columns (`expected_value`, `action_q`).
    pub has_signed_value_head: bool,
    /// Optional signed scalar state-value target `V(s)`, finite when `value_weight > 0`.
    pub value: f32,
    /// Batch-normalized weight on the `V(s)` loss, zero when unobserved.
    pub value_weight: f32,
    /// Optional signed scalar action-value target `Q(s, a)`, finite when `q_weight > 0`.
    pub q_value: f32,
    /// Batch-normalized weight on the `Q(s, a)` loss, zero when unobserved.
    pub q_weight: f32,
    /// Smooth Huber transition threshold (`> 0` for Huber, `0.0` for pure MSE).
    pub value_huber_delta: f32,
}

impl TensorExecutor {
    fn grid_stages(&self, logits: &NativeTensor) -> Result<u32> {
        if logits.device != self.provider.device().ordinal()
            || !logits.shape.float32
            || logits.shape.rows != GRID_TOKENS
            || !logits.shape.columns.is_multiple_of(GRID_READOUT)
        {
            return Err(failure("unexpected dense grid readout shape or device"));
        }
        dimension(logits.shape.columns / GRID_READOUT)
    }

    fn upload_grid(&self, cells: &[u8; GRID_CELLS]) -> Result<TrackedCudaSlice<u8>> {
        if cells.iter().any(|&c| c as usize > GRID_COLORS) {
            return Err(failure("grid contains an unknown colour or pad code"));
        }
        let mut buffer = self.workspace_buffer::<u8>(GRID_CELLS)?;
        self.provider
            .htod_sync_copy_into_tracked(cells, &mut buffer)?;
        Ok(buffer)
    }

    /// Final-depth probabilities in raster order, followed by the global progress value.
    pub fn grid_distribution(
        &self,
        logits: &NativeTensor,
        current: &[u8; GRID_CELLS],
    ) -> Result<Vec<f32>> {
        let stages = self.grid_stages(logits)?;
        let current = self.upload_grid(current)?;
        let size = GRID_CELLS * (GRID_COLORS + 1) + 1;
        let output = self.workspace_buffer::<f32>(size)?;
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        recorder
            .read(logits.storage.as_ref())
            .read(&current)
            .write(&output);
        self.launch(
            recorder,
            "tensor_grid_distribution_f32",
            grid((GRID_CELLS + 1).div_ceil(256))?,
            (
                logits.pointer(),
                current.device_ptr_value(),
                output.device_ptr_value(),
                GRID_SIDE as u32,
                stages,
            ),
        )?;
        let mut values = vec![0.0f32; size];
        self.provider
            .dtoh_sync_copy_into_tracked(&output, &mut values)?;
        if values.iter().any(|x| !x.is_finite()) {
            return Err(failure("nonfinite grid distribution"));
        }
        Ok(values)
    }

    pub(super) fn dense_grid_loss(
        &self,
        logits: &NativeTensor,
        target: DenseGridTarget<'_>,
        totals: &DeviceMemoryView<f32>,
    ) -> Result<NativeTensor> {
        let stages = self.grid_stages(logits)?;
        if [
            target.progress,
            target.progress_weight,
            target.changed_weight,
            target.kept_weight,
        ]
        .iter()
        .any(|x| !x.is_finite() || *x < 0.0)
        {
            return Err(failure("invalid dense grid progress or cell weight"));
        }
        let changed_event_weight = target.changed_weight * target.change_loss_scale;
        let changed_color_weight = target.changed_weight * target.color_loss_scale;
        if !target.change_loss_scale.is_finite()
            || target.change_loss_scale <= 0.0
            || !changed_event_weight.is_finite()
            || !target.color_loss_scale.is_finite()
            || target.color_loss_scale <= 0.0
            || !changed_color_weight.is_finite()
        {
            return Err(failure(
                "invalid dense grid change/color loss scale or event weight",
            ));
        }
        let current = self.upload_grid(target.current)?;
        let next = self.upload_grid(target.next)?;
        let seed = self.zeros(logits.shape)?;
        let count = GRID_CELLS + 1;
        let partials = self.workspace_buffer::<f32>(3 * count)?;
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        recorder
            .read(logits.storage.as_ref())
            .read(&current)
            .read(&next)
            .read_write(seed.storage.as_ref())
            .write(&partials);
        self.launch(
            recorder,
            "tensor_dense_grid_loss_f32",
            grid(count.div_ceil(256))?,
            (
                logits.pointer(),
                current.device_ptr_value(),
                next.device_ptr_value(),
                seed.pointer(),
                partials.device_ptr_value(),
                GRID_SIDE as u32,
                stages,
                changed_color_weight,
                target.kept_weight,
                changed_event_weight,
                target.change_loss_scale.ln(),
                target.progress,
                target.progress_weight,
            ),
        )?;
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        recorder.read(&partials).write(totals);
        self.launch(
            recorder,
            "tensor_grid_loss_totals_f32",
            grid(3)?,
            (
                partials.device_ptr_value(),
                *totals.device_ptr(),
                count as u32,
            ),
        )?;
        Ok(seed)
    }

    pub(super) fn dense_grid_scalar_loss(
        &self,
        logits: &NativeTensor,
        seed: &NativeTensor,
        total_loss: &DeviceMemoryView<f32>,
        column: usize,
        target: f32,
        weight: f32,
        huber_delta: f32,
    ) -> Result<()> {
        if logits.device != self.provider.device().ordinal()
            || seed.device != logits.device
            || !logits.shape.float32
            || !seed.shape.float32
            || logits.shape != seed.shape
            || column >= logits.shape.columns
        {
            return Err(failure("unexpected dense grid value head shape or device"));
        }
        if !weight.is_finite() || weight < 0.0 || !huber_delta.is_finite() || huber_delta < 0.0 {
            return Err(failure("invalid dense grid value loss weight or delta"));
        }
        if weight == 0.0 {
            return Ok(());
        }
        if !target.is_finite() {
            return Err(failure("dense grid value target must be finite"));
        }
        let offset = dimension(column)?;
        let mut recorder = LaunchRecorder::new_strict(self.stream);
        recorder
            .read(logits.storage.as_ref())
            .read_write(seed.storage.as_ref())
            .read_write(total_loss);
        self.launch(
            recorder,
            "tensor_scalar_huber_loss_f32",
            grid(1)?,
            (
                logits.pointer(),
                seed.pointer(),
                *total_loss.device_ptr(),
                offset,
                offset,
                target,
                weight,
                huber_delta,
            ),
        )
    }
}
