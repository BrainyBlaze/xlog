//! Verified compact SafeTensors delta snapshots for Qwen4 MoE adapted weights and FP32 AdamW state.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

use safetensors::tensor::{Dtype, TensorView};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use xlog_core::{Result, XlogError};

use crate::tensor_archive::TensorArchive;

use super::config::PleStorageMode;

pub(crate) const QWEN4_DELTA_META_KEY: &str = "xlog_qwen4_delta_v1";

fn invalid(msg: impl Into<String>) -> XlogError {
    XlogError::Compilation(msg.into())
}

fn io_error(error: std::io::Error) -> XlogError {
    invalid(format!("qwen4 delta snapshot I/O: {error}"))
}

fn hex_encode(bytes: &[u8; 32]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn hex_decode_32(hex: &str) -> Result<[u8; 32]> {
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(invalid(
            "delta snapshot base_checkpoint_identity must be 64 hex chars",
        ));
    }
    let mut out = [0u8; 32];
    for (idx, slot) in out.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&hex[idx * 2..idx * 2 + 2], 16)
            .map_err(|_| invalid("invalid hex in base_checkpoint_identity"))?;
    }
    Ok(out)
}

/// Durable metadata describing one Qwen4 MoE delta snapshot.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen4DeltaMetadata {
    /// Hex SHA-256 identity of the base Qwen4 checkpoint verified on load.
    pub base_checkpoint_identity: String,
    /// Canonical filesystem path of the base checkpoint directory (overrideable on restore).
    pub base_checkpoint_dir: String,
    /// PLE shard placement mode (`"host_pinned"` or `"device"`).
    pub ple_storage: String,
    /// Context length configured when the snapshot was created.
    pub max_context: usize,
    /// Total completed native optimizer updates.
    pub completed_updates: u64,
    /// Adapted top-layer index, if `fork_trainable` was active.
    pub trainable_layer: Option<usize>,
    /// Canonical SafeTensors parameter name adapted by this snapshot.
    pub trainable_param_name: Option<String>,
    /// Matrix shape `[rows, cols]` of the adapted parameter.
    pub trainable_shape: Option<[usize; 2]>,
    /// Optimizer step counter stored for the adapted parameter.
    pub optimizer_step: u64,
}

impl Qwen4DeltaMetadata {
    pub fn parsed_base_identity(&self) -> Result<[u8; 32]> {
        hex_decode_32(&self.base_checkpoint_identity)
    }

    pub fn parsed_ple_storage(&self) -> Result<PleStorageMode> {
        PleStorageMode::parse(&self.ple_storage)
    }
}

/// Raw byte payload of one adapted top-block parameter and its FP32 AdamW state.
pub struct Qwen4DeltaParamBytes {
    pub rows: usize,
    pub cols: usize,
    pub weight_bf16: Vec<u8>,
    pub master_f32: Vec<u8>,
    pub first_f32: Vec<u8>,
    pub second_f32: Vec<u8>,
}

/// Verified delta snapshot payload read from disk after SHA-256 validation.
pub struct VerifiedQwen4Delta {
    pub metadata: Qwen4DeltaMetadata,
    pub application_state: Vec<u8>,
    pub param: Option<Qwen4DeltaParamBytes>,
}

/// Inspect a SafeTensors snapshot header to check whether it is a Qwen4 delta snapshot.
pub fn is_qwen4_delta_snapshot(path: &Path) -> Result<bool> {
    let archive = TensorArchive::open(path)?;
    Ok(archive
        .metadata
        .metadata()
        .as_ref()
        .is_some_and(|m| m.contains_key(QWEN4_DELTA_META_KEY)))
}

/// Write a compact, self-verifying Qwen4 delta SafeTensors snapshot without overwriting `path`.
/// Returns the exact SHA-256 digest of the written file bytes.
pub fn write_delta_snapshot(
    path: &Path,
    base_checkpoint_identity: [u8; 32],
    base_checkpoint_dir: &Path,
    ple_storage: PleStorageMode,
    max_context: usize,
    completed_updates: u64,
    trainable_info: Option<(usize, String, u64)>,
    param: Option<&Qwen4DeltaParamBytes>,
    application_state: &[u8],
) -> Result<[u8; 32]> {
    if path.exists() {
        return Err(invalid(format!(
            "refusing to overwrite existing snapshot path {}",
            path.display()
        )));
    }
    let (trainable_layer, trainable_param_name, optimizer_step, trainable_shape) =
        match (trainable_info, param) {
            (Some((layer, name, step)), Some(p)) => {
                let bf16_expected = p.rows * p.cols * 2;
                let f32_expected = p.rows * p.cols * 4;
                if p.weight_bf16.len() != bf16_expected
                    || p.master_f32.len() != f32_expected
                    || p.first_f32.len() != f32_expected
                    || p.second_f32.len() != f32_expected
                {
                    return Err(invalid("delta snapshot parameter byte length mismatch"));
                }
                (Some(layer), Some(name), step, Some([p.rows, p.cols]))
            }
            (None, None) => (None, None, 0, None),
            _ => {
                return Err(invalid(
                    "delta snapshot trainable metadata and byte payload must agree",
                ))
            }
        };

    let meta = Qwen4DeltaMetadata {
        base_checkpoint_identity: hex_encode(&base_checkpoint_identity),
        base_checkpoint_dir: base_checkpoint_dir.to_string_lossy().into_owned(),
        ple_storage: ple_storage.as_str().to_string(),
        max_context,
        completed_updates,
        trainable_layer,
        trainable_param_name,
        trainable_shape,
        optimizer_step,
    };
    let meta_json =
        serde_json::to_string(&meta).map_err(|e| invalid(format!("delta metadata json: {e}")))?;
    let mut meta_map = HashMap::new();
    meta_map.insert(QWEN4_DELTA_META_KEY.to_string(), meta_json);

    let mut views: BTreeMap<&str, TensorView<'_>> = BTreeMap::new();
    views.insert(
        "xlog.application_state",
        TensorView::new(Dtype::U8, vec![application_state.len()], application_state)
            .map_err(|e| invalid(format!("safetensors view error: {e}")))?,
    );
    if let Some(p) = param {
        let shape = vec![p.rows, p.cols];
        views.insert(
            "delta.weight.bf16",
            TensorView::new(Dtype::BF16, shape.clone(), &p.weight_bf16)
                .map_err(|e| invalid(format!("safetensors view error: {e}")))?,
        );
        views.insert(
            "opt.master.f32",
            TensorView::new(Dtype::F32, shape.clone(), &p.master_f32)
                .map_err(|e| invalid(format!("safetensors view error: {e}")))?,
        );
        views.insert(
            "opt.first.f32",
            TensorView::new(Dtype::F32, shape.clone(), &p.first_f32)
                .map_err(|e| invalid(format!("safetensors view error: {e}")))?,
        );
        views.insert(
            "opt.second.f32",
            TensorView::new(Dtype::F32, shape, &p.second_f32)
                .map_err(|e| invalid(format!("safetensors view error: {e}")))?,
        );
    }

    let serialized = safetensors::tensor::serialize(&views, Some(meta_map))
        .map_err(|e| invalid(format!("safetensors serialize error: {e}")))?;
    let digest: [u8; 32] = Sha256::digest(&serialized).into();

    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(path).map_err(io_error)?;
    file.write_all(&serialized).map_err(io_error)?;
    file.sync_all().map_err(io_error)?;
    Ok(digest)
}

/// Read and verify a Qwen4 delta snapshot against its full-file SHA-256 `expected_identity`.
pub fn read_verified_delta_snapshot(
    path: &Path,
    expected_identity: [u8; 32],
) -> Result<VerifiedQwen4Delta> {
    let bytes = fs::read(path).map_err(io_error)?;
    let actual_identity: [u8; 32] = Sha256::digest(&bytes).into();
    if actual_identity != expected_identity {
        return Err(invalid(
            "delta snapshot SHA256 digest does not match expected snapshot_identity",
        ));
    }

    let mut archive = TensorArchive::open(path)?;
    let meta_str = archive
        .metadata
        .metadata()
        .as_ref()
        .and_then(|m| m.get(QWEN4_DELTA_META_KEY))
        .ok_or_else(|| invalid("missing xlog_qwen4_delta_v1 metadata in snapshot"))?
        .clone();
    let metadata: Qwen4DeltaMetadata = serde_json::from_str(&meta_str)
        .map_err(|e| invalid(format!("corrupt delta snapshot metadata: {e}")))?;
    let _ = metadata.parsed_base_identity()?;
    let _ = metadata.parsed_ple_storage()?;

    let read_exact = |arch: &mut TensorArchive,
                      name: &str,
                      expected_dtype: Dtype,
                      expected_shape: Option<&[usize]>|
     -> Result<Vec<u8>> {
        let info = arch
            .metadata
            .info(name)
            .ok_or_else(|| invalid(format!("delta snapshot missing tensor {name:?}")))?;
        if info.dtype != expected_dtype {
            return Err(invalid(format!(
                "delta snapshot tensor {name:?} has dtype {:?}, expected {expected_dtype:?}",
                info.dtype
            )));
        }
        if let Some(exp) = expected_shape {
            if info.shape.as_slice() != exp {
                return Err(invalid(format!(
                    "delta snapshot tensor {name:?} has shape {:?}, expected {exp:?}",
                    info.shape
                )));
            }
        }
        let len = info.data_offsets.1 - info.data_offsets.0;
        let mut out = vec![0u8; len];
        arch.read_tensor(name, |offset, chunk| {
            out[offset..offset + chunk.len()].copy_from_slice(chunk);
            Ok(())
        })?;
        Ok(out)
    };

    let application_state = read_exact(&mut archive, "xlog.application_state", Dtype::U8, None)?;

    let param = if let Some([rows, cols]) = metadata.trainable_shape {
        if metadata.trainable_layer.is_none() || metadata.trainable_param_name.is_none() {
            return Err(invalid("delta snapshot trainable metadata is incomplete"));
        }
        let shape = [rows, cols];
        Some(Qwen4DeltaParamBytes {
            rows,
            cols,
            weight_bf16: read_exact(&mut archive, "delta.weight.bf16", Dtype::BF16, Some(&shape))?,
            master_f32: read_exact(&mut archive, "opt.master.f32", Dtype::F32, Some(&shape))?,
            first_f32: read_exact(&mut archive, "opt.first.f32", Dtype::F32, Some(&shape))?,
            second_f32: read_exact(&mut archive, "opt.second.f32", Dtype::F32, Some(&shape))?,
        })
    } else {
        None
    };

    Ok(VerifiedQwen4Delta {
        metadata,
        application_state,
        param,
    })
}
