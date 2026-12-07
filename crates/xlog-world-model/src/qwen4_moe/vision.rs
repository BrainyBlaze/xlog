//! Native BF16 27-layer ViT, PatchMerger, bilinear pos_embed interpolation, and 3D M-RoPE
//! layout helpers matching `Qwen4MoeVisionModel` and `Qwen4MoeModel.get_rope_index`.

use xlog_core::{Result, XlogError};
use xlog_cuda::tensor::{NativeTensor, TensorExecutor};
use xlog_cuda::DlpackManagedTensor;

use super::config::Qwen4VisionConfig;
use super::loader::Qwen4VisionWeights;

fn invalid(msg: impl Into<String>) -> XlogError {
    XlogError::Compilation(msg.into())
}

/// Caller-supplied patchified pixel values (`[N_patches, C * T * P * P]`) for vision encoding.
pub enum Qwen4PixelValues<'a> {
    /// Host row-major FP32 values of length `N_patches * patch_input_dim`.
    HostF32(&'a [f32]),
    /// Device-resident contiguous 2D CUDA DLPack tensor (`BF16` or `FP32`).
    Dlpack(&'a DlpackManagedTensor),
}

/// Validate `grid_thw` entries against `spatial_merge_size` and return
/// `(total_patches, total_merged_tokens)`.
pub fn validate_grid_thw(
    grid_thw: &[[usize; 3]],
    spatial_merge_size: usize,
) -> Result<(usize, usize)> {
    if grid_thw.is_empty() {
        return Err(invalid(
            "grid_thw must contain at least one image/video entry",
        ));
    }
    let merge2 = spatial_merge_size
        .checked_mul(spatial_merge_size)
        .filter(|&v| v > 0)
        .ok_or_else(|| invalid("invalid spatial_merge_size"))?;
    let mut total_patches = 0usize;
    let mut total_merged = 0usize;
    for (idx, &[t, h, w]) in grid_thw.iter().enumerate() {
        if t == 0 || h == 0 || w == 0 {
            return Err(invalid(format!(
                "grid_thw[{idx}] = [{t}, {h}, {w}] must have strictly positive dimensions"
            )));
        }
        if h % spatial_merge_size != 0 || w % spatial_merge_size != 0 {
            return Err(invalid(format!(
                "grid_thw[{idx}] spatial dims ({h}, {w}) must be divisible by spatial_merge_size {spatial_merge_size}"
            )));
        }
        let patches = t
            .checked_mul(h)
            .and_then(|v| v.checked_mul(w))
            .ok_or_else(|| invalid("grid_thw patch count overflow"))?;
        total_patches = total_patches
            .checked_add(patches)
            .ok_or_else(|| invalid("total vision patch count overflow"))?;
        total_merged = total_merged
            .checked_add(patches / merge2)
            .ok_or_else(|| invalid("total merged vision token count overflow"))?;
    }
    Ok((total_patches, total_merged))
}

fn bilinear_axis_taps(index: usize, size: usize, side: usize) -> ([usize; 2], [f32; 2]) {
    let denom = size.saturating_sub(1).max(1) as f32;
    let src = (index as f32) * ((side - 1) as f32) / denom;
    let floor_f = src.floor();
    let floor_i = floor_f as isize;
    let max_idx = (side - 1) as isize;
    let t0 = floor_i.clamp(0, max_idx) as usize;
    let t1 = (floor_i + 1).clamp(0, max_idx) as usize;
    let d0 = (src - floor_f).abs();
    let d1 = (src - floor_f - 1.0).abs();
    let w0 = (1.0 - d0).max(0.0);
    let w1 = (1.0 - d1).max(0.0);
    ([t0, t1], [w0, w1])
}

/// Compute 4-tap bilinear interpolation `(indices, weights)` matching
/// `vision_utils.get_vision_interpolation_indices_and_weights(..., mode="bilinear", align_corners=True)`.
///
/// Patches are emitted in `spatial_merge_size x spatial_merge_size` block-major order.
pub fn compute_vision_bilinear_interp(
    grid_thw: &[[usize; 3]],
    num_grid_per_side: usize,
    spatial_merge_size: usize,
) -> Result<(Vec<u32>, Vec<f32>)> {
    let (total_patches, _) = validate_grid_thw(grid_thw, spatial_merge_size)?;
    let mut indices = Vec::with_capacity(total_patches * 4);
    let mut weights = Vec::with_capacity(total_patches * 4);
    let merge = spatial_merge_size;
    let side = num_grid_per_side;

    for &[t, h, w] in grid_thw {
        let blocks_h = h / merge;
        let blocks_w = w / merge;
        for _frame in 0..t {
            for br in 0..blocks_h {
                for bc in 0..blocks_w {
                    for ir in 0..merge {
                        let row = br * merge + ir;
                        let (ht, hw) = bilinear_axis_taps(row, h, side);
                        for ic in 0..merge {
                            let col = bc * merge + ic;
                            let (wt, ww) = bilinear_axis_taps(col, w, side);
                            for hi in 0..2 {
                                for wi in 0..2 {
                                    indices.push((ht[hi] * side + wt[wi]) as u32);
                                    weights.push(hw[hi] * ww[wi]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((indices, weights))
}

/// Compute block-major 2D vision patch positions `[total_patches * 2]` (`(h, w)` per patch),
/// matching `vision_utils.get_vision_position_ids(grid_thw, spatial_merge_size)`.
pub fn compute_vision_position_ids(
    grid_thw: &[[usize; 3]],
    spatial_merge_size: usize,
) -> Result<Vec<i32>> {
    let (total_patches, _) = validate_grid_thw(grid_thw, spatial_merge_size)?;
    let mut pos = Vec::with_capacity(total_patches * 2);
    let merge = spatial_merge_size;
    for &[t, h, w] in grid_thw {
        let blocks_h = h / merge;
        let blocks_w = w / merge;
        for _frame in 0..t {
            for br in 0..blocks_h {
                for bc in 0..blocks_w {
                    for ir in 0..merge {
                        let row = (br * merge + ir) as i32;
                        for ic in 0..merge {
                            let col = (bc * merge + ic) as i32;
                            pos.push(row);
                            pos.push(col);
                        }
                    }
                }
            }
        }
    }
    Ok(pos)
}

/// Compute per-patch frame attention segment bounds `[total_patches * 2]` (`(seg_start, seg_end)`)
/// matching `vision_utils.get_vision_cu_seqlens(grid_thw, merge_temporal=False)`.
pub fn compute_vision_segment_bounds(
    grid_thw: &[[usize; 3]],
    spatial_merge_size: usize,
) -> Result<Vec<i32>> {
    let (total_patches, _) = validate_grid_thw(grid_thw, spatial_merge_size)?;
    let mut bounds = Vec::with_capacity(total_patches * 2);
    let mut cursor = 0i32;
    for &[t, h, w] in grid_thw {
        let frame_len = (h * w) as i32;
        for _frame in 0..t {
            let start = cursor;
            let end = cursor + frame_len;
            for _ in 0..frame_len {
                bounds.push(start);
                bounds.push(end);
            }
            cursor = end;
        }
    }
    Ok(bounds)
}

/// Compute exact 3D M-RoPE `position_ids` (`[3, seq_len]` flattened row-major `[T, H, W]`),
/// scatter destination indices `vision_dst_positions` (`[total_merged_tokens]`), and
/// `rope_delta = max_pos + 1 - seq_len` for subsequent cached text decoding.
///
/// Matches `Qwen4MoeModel.get_rope_index` bit-for-bit.
///
/// - When `image_token_spans` is `None`, contiguous runs of `image_token_id` in `token_ids` are
///   detected automatically and matched 1-to-1 against `grid_thw`.
/// - When `image_token_spans` is `Some(spans)`, explicit half-open `[start, end)` spans are
///   validated for disjointness, ascending order, bounds, and exact merged-token count parity.
pub fn compute_multimodal_3d_position_ids(
    token_ids: &[u32],
    image_token_id: Option<u32>,
    image_token_spans: Option<&[(usize, usize)]>,
    grid_thw: &[[usize; 3]],
    spatial_merge_size: usize,
) -> Result<(Vec<i32>, Vec<u32>, i32)> {
    let (_, total_merged) = validate_grid_thw(grid_thw, spatial_merge_size)?;
    let seq_len = token_ids.len();
    if seq_len == 0 {
        return Err(invalid("token_ids must be non-empty"));
    }

    let resolved_spans: Vec<(usize, usize)> = if let Some(spans) = image_token_spans {
        spans.to_vec()
    } else {
        let img_tok = image_token_id.ok_or_else(|| {
            invalid("image_token_id is absent from config; pass explicit image_token_spans")
        })?;
        let mut detected = Vec::new();
        let mut i = 0usize;
        while i < seq_len {
            if token_ids[i] == img_tok {
                let start = i;
                while i < seq_len && token_ids[i] == img_tok {
                    i += 1;
                }
                detected.push((start, i));
            } else {
                i += 1;
            }
        }
        detected
    };

    if resolved_spans.len() != grid_thw.len() {
        return Err(invalid(format!(
            "found {} image token spans, expected {} matching grid_thw entries",
            resolved_spans.len(),
            grid_thw.len()
        )));
    }

    let merge = spatial_merge_size;
    let mut prev_end = 0usize;
    for (idx, (&(start, end), &[t, h, w])) in resolved_spans.iter().zip(grid_thw.iter()).enumerate()
    {
        if start < prev_end || start >= end || end > seq_len {
            return Err(invalid(format!(
                "invalid or overlapping image_token_spans[{idx}] = ({start}, {end}) for seq_len {seq_len}"
            )));
        }
        let expected_tokens = t * (h / merge) * (w / merge);
        if end - start != expected_tokens {
            return Err(invalid(format!(
                "image_token_spans[{idx}] length {} differs from merged grid_thw[{idx}] count {expected_tokens}",
                end - start
            )));
        }
        prev_end = end;
    }

    let mut pos_t = vec![0i32; seq_len];
    let mut pos_h = vec![0i32; seq_len];
    let mut pos_w = vec![0i32; seq_len];
    let mut dst_positions = Vec::with_capacity(total_merged);

    let mut tok_cursor = 0usize;
    let mut current_pos = 0i32;
    let mut max_pos = 0i32;

    for (&(span_start, span_end), &[t, h, w]) in resolved_spans.iter().zip(grid_thw.iter()) {
        // Leading text tokens before this image span.
        while tok_cursor < span_start {
            pos_t[tok_cursor] = current_pos;
            pos_h[tok_cursor] = current_pos;
            pos_w[tok_cursor] = current_pos;
            max_pos = max_pos.max(current_pos);
            current_pos += 1;
            tok_cursor += 1;
        }
        // Vision tokens laid out in (llm_t, llm_h, llm_w) meshgrid ij order.
        let llm_t = t;
        let llm_h = h / merge;
        let llm_w = w / merge;
        let mut out_idx = span_start;
        for ti in 0..llm_t {
            for hi in 0..llm_h {
                for wi in 0..llm_w {
                    let pt = current_pos + ti as i32;
                    let ph = current_pos + hi as i32;
                    let pw = current_pos + wi as i32;
                    pos_t[out_idx] = pt;
                    pos_h[out_idx] = ph;
                    pos_w[out_idx] = pw;
                    max_pos = max_pos.max(pt).max(ph).max(pw);
                    dst_positions.push(out_idx as u32);
                    out_idx += 1;
                }
            }
        }
        debug_assert_eq!(out_idx, span_end);
        tok_cursor = span_end;
        current_pos += llm_h.max(llm_w) as i32;
    }

    // Trailing text tokens after the final image span.
    while tok_cursor < seq_len {
        pos_t[tok_cursor] = current_pos;
        pos_h[tok_cursor] = current_pos;
        pos_w[tok_cursor] = current_pos;
        max_pos = max_pos.max(current_pos);
        current_pos += 1;
        tok_cursor += 1;
    }

    let mut pos_ids_3xs = Vec::with_capacity(3 * seq_len);
    pos_ids_3xs.extend_from_slice(&pos_t);
    pos_ids_3xs.extend_from_slice(&pos_h);
    pos_ids_3xs.extend_from_slice(&pos_w);
    let rope_delta = max_pos + 1 - seq_len as i32;
    Ok((pos_ids_3xs, dst_positions, rope_delta))
}

/// Execute the full 27-layer Qwen4 ViT + `PatchMerger` on CUDA, returning
/// `[total_merged_tokens, out_hidden_size]` BF16 vision token embeddings.
pub(crate) fn run_vision_encoder(
    exec: &TensorExecutor,
    cfg: &Qwen4VisionConfig,
    weights: &Qwen4VisionWeights,
    pixel_values: Qwen4PixelValues<'_>,
    grid_thw: &[[usize; 3]],
) -> Result<NativeTensor> {
    let (total_patches, total_merged) = validate_grid_thw(grid_thw, cfg.spatial_merge_size)?;
    let patch_dim = cfg.patch_input_dim();
    let pixels_bf16 = match pixel_values {
        Qwen4PixelValues::HostF32(vals) => {
            exec.upload_f32_matrix_as_bf16(total_patches, patch_dim, vals)?
        }
        Qwen4PixelValues::Dlpack(dmt) => {
            exec.import_dlpack_matrix_as_bf16(dmt, total_patches, patch_dim)?
        }
    };

    let (interp_indices, interp_weights) =
        compute_vision_bilinear_interp(grid_thw, cfg.num_grid_per_side, cfg.spatial_merge_size)?;
    let pos_2d_host = compute_vision_position_ids(grid_thw, cfg.spatial_merge_size)?;
    let seg_bounds_host = compute_vision_segment_bounds(grid_thw, cfg.spatial_merge_size)?;
    let pos_2d_dev = exec.upload_i32_slice(&pos_2d_host)?;
    let seg_bounds_dev = exec.upload_i32_slice(&seg_bounds_host)?;

    // PatchEmbed (Conv3d stride==kernel == linear on flattened patches) + bilinear pos_embed.
    let mut hidden = exec.qwen4_linear_bias_bf16(
        &pixels_bf16,
        &weights.patch_embed_weight,
        &weights.patch_embed_bias,
    )?;
    hidden = exec.qwen4_vision_pos_embed_add_bf16(
        &hidden,
        &weights.pos_embed,
        &interp_indices,
        &interp_weights,
    )?;

    let head_dim = cfg.head_dim();
    const VISION_LN_EPS: f32 = 1.0e-6;

    for blk in &weights.blocks {
        let n1 =
            exec.qwen4_layer_norm_bf16(&hidden, &blk.norm1_weight, &blk.norm1_bias, VISION_LN_EPS)?;
        let qkv = exec.qwen4_linear_bias_bf16(&n1, &blk.qkv_weight, &blk.qkv_bias)?;
        let (q, k, v) = exec.qwen4_vision_qkv_rope_bf16(
            &qkv,
            &pos_2d_dev,
            cfg.num_heads,
            head_dim,
            cfg.rope_theta,
        )?;
        let attn =
            exec.qwen4_vision_attention_bf16(&q, &k, &v, &seg_bounds_dev, cfg.num_heads, head_dim)?;
        let attn_proj = exec.qwen4_linear_bias_bf16(&attn, &blk.proj_weight, &blk.proj_bias)?;
        hidden = exec.qwen4_add_bf16(&hidden, &attn_proj)?;

        let n2 =
            exec.qwen4_layer_norm_bf16(&hidden, &blk.norm2_weight, &blk.norm2_bias, VISION_LN_EPS)?;
        let fc1 = exec.qwen4_linear_bias_bf16(&n2, &blk.mlp_fc1_weight, &blk.mlp_fc1_bias)?;
        let act = exec.qwen4_gelu_bf16(&fc1, cfg.approx_gelu_tanh)?;
        let fc2 = exec.qwen4_linear_bias_bf16(&act, &blk.mlp_fc2_weight, &blk.mlp_fc2_bias)?;
        hidden = exec.qwen4_add_bf16(&hidden, &fc2)?;
    }

    // PatchMerger (`use_postshuffle_norm = false`): LayerNorm(1152) -> reshape [N/4, 4608] -> fc1 -> exact GELU -> fc2.
    let normed = exec.qwen4_layer_norm_bf16(
        &hidden,
        &weights.merger.norm_weight,
        &weights.merger.norm_bias,
        VISION_LN_EPS,
    )?;
    let reshaped = normed.reshape(total_merged, cfg.merged_hidden_size())?;
    let merged_fc1 = exec.qwen4_linear_bias_bf16(
        &reshaped,
        &weights.merger.fc1_weight,
        &weights.merger.fc1_bias,
    )?;
    let merged_act = exec.qwen4_gelu_bf16(&merged_fc1, false)?;
    exec.qwen4_linear_bias_bf16(
        &merged_act,
        &weights.merger.fc2_weight,
        &weights.merger.fc2_bias,
    )
}
