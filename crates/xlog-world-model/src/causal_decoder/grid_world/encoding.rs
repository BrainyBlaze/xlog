//! Public observations supplied to the registered history encoder and action decoder.

use super::*;
use std::collections::VecDeque;

const CELL_COLORS: usize = GRID_COLORS + 1;
const PATCH_SIDE: usize = 2;
pub(super) const PATCH_CELLS: usize = PATCH_SIDE * PATCH_SIDE;
const PATCHES_PER_SIDE: usize = GRID_SIDE / PATCH_SIDE;
const WINDOW_SIDE: usize = 3;
const HALO_SIDE: usize = PATCH_SIDE + WINDOW_SIDE - 1;
pub(super) const NEIGHBORS: usize = WINDOW_SIDE * WINDOW_SIDE - 1;
const RELATIONS: usize = NEIGHBORS + 2;
const HALO_COLORS: usize = HALO_SIDE * HALO_SIDE * CELL_COLORS;
pub(super) const CELL_FEATURES: usize = WINDOW_SIDE * WINDOW_SIDE * CELL_COLORS + RELATIONS;
pub(super) const INVARIANT_FEATURES: usize = NEIGHBORS + WINDOW_SIDE * WINDOW_SIDE + 2;

const ACTION_TYPES: usize = ACTIONS - 1;
pub(super) const ACTION_MENU_WIDTH: usize = 2 * ACTION_TYPES;
const CLICK_XY_WIDTH: usize = 2;
// Offsets in the click features, starting with the four indicators for the clicked cell.
const CLICK_COLOR: usize = PATCH_CELLS;
const CLICK_DISTANCE: usize = CLICK_COLOR + GRID_COLORS;
const CLICK_RADII: usize = CLICK_DISTANCE + 2;
const INVERSE_DISTANCE: usize = CLICK_RADII + 2;
const MATCH_CLICK: usize = INVERSE_DISTANCE + 1;
const CLICK_WIDTH: usize = MATCH_CLICK + PATCH_CELLS;
const MAX_ACTION_WIDTH: usize = ACTION_MENU_WIDTH + CLICK_XY_WIDTH + CLICK_WIDTH;
pub(super) const LOCAL_CLICK_WIDTH: usize = 4;

pub(super) fn read_f32(word: &[u8]) -> f32 {
    f32::from_le_bytes(word.try_into().expect("one float32 word"))
}

/// Separate the change event from the alternative colour distribution, including for nearly certain keeps.
pub(super) fn factorized_prior(bytes: &[u8], before: usize) -> Result<[f32; GRID_COLORS + 1]> {
    let logs: [f64; GRID_COLORS] =
        std::array::from_fn(|i| f64::from(read_f32(&bytes[i * 4..(i + 1) * 4])));
    if logs.iter().any(|logp| !logp.is_finite()) {
        return Err(invalid("prior_log_probs must be finite on visible cells"));
    }
    let alternatives = || {
        logs.iter()
            .enumerate()
            .filter_map(|(i, &v)| (i != before).then_some(v))
    };
    let largest = alternatives().fold(f64::NEG_INFINITY, f64::max);
    let change = largest
        + alternatives()
            .map(|v| (v - largest).exp())
            .sum::<f64>()
            .ln();
    let keep = logs[before];
    let largest = change.max(keep);
    let normalizer = largest + ((change - largest).exp() + (keep - largest).exp()).ln();
    if normalizer.abs() >= 5e-4 {
        return Err(invalid(
            "prior_log_probs must be normalized on each visible cell",
        ));
    }
    let mut row = [0.0; GRID_COLORS + 1];
    row[0] = (change - keep) as f32;
    for (out, logp) in row[1..].iter_mut().zip(logs) {
        *out = (logp - change) as f32;
    }
    Ok(row)
}

/// Append an unconditioned action token before raster-ordered patch roles.
pub(super) fn upload_action_roles(
    executor: &TensorExecutor,
    width: usize,
    patch_rows: Option<&[u8]>,
) -> Result<NativeTensor> {
    let mut tensor = executor.allocate_tensor(TensorValueShape {
        rows: GRID_TOKENS,
        columns: width,
        float32: true,
    })?;
    let row_bytes = width * size_of::<f32>();
    let zero_bytes = if patch_rows.is_some() {
        row_bytes
    } else {
        GRID_TOKENS * row_bytes
    };
    executor.write_tensor(&mut tensor, 0, &vec![0; zero_bytes])?;
    if let Some(data) = patch_rows {
        executor.write_tensor(&mut tensor, row_bytes, data)?;
    }
    Ok(tensor)
}

/// The encoding is part of the snapshot: it determines both the graph and its input bytes.
#[derive(Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum GridEncoding {
    #[default]
    PackedCells,
    CellNeighborhoods,
    LocalCellReadout,
    LocalNeighborReadout,
    LocalSupervisedNeighborReadout,
    SharedCellHead,
}

impl GridEncoding {
    pub(super) fn is_packed(&self) -> bool {
        *self == Self::PackedCells
    }

    pub(super) fn has_local_readout(self) -> bool {
        matches!(
            self,
            Self::LocalCellReadout
                | Self::LocalNeighborReadout
                | Self::LocalSupervisedNeighborReadout
                | Self::SharedCellHead
        )
    }

    fn click_start(self) -> usize {
        match self {
            Self::SharedCellHead => ACTION_MENU_WIDTH,
            _ => ACTION_MENU_WIDTH + CLICK_XY_WIDTH,
        }
    }

    pub(super) fn cell_click_features(self, sub: usize) -> [usize; LOCAL_CLICK_WIDTH] {
        [sub, CLICK_RADII, CLICK_RADII + 1, MATCH_CLICK + sub]
            .map(|offset| self.click_start() + offset)
    }

    pub(super) fn width(self) -> usize {
        match self {
            Self::PackedCells => 512,
            _ => 256,
        }
    }

    pub(super) fn history_blocks(self) -> usize {
        match self {
            Self::PackedCells => 6,
            _ => 4,
        }
    }

    pub(super) fn action_width(self) -> usize {
        let click_width = if self.is_packed() {
            PATCH_CELLS
        } else {
            CLICK_WIDTH
        };
        self.click_start() + click_width
    }

    pub(super) fn frame_width(self) -> usize {
        match self {
            Self::PackedCells => PATCH_CELLS * CELL_COLORS,
            _ => HALO_COLORS + PATCH_CELLS * RELATIONS,
        }
    }

    pub(super) fn projection_shape(self) -> (usize, usize) {
        match self {
            Self::PackedCells => (self.width(), self.frame_width()),
            _ => (self.width() / PATCH_CELLS, CELL_FEATURES),
        }
    }

    /// State, action and prior, followed by the current frame and clicked component as needed.
    pub(super) fn refinement_inputs<T>(self, inputs: &[T]) -> &[T] {
        let count = match self {
            Self::SharedCellHead => 5,
            Self::PackedCells | Self::CellNeighborhoods => 3,
            _ => 4,
        };
        &inputs[..count]
    }

    pub(super) fn frame_rows(self, frames: [&GridWorldFrame; 3], time: usize) -> Result<Vec<f32>> {
        let frame = frames[time];
        if frame.iter().any(|&color| color as usize > GRID_COLORS) {
            return Err(invalid(
                "public frame requires a colour from 0 to 15 or pad 16",
            ));
        }
        let width = self.frame_width();
        let mut rows = vec![0.0; GRID_TOKENS * width];
        let side = if self.is_packed() {
            PATCH_SIDE
        } else {
            HALO_SIDE
        };
        let halo = (side - PATCH_SIDE) / 2;
        for (patch, row) in rows[width..].chunks_exact_mut(width).enumerate() {
            let x = patch % PATCHES_PER_SIDE * PATCH_SIDE;
            let y = patch / PATCHES_PER_SIDE * PATCH_SIDE;
            let mut colors = [GRID_COLORS as u8; HALO_SIDE * HALO_SIDE];
            for (position, color) in colors[..side * side].iter_mut().enumerate() {
                let px = x + position % side;
                let py = y + position / side;
                let on_board = halo..GRID_SIDE + halo;
                if on_board.contains(&px) && on_board.contains(&py) {
                    *color = frame[(py - halo) * GRID_SIDE + px - halo];
                }
                row[position * CELL_COLORS + usize::from(*color)] = 1.0;
            }
            if !self.is_packed() {
                for (sub, relations) in row[HALO_COLORS..].chunks_exact_mut(RELATIONS).enumerate() {
                    let cell = cell_in_patch(patch, sub);
                    let center = frame[cell];
                    if center as usize == GRID_COLORS {
                        continue;
                    }
                    for (bit, i) in relations[..NEIGHBORS].iter_mut().zip(neighbors(sub)) {
                        *bit = f32::from(colors[i] == center);
                    }
                    if time >= 1 {
                        let previous = frames[time - 1][cell];
                        relations[NEIGHBORS] =
                            f32::from((previous as usize) < GRID_COLORS && previous != center);
                    }
                    if time >= 2 {
                        relations[NEIGHBORS + 1] = f32::from(frames[time - 2][cell] == center);
                    }
                }
            }
        }
        Ok(rows)
    }
}

/// Each cell in a 2-by-2 patch selects its own 3-by-3 window in a single 4-by-4 halo.
fn window(sub: usize) -> impl Iterator<Item = usize> {
    let start = sub / PATCH_SIDE * HALO_SIDE + sub % PATCH_SIDE;
    (0..WINDOW_SIDE * WINDOW_SIDE)
        .map(move |i| start + i / WINDOW_SIDE * HALO_SIDE + i % WINDOW_SIDE)
}

fn neighbors(sub: usize) -> impl Iterator<Item = usize> {
    window(sub)
        .enumerate()
        .filter_map(|(i, position)| (i != NEIGHBORS / 2).then_some(position))
}

/// Eight one-hot palette rows in the same order as the equality bits. Padding contributes zero.
pub(super) fn neighbor_color_columns(sub: usize) -> Vec<usize> {
    neighbors(sub)
        .flat_map(|i| i * CELL_COLORS..i * CELL_COLORS + GRID_COLORS)
        .collect()
}

pub(super) fn cell_features(sub: usize) -> Vec<usize> {
    let relations = HALO_COLORS + sub * RELATIONS;
    window(sub)
        .flat_map(|i| i * CELL_COLORS..(i + 1) * CELL_COLORS)
        .chain(relations..relations + RELATIONS)
        .collect()
}

pub(super) fn invariant_cell_features(sub: usize) -> Vec<usize> {
    let relations = HALO_COLORS + sub * RELATIONS;
    (relations..relations + NEIGHBORS)
        .chain(window(sub).map(|i| i * CELL_COLORS + GRID_COLORS))
        .chain(relations + NEIGHBORS..relations + RELATIONS)
        .collect()
}

pub(super) fn patch_changed_columns() -> Vec<usize> {
    (0..PATCH_CELLS)
        .map(|sub| HALO_COLORS + sub * RELATIONS + NEIGHBORS)
        .collect()
}

pub(super) fn patch_same_prev2_columns() -> Vec<usize> {
    (0..PATCH_CELLS)
        .map(|sub| HALO_COLORS + sub * RELATIONS + NEIGHBORS + 1)
        .collect()
}

pub(super) fn patch_coordinate(cell: usize) -> (usize, usize) {
    let (y, x) = (cell / GRID_SIDE, cell % GRID_SIDE);
    (
        1 + y / PATCH_SIDE * PATCHES_PER_SIDE + x / PATCH_SIDE,
        PATCH_SIDE * (y % PATCH_SIDE) + x % PATCH_SIDE,
    )
}

fn cell_in_patch(patch: usize, sub: usize) -> usize {
    let y = patch / PATCHES_PER_SIDE * PATCH_SIDE + sub / PATCH_SIDE;
    let x = patch % PATCHES_PER_SIDE * PATCH_SIDE + sub % PATCH_SIDE;
    y * GRID_SIDE + x
}

pub(super) struct ActionFeatures<'a> {
    encoding: GridEncoding,
    global: [f32; MAX_ACTION_WIDTH],
    click: Option<(usize, usize)>,
    frame: &'a GridWorldFrame,
}

impl<'a> ActionFeatures<'a> {
    pub(super) fn new(
        encoding: GridEncoding,
        frame: &'a GridWorldFrame,
        available: &[usize],
        action: GridAction,
    ) -> Result<Self> {
        action.validate(GRID_SIDE, GRID_SIDE)?;
        let mut global = [0.0; MAX_ACTION_WIDTH];
        for &id in available {
            if !(1..=ACTION_TYPES).contains(&id) || global[ACTION_TYPES + id - 1] != 0.0 {
                return Err(invalid("invalid or duplicate legal action"));
            }
            global[ACTION_TYPES + id - 1] = 1.0;
        }
        if global[ACTION_TYPES + action.id - 1] == 0.0 {
            return Err(invalid("action is absent from the legal menu"));
        }
        global[action.id - 1] = 1.0;
        if let Some((x, y)) = action.click {
            let color = usize::from(frame[y * GRID_SIDE + x]);
            if color >= GRID_COLORS {
                return Err(invalid("click must select an observed colour"));
            }
            if encoding != GridEncoding::SharedCellHead {
                global[ACTION_MENU_WIDTH] = x as f32 / (GRID_SIDE - 1) as f32;
                global[ACTION_MENU_WIDTH + 1] = y as f32 / (GRID_SIDE - 1) as f32;
            }
            global[encoding.click_start() + CLICK_COLOR + color] = 1.0;
        }
        Ok(Self {
            encoding,
            global,
            click: action.click,
            frame,
        })
    }

    /// Mark the entire four-connected region before the graph applies the local click radius.
    fn clicked_component(&self) -> Vec<f32> {
        let mut rows = vec![0.0; GRID_TOKENS * PATCH_CELLS];
        let Some((x, y)) = self.click else {
            return rows;
        };
        let cell = y * GRID_SIDE + x;
        let color = self.frame[cell];
        let (patch, sub) = patch_coordinate(cell);
        rows[patch * PATCH_CELLS + sub] = 1.0;
        let mut queue = VecDeque::from([(x as isize, y as isize)]);
        let board = 0..GRID_SIDE as isize;
        while let Some((x, y)) = queue.pop_front() {
            for (nx, ny) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] {
                if !board.contains(&nx) || !board.contains(&ny) {
                    continue;
                }
                let cell = ny as usize * GRID_SIDE + nx as usize;
                let (patch, sub) = patch_coordinate(cell);
                let mark = &mut rows[patch * PATCH_CELLS + sub];
                if self.frame[cell] == color && *mark == 0.0 {
                    *mark = 1.0;
                    queue.push_back((nx, ny));
                }
            }
        }
        rows
    }

    pub(super) fn upload(
        &self,
        executor: &TensorExecutor,
    ) -> Result<(NativeTensor, Option<NativeTensor>)> {
        let width = self.encoding.action_width();
        let mut rows = vec![0.0; GRID_TOKENS * width];
        rows[..width].copy_from_slice(&self.global[..width]);
        if let Some((x, y)) = self.click {
            let cell = y * GRID_SIDE + x;
            let (target, sub) = patch_coordinate(cell);
            let start = self.encoding.click_start();
            rows[target * width + start + sub] = 1.0;
            if !self.encoding.is_packed() {
                let clicked = self.frame[cell];
                for (patch, row) in rows[width..].chunks_exact_mut(width).enumerate() {
                    let row = &mut row[start..];
                    let (px, py) = (patch % PATCHES_PER_SIDE, patch / PATCHES_PER_SIDE);
                    let dx = px as i32 - (x / PATCH_SIDE) as i32;
                    let dy = py as i32 - (y / PATCH_SIDE) as i32;
                    let radius = dx.abs().max(dy.abs());
                    let scale = (PATCHES_PER_SIDE - 1) as f32;
                    row[CLICK_DISTANCE] = dx as f32 / scale;
                    row[CLICK_DISTANCE + 1] = dy as f32 / scale;
                    row[CLICK_RADII] = f32::from(radius <= 1);
                    row[CLICK_RADII + 1] = f32::from(radius <= 2);
                    row[INVERSE_DISTANCE] = 1.0 / (1 + dx.abs() + dy.abs()) as f32;
                    for (sub, value) in row[MATCH_CLICK..].iter_mut().enumerate() {
                        *value = f32::from(self.frame[cell_in_patch(patch, sub)] == clicked);
                    }
                }
            }
        }
        let action = upload(executor, &rows, width)?;
        let component = (self.encoding == GridEncoding::SharedCellHead)
            .then(|| upload(executor, &self.clicked_component(), PATCH_CELLS))
            .transpose()?;
        Ok((action, component))
    }
}
