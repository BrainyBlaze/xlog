//! Ordered device updates and the disjoint sets produced by cancellation.

use std::collections::{BTreeSet, HashMap};

use xlog_core::{Result, XlogError};
use xlog_cuda::{CudaBuffer, CudaKernelProvider};

use super::RelationDelta;

/// Direction of an incoming relation-delta occurrence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RelationDeltaDirection {
    /// Tuples supplied on the insertion side of an update.
    Insert,
    /// Tuples supplied on the deletion side of an update.
    Delete,
}

/// Tuples canceled at one ordered merge step of a relation-delta batch.
pub struct RelationDeltaCancellation {
    update_index: usize,
    incoming_direction: RelationDeltaDirection,
    tuples: CudaBuffer,
}

impl RelationDeltaCancellation {
    /// Return the zero-based position of the incoming update in the original batch.
    pub fn update_index(&self) -> usize {
        self.update_index
    }

    /// Return the direction of the incoming occurrence that caused the cancellation.
    pub fn incoming_direction(&self) -> RelationDeltaDirection {
        self.incoming_direction
    }

    /// Borrow the GPU-resident tuples canceled at this merge step.
    pub fn tuples(&self) -> &CudaBuffer {
        &self.tuples
    }
}

/// Per-relation cancellations in the order of the supplied updates.
pub type RelationDeltaCancellations = HashMap<String, Vec<RelationDeltaCancellation>>;

/// Net changes after opposite occurrences have canceled each other.
/// The two sides of each entry are disjoint. Only the coalescer builds this map.
pub struct CoalescedRelationDeltas {
    deltas: HashMap<String, RelationDelta>,
    canceled_rows: u64,
}

impl CoalescedRelationDeltas {
    /// Apply insertions before deletions within each update. Retain the tuples
    /// canceled at each step only for relations selected by the caller.
    pub fn from_ordered(
        provider: &CudaKernelProvider,
        delta_batch: Vec<(String, RelationDelta)>,
        cancellation_capture_relations: &BTreeSet<String>,
    ) -> Result<(Self, RelationDeltaCancellations)> {
        let mut deltas = HashMap::new();
        let mut cancellations = RelationDeltaCancellations::new();
        let mut canceled_rows = 0u64;

        for (update_index, (name, delta)) in delta_batch.into_iter().enumerate() {
            let capture = cancellation_capture_relations.get(&name);
            let mut trace = Vec::new();
            let pending = deltas
                .entry(name)
                .or_insert_with(|| RelationDelta::new(None, None));
            for (direction, incoming) in [
                (RelationDeltaDirection::Insert, delta.insert),
                (RelationDeltaDirection::Delete, delta.delete),
            ] {
                if let Some(buffer) = incoming {
                    canceled_rows += merge_relation_delta(
                        provider,
                        pending,
                        buffer,
                        direction,
                        update_index,
                        capture.map(|_| &mut trace),
                    )?;
                }
            }
            if let Some(key) = capture.filter(|_| !trace.is_empty()) {
                cancellations
                    .entry(key.clone())
                    .or_default()
                    .append(&mut trace);
            }
        }

        deltas.retain(|_, delta| delta.insert.is_some() || delta.delete.is_some());
        Ok((
            Self {
                deltas,
                canceled_rows,
            },
            cancellations,
        ))
    }

    /// Borrow the disjoint insertion and deletion sets.
    pub fn net_deltas(&self) -> &HashMap<String, RelationDelta> {
        &self.deltas
    }

    /// Count all canceled tuples, including relations with no retained trace.
    pub fn canceled_rows(&self) -> u64 {
        self.canceled_rows
    }
}

/// Input to incremental evaluation. Raw updates may both delete and reinsert
/// a tuple. Only an ordered batch proves that its two net sides are disjoint.
#[derive(Clone, Copy)]
pub enum RelationDeltaInput<'a> {
    /// Delete, then insert, without cancellation.
    Raw(&'a HashMap<String, RelationDelta>),
    /// Apply the disjoint sets left by ordered cancellation.
    Coalesced(&'a CoalescedRelationDeltas),
}

impl<'a> RelationDeltaInput<'a> {
    /// Borrow the updates without changing their application semantics.
    pub fn deltas(self) -> &'a HashMap<String, RelationDelta> {
        match self {
            Self::Raw(deltas) => deltas,
            Self::Coalesced(batch) => batch.net_deltas(),
        }
    }
}

// A pending side is present only while its logical set is nonempty. A device
// difference can retain the entire input allocation even after full cancellation.
fn merge_relation_delta(
    provider: &CudaKernelProvider,
    pending: &mut RelationDelta,
    buffer: CudaBuffer,
    direction: RelationDeltaDirection,
    update_index: usize,
    trace: Option<&mut Vec<RelationDeltaCancellation>>,
) -> Result<u64> {
    let (same, opposite) = match direction {
        RelationDeltaDirection::Insert => (&mut pending.insert, &mut pending.delete),
        RelationDeltaDirection::Delete => (&mut pending.delete, &mut pending.insert),
    };
    let mut incoming = provider.dedup_full_row(&buffer)?;
    let mut canceled = 0;
    if let Some(previous) = opposite.as_ref() {
        let before = provider.validated_logical_row_count(previous)?;
        let remaining = provider.diff_full_row(previous, &incoming)?;
        let after = provider.validated_logical_row_count(&remaining)?;
        canceled = before.checked_sub(after).ok_or_else(|| {
            XlogError::Execution("Set difference increased the delta row count".into())
        })?;
        if canceled != 0 {
            let survivors = provider.diff_full_row(&incoming, previous)?;
            if let Some(trace) = trace {
                trace.push(RelationDeltaCancellation {
                    update_index,
                    incoming_direction: direction,
                    tuples: provider.diff_full_row(&incoming, &survivors)?,
                });
            }
            *opposite = (after != 0).then_some(remaining);
            incoming = survivors;
        }
    }
    if provider.validated_logical_row_count(&incoming)? != 0 {
        *same = Some(match same.take() {
            Some(existing) => provider.union_gpu(&existing, &incoming)?,
            None => incoming,
        });
    }
    Ok(canceled as u64)
}
