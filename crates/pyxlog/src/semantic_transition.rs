#![cfg_attr(
    not(feature = "semantic-policy"),
    expect(
        dead_code,
        reason = "prepared graph bindings are activated by the semantic-policy feature"
    )
)]

//! Python ownership of the canonical admitted semantic session and cold policy layout.

#[cfg(feature = "semantic-policy")]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::ThreadId;

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyInt, PyList, PyString, PyTuple};
use sha2::{Digest, Sha256};
use xlog_core::{RelId, ScalarType, Schema};
use xlog_cuda::SemanticFeedbackSchema as FeedbackSchema;
use xlog_cuda::{
    Identity256, SemanticAdmissionRecords, SemanticArgument, SemanticModelContractLayout,
    SemanticNonterminalIntentBinding, SemanticPolarity, SemanticPredicateRecord,
    SemanticProgramAdmission, SemanticRecordRole, SemanticReplayAppendBinding,
    SemanticSupportRecord, SemanticTaskContentIdentity, SemanticTensorLayout, SemanticTextSlot,
    SemanticTrainingCanary, SemanticTrainingCanaryKind, SemanticTrainingDomain,
    SemanticTrainingManifest, SemanticTrainingObjective, SemanticTrainingObjectiveGroup,
    SemanticTrainingObjectiveGroupKind, SemanticTransitionSession, SemanticTruth,
    SemanticTypedRecord,
};
#[cfg(feature = "semantic-policy")]
use xlog_cuda::{
    SemanticAdmissionLimits, SemanticHypergraphCapacities, SemanticModelMemory,
    SemanticModelStorage, SemanticModelView, SemanticParentBinding, SemanticPreparedStep,
    SemanticRngBinding, SemanticStateRecord, SemanticStateRole, SemanticTensorInput,
    SemanticTrainingViewBasis, SemanticTrainingViewRow, SemanticTransitionKind,
};

use crate::types::{val_err, xlog_err};

pub(crate) mod cold_task;
#[cfg(feature = "semantic-policy")]
pub(crate) mod direct_session;
#[cfg(feature = "semantic-policy")]
mod evaluation_rule_library;
pub(crate) mod learning_phase;
pub(crate) mod material_bytes;
pub(crate) mod material_owner;
mod material_source;
pub(crate) mod program_image;
pub(crate) mod world;

fn fallible_python_u64(py: Python<'_>, value: u64) -> PyResult<Bound<'_, PyAny>> {
    // SAFETY: the constructor returns a new owned integer reference or null
    // with a Python exception. Preserve allocation failure as a Python error.
    unsafe { Bound::from_owned_ptr_or_err(py, pyo3::ffi::PyLong_FromUnsignedLongLong(value)) }
}

type PredicateInput = (u32, String, Vec<(String, u8, String)>, Vec<usize>);
type RecordInput = (u32, Vec<(u8, Py<PyAny>)>, Vec<u32>);
type SupportInput = (u32, String, u32, u32, u32, u32);
type TaskContentRead = (Py<PyBytes>, Py<PyBytes>, Py<PyBytes>, Py<PyTuple>);

fn task_content_read(
    py: Python<'_>,
    (identity, truth): (SemanticTaskContentIdentity, Vec<SemanticTruth>),
) -> PyResult<TaskContentRead> {
    let truths = truth.into_iter().map(|truth| match truth {
        SemanticTruth::Neither => 0,
        SemanticTruth::True => 1,
        SemanticTruth::False => 2,
        SemanticTruth::Both => 3,
    });
    Ok((
        PyBytes::new(py, identity.query.as_bytes()).unbind(),
        PyBytes::new(py, identity.theory_program.as_bytes()).unbind(),
        PyBytes::new(py, identity.result.as_bytes()).unbind(),
        PyTuple::new(py, truths)?.unbind(),
    ))
}

/// Owned primitive transport. Integers remain decimal strings until a particular
/// native index requires a checked bound; training identity integers are lossless.
#[derive(Clone, Debug, PartialEq, Eq)]
enum ColdValue {
    None,
    Bool(bool),
    Integer(String),
    Text(String),
    Sequence(Vec<ColdValue>),
    // Only the dedicated replay reader constructs bytes; general metadata
    // transport still refuses bytes and arbitrary dictionaries.
    Bytes(Arc<[u8]>),
    ReplayBytes(Arc<material_source::ReplayPayload>),
    Stored(material_source::StoredMaterial),
}

pub(crate) fn python_metadata_tuple_extent(py: Python<'_>, count: usize) -> PyResult<usize> {
    let slots = count
        .checked_mul(std::mem::size_of::<usize>())
        .ok_or_else(|| invalid("Python metadata tuple extent overflow"))?;
    let collection = if count == 0 {
        0
    } else {
        count
            .checked_mul(2)
            .ok_or_else(|| invalid("Python metadata collection extent overflow"))?
            .max(4)
            .checked_mul(std::mem::size_of::<Py<PyAny>>())
            .ok_or_else(|| invalid("Python metadata collection extent overflow"))?
    };
    material_bytes::python_instance_extent::<PyTuple>(py)?
        .checked_add(slots)
        .and_then(|bytes| bytes.checked_add(collection))
        .ok_or_else(|| invalid("Python metadata tuple extent overflow"))
}

fn python_metadata_text_extent(py: Python<'_>, text: &str) -> PyResult<usize> {
    // Unicode may choose its widest code-unit storage and retain a UTF-8 cache.
    let units = text
        .chars()
        .count()
        .checked_add(1)
        .and_then(|count| count.checked_mul(std::mem::size_of::<u32>()))
        .ok_or_else(|| invalid("Python metadata text extent overflow"))?;
    material_bytes::python_instance_extent::<PyString>(py)?
        .checked_add(units)
        .and_then(|bytes| bytes.checked_add(text.len()))
        .and_then(|bytes| bytes.checked_add(1))
        .ok_or_else(|| invalid("Python metadata text extent overflow"))
}

fn invalid(message: &str) -> PyErr {
    PyValueError::new_err(message.to_owned())
}

fn require_creator_thread(creator: ThreadId) -> PyResult<()> {
    if std::thread::current().id() != creator {
        return Err(PyRuntimeError::new_err(
            "native semantic orchestration and reads require the creating thread",
        ));
    }
    Ok(())
}

impl ColdValue {
    fn payload_size(&self) -> PyResult<usize> {
        match self {
            Self::Bytes(value) => Ok(value.len()),
            Self::ReplayBytes(value) => Ok(value.bytes().len()),
            Self::Stored(value) => usize::try_from(value.size)
                .map_err(|_| invalid("replay material extent does not fit this host")),
            _ => Err(invalid("replay material has no byte payload")),
        }
    }

    fn payload_source(&self) -> PyResult<Arc<material_source::MaterialSourceRegistry>> {
        match self {
            Self::ReplayBytes(value) => value.source(),
            Self::Stored(value) => value.source(),
            _ => Err(invalid("replay material has no original bounded source")),
        }
    }

    fn load_payload(&self) -> PyResult<xlog_cuda::SemanticReplayLoadedMaterial> {
        match self {
            Self::ReplayBytes(value) => value.load(),
            Self::Stored(value) => value.load(),
            _ => Err(invalid("replay material has no original bounded payload")),
        }
    }

    /// Length-delimited metadata and byte-payload custody, never a grant. Byte
    /// payloads bind their exact length and SHA256 while retained separately. The
    /// parser's exact builtin integer spelling preserves arbitrary-width values.
    /// Lists and tuples deliberately share the canonical sequence representation.
    fn canonical_bytes(&self) -> Vec<u8> {
        fn append(value: &ColdValue, bytes: &mut Vec<u8>) {
            match value {
                ColdValue::None => bytes.push(0),
                ColdValue::Bool(value) => bytes.extend_from_slice(&[1, u8::from(*value)]),
                ColdValue::Integer(text) | ColdValue::Text(text) => {
                    bytes.push(if matches!(value, ColdValue::Integer(_)) {
                        2
                    } else {
                        3
                    });
                    bytes.extend_from_slice(&(text.len() as u64).to_le_bytes());
                    bytes.extend_from_slice(text.as_bytes());
                }
                ColdValue::Sequence(values) => {
                    bytes.push(4);
                    bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
                    for value in values {
                        append(value, bytes);
                    }
                }
                ColdValue::Bytes(value) => {
                    bytes.push(5);
                    bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
                    bytes.extend_from_slice(&Sha256::digest(value));
                }
                ColdValue::ReplayBytes(value) => {
                    bytes.push(5);
                    bytes.extend_from_slice(&(value.bytes().len() as u64).to_le_bytes());
                    bytes.extend_from_slice(&Sha256::digest(value.bytes()));
                }
                ColdValue::Stored(value) => {
                    bytes.push(5);
                    bytes.extend_from_slice(&value.size.to_le_bytes());
                    bytes.extend_from_slice(
                        &value
                            .digest_bytes()
                            .expect("checked sealed material digest"),
                    );
                }
            }
        }
        let mut bytes = b"xlog.cold.value.v1\0".to_vec();
        append(self, &mut bytes);
        bytes
    }

    /// Preflight the canonical primitive metadata projection, including its
    /// temporary collection. Material payloads have their own guarded carrier.
    fn python_metadata_projection_allocation_bound(&self, py: Python<'_>) -> PyResult<usize> {
        let overflow = || invalid("Python metadata projection extent overflow");
        match self {
            Self::None | Self::Bool(_) => Ok(0),
            Self::Integer(decimal) => {
                // The conversion constructs one temporary Unicode value and
                // an integer. One native digit per decimal character bounds
                // both supported CPython digit geometries without parsing it.
                let digits = decimal.len().checked_add(1).ok_or_else(overflow)?;
                let integer = material_bytes::python_instance_extent::<PyInt>(py)?
                    .checked_add(
                        digits
                            .checked_mul(std::mem::size_of::<u32>())
                            .ok_or_else(overflow)?,
                    )
                    .ok_or_else(overflow)?;
                let tuple = python_metadata_tuple_extent(py, 1)?;
                integer
                    .checked_add(python_metadata_text_extent(py, decimal)?)
                    .and_then(|bytes| bytes.checked_add(tuple))
                    .ok_or_else(overflow)
            }
            Self::Text(text) => python_metadata_text_extent(py, text),
            Self::Sequence(items) => {
                let mut bytes = python_metadata_tuple_extent(py, items.len())?;
                for item in items {
                    bytes = bytes
                        .checked_add(item.python_metadata_projection_allocation_bound(py)?)
                        .ok_or_else(overflow)?;
                }
                Ok(bytes)
            }
            Self::Bytes(_) | Self::ReplayBytes(_) | Self::Stored(_) => Err(invalid(
                "primitive model metadata cannot project a cold material payload",
            )),
        }
    }

    fn python_value(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(match self {
            Self::None => py.None(),
            Self::Bool(item) => item.into_pyobject(py)?.to_owned().into_any().unbind(),
            Self::Integer(item) => py.get_type::<PyInt>().call1((item,))?.unbind(),
            Self::Text(item) => PyString::new(py, item).into_any().unbind(),
            Self::Bytes(item) => PyBytes::new(py, item).into_any().unbind(),
            Self::ReplayBytes(item) => PyBytes::new(py, item.bytes()).into_any().unbind(),
            Self::Stored(item) => item.python_value(py)?,
            Self::Sequence(items) => PyTuple::new(
                py,
                items
                    .iter()
                    .map(|item| item.python_value(py))
                    .collect::<PyResult<Vec<_>>>()?,
            )?
            .into_any()
            .unbind(),
        })
    }

    /// Decode archived metadata in the existing format, not byte-payload hashes.
    /// This reconstructs custody data only; the authority parser and native
    /// publication verification must still validate its meaning and issuer.
    fn from_canonical_bytes(bytes: &[u8]) -> PyResult<Self> {
        Ok(Self::checked_canonical_bytes(bytes, true)?
            .0
            .expect("retained canonical metadata decoder"))
    }

    fn checked_canonical_bytes(
        bytes: &[u8],
        retain: bool,
    ) -> PyResult<(Option<Self>, usize, usize)> {
        fn take<'a>(remaining: &mut &'a [u8], count: usize) -> PyResult<&'a [u8]> {
            if count > remaining.len() {
                return Err(invalid("truncated cold metadata encoding"));
            }
            let (value, rest) = remaining.split_at(count);
            *remaining = rest;
            Ok(value)
        }

        fn length(remaining: &mut &[u8]) -> PyResult<usize> {
            let encoded: [u8; 8] = take(remaining, 8)?.try_into().unwrap();
            usize::try_from(u64::from_le_bytes(encoded))
                .map_err(|_| invalid("cold metadata length does not fit this host"))
        }

        fn decode(
            remaining: &mut &[u8],
            budget: &mut usize,
            depth: usize,
            retain: bool,
            owned_bytes: &mut usize,
            nodes: &mut usize,
        ) -> PyResult<Option<ColdValue>> {
            if depth > 32 || *budget == 0 {
                return Err(invalid(
                    "cold task transport exceeds its depth or 16 MiB budget",
                ));
            }
            *budget -= 1;
            *nodes = nodes
                .checked_add(1)
                .ok_or_else(|| invalid("cold metadata node count overflow"))?;
            let tag = take(remaining, 1)?[0];
            match tag {
                0 => Ok(retain.then_some(ColdValue::None)),
                1 => match take(remaining, 1)?[0] {
                    0 => Ok(retain.then_some(ColdValue::Bool(false))),
                    1 => Ok(retain.then_some(ColdValue::Bool(true))),
                    _ => Err(invalid("cold metadata boolean is not canonical")),
                },
                2 | 3 => {
                    let count = length(remaining)?;
                    *budget = budget
                        .checked_sub(count)
                        .ok_or_else(|| invalid("cold task transport exceeds its 16 MiB budget"))?;
                    let text = std::str::from_utf8(take(remaining, count)?)
                        .map_err(|_| invalid("cold metadata text is not UTF-8"))?;
                    *owned_bytes = owned_bytes
                        .checked_add(count)
                        .ok_or_else(|| invalid("cold metadata owned extent overflow"))?;
                    if tag == 2 {
                        let digits = text.strip_prefix('-').unwrap_or(text).as_bytes();
                        let nonzero = matches!(digits.first(), Some(b'1'..=b'9'))
                            && digits.iter().all(u8::is_ascii_digit);
                        if text != "0" && !nonzero {
                            return Err(invalid("cold metadata integer is not canonical decimal"));
                        }
                        Ok(retain.then(|| ColdValue::Integer(text.to_owned())))
                    } else {
                        Ok(retain.then(|| ColdValue::Text(text.to_owned())))
                    }
                }
                4 => {
                    let count = length(remaining)?;
                    // Every child consumes at least one node and one tag byte.
                    // Check both before allocating from the declared count.
                    if count > *budget || count > remaining.len() {
                        return Err(invalid(
                            "cold metadata sequence exceeds its input or budget",
                        ));
                    }
                    *owned_bytes = count
                        .checked_mul(std::mem::size_of::<ColdValue>())
                        .and_then(|bytes| owned_bytes.checked_add(bytes))
                        .ok_or_else(|| invalid("cold metadata owned extent overflow"))?;
                    let mut values = retain.then(|| Vec::with_capacity(count));
                    for _ in 0..count {
                        let child =
                            decode(remaining, budget, depth + 1, retain, owned_bytes, nodes)?;
                        if let Some(values) = values.as_mut() {
                            values.push(child.expect("retained canonical metadata child"));
                        }
                    }
                    Ok(values.map(ColdValue::Sequence))
                }
                _ => Err(invalid(
                    "cold metadata encoding contains an unsupported tag",
                )),
            }
        }

        let mut remaining = bytes
            .strip_prefix(b"xlog.cold.value.v1\0")
            .ok_or_else(|| invalid("cold metadata encoding has an incorrect domain"))?;
        let mut owned_bytes = 0usize;
        let mut nodes = 0usize;
        let value = decode(
            &mut remaining,
            &mut (16 * 1024 * 1024),
            0,
            retain,
            &mut owned_bytes,
            &mut nodes,
        )?;
        if !remaining.is_empty()
            || value
                .as_ref()
                .is_some_and(|value| value.canonical_bytes() != bytes)
        {
            return Err(invalid(
                "cold metadata encoding is not exact canonical metadata",
            ));
        }
        Ok((value, owned_bytes, nodes))
    }

    fn read_allocation_bound(
        value: &Bound<'_, PyAny>,
        budget: &mut usize,
        depth: usize,
    ) -> PyResult<u64> {
        if depth > 32 || *budget == 0 {
            return Err(invalid(
                "cold task transport exceeds its depth or 16 MiB budget",
            ));
        }
        *budget -= 1;
        let mut bytes = std::mem::size_of::<Self>() as u64;
        let scalar = if value.is_exact_instance_of::<PyString>() {
            Some(
                (value.len()? as u64)
                    .checked_mul(4)
                    .ok_or_else(|| invalid("cold UTF-8 metadata extent overflow"))?,
            )
        } else if value.is_exact_instance_of::<PyInt>() {
            // Exact builtin method only. Its small bit-count result is covered
            // by the caller's preflight guard; no decimal payload is copied.
            Some(
                value
                    .call_method0("bit_length")?
                    .extract::<u64>()?
                    .checked_add(1)
                    .ok_or_else(|| invalid("cold integer metadata extent overflow"))?,
            )
        } else {
            None
        };
        if let Some(scalar) = scalar {
            // Scalar copy, canonical output and its comparison buffer.
            return bytes
                .checked_add(
                    scalar
                        .checked_mul(3)
                        .ok_or_else(|| invalid("cold scalar metadata extent overflow"))?,
                )
                .and_then(|bytes| bytes.checked_add(9))
                .ok_or_else(|| invalid("cold scalar metadata extent overflow"));
        }
        if value.is_none() || value.is_exact_instance_of::<PyBool>() {
            return Ok(bytes);
        }
        if !value.is_exact_instance_of::<PyTuple>() && !value.is_exact_instance_of::<PyList>() {
            return Err(PyTypeError::new_err("cold task transport accepts only exact builtin str, int, bool, None, tuple and list"));
        }
        let count = value.len()?;
        if count > *budget {
            return Err(invalid("cold task transport exceeds its 16 MiB budget"));
        }
        bytes = bytes
            .checked_add(
                (count as u64)
                    .checked_mul(std::mem::size_of::<Bound<'_, PyAny>>() as u64)
                    .ok_or_else(|| invalid("cold metadata reference extent overflow"))?,
            )
            .and_then(|bytes| {
                bytes.checked_add(
                    (count as u64)
                        .checked_mul(2)?
                        .checked_add(4)?
                        .checked_mul(std::mem::size_of::<Self>() as u64)?,
                )
            })
            .ok_or_else(|| invalid("cold sequence metadata extent overflow"))?;
        if value.is_exact_instance_of::<PyTuple>() {
            for field in value.cast::<PyTuple>()?.iter() {
                bytes = bytes
                    .checked_add(Self::read_allocation_bound(&field, budget, depth + 1)?)
                    .ok_or_else(|| invalid("cold sequence metadata extent overflow"))?;
            }
        } else if value.is_exact_instance_of::<PyList>() {
            for field in value.cast::<PyList>()?.iter() {
                bytes = bytes
                    .checked_add(Self::read_allocation_bound(&field, budget, depth + 1)?)
                    .ok_or_else(|| invalid("cold sequence metadata extent overflow"))?;
            }
        } else {
            return Err(PyTypeError::new_err("cold task transport accepts only exact builtin str, int, bool, None, tuple and list"));
        }
        Ok(bytes)
    }

    fn read(value: &Bound<'_, PyAny>, budget: &mut usize, depth: usize) -> PyResult<Self> {
        if depth > 32 || *budget == 0 {
            return Err(invalid(
                "cold task transport exceeds its depth or 16 MiB budget",
            ));
        }
        *budget -= 1;
        if value.is_none() {
            return Ok(Self::None);
        }
        if value.is_exact_instance_of::<PyBool>() {
            return Ok(Self::Bool(value.extract()?));
        }
        let scalar = if value.is_exact_instance_of::<PyString>() {
            Some((false, value.extract::<String>()?))
        } else if value.is_exact_instance_of::<PyInt>() {
            // Exact builtin int only: no user conversion or subclass handler.
            Some((true, value.str()?.to_str()?.to_owned()))
        } else {
            None
        };
        if let Some((integer, text)) = scalar {
            *budget = budget
                .checked_sub(text.len())
                .ok_or_else(|| invalid("cold task transport exceeds its 16 MiB budget"))?;
            return Ok(if integer {
                Self::Integer(text)
            } else {
                Self::Text(text)
            });
        }
        let elements = if value.is_exact_instance_of::<PyTuple>() {
            let tuple = value.cast::<PyTuple>()?;
            if tuple.len() > *budget {
                return Err(invalid("cold task transport exceeds its 16 MiB budget"));
            }
            tuple.iter().collect::<Vec<_>>()
        } else if value.is_exact_instance_of::<PyList>() {
            let list = value.cast::<PyList>()?;
            if list.len() > *budget {
                return Err(invalid("cold task transport exceeds its 16 MiB budget"));
            }
            list.iter().collect::<Vec<_>>()
        } else {
            return Err(PyTypeError::new_err(
                "cold task transport accepts only exact builtin str, int, bool, None, tuple and list",
            ));
        };
        Ok(Self::Sequence(
            elements
                .iter()
                .map(|item| Self::read(item, budget, depth + 1))
                .collect::<PyResult<_>>()?,
        ))
    }

    fn sequence(&self) -> PyResult<&[Self]> {
        match self {
            Self::Sequence(items) => Ok(items),
            _ => Err(invalid("expected a cold sequence")),
        }
    }

    #[track_caller]
    fn fields(&self, count: usize) -> PyResult<&[Self]> {
        let items = self.sequence()?;
        if items.len() != count {
            let caller = std::panic::Location::caller();
            return Err(invalid(&format!(
                "cold record at {}:{}:{} has {} fields; expected {count}",
                caller.file(),
                caller.line(),
                caller.column(),
                items.len(),
            )));
        }
        Ok(items)
    }

    fn text(&self) -> PyResult<&str> {
        match self {
            Self::Text(value) if !value.is_empty() => Ok(value),
            _ => Err(invalid("expected a nonempty exact string")),
        }
    }

    fn unsigned(&self) -> PyResult<u64> {
        match self {
            Self::Integer(value) => value.parse().map_err(|_| invalid("expected a u64 integer")),
            _ => Err(invalid("expected an exact integer, excluding bool")),
        }
    }

    fn signed(&self) -> PyResult<i64> {
        match self {
            Self::Integer(value) => value
                .parse()
                .map_err(|_| invalid("expected an i64 integer")),
            _ => Err(invalid("expected an exact integer, excluding bool")),
        }
    }

    fn boolean(&self) -> PyResult<bool> {
        match self {
            Self::Bool(value) => Ok(*value),
            _ => Err(invalid("expected an exact bool")),
        }
    }

    fn strings(&self) -> PyResult<Vec<String>> {
        self.sequence()?
            .iter()
            .map(|item| Ok(item.text()?.to_owned()))
            .collect()
    }
}

fn parse_text_slots(value: &ColdValue) -> PyResult<Vec<SemanticTextSlot>> {
    value
        .sequence()?
        .iter()
        .map(|row| {
            let fields = row.fields(8)?;
            Ok(SemanticTextSlot {
                token: fields[0].unsigned()?,
                logical_position: fields[1].unsigned()?,
                kind: fields[2].unsigned()?,
                provenance: fields[3].unsigned()?,
                valid: u64::from(fields[4].boolean()?),
                committed: u64::from(fields[5].boolean()?),
                recomputed: u64::from(fields[6].boolean()?),
                provenance_record: fields[7].unsigned()?,
            })
        })
        .collect()
}

fn unsigned_array<const N: usize>(value: &ColdValue) -> PyResult<[u64; N]> {
    value
        .fields(N)?
        .iter()
        .map(ColdValue::unsigned)
        .collect::<PyResult<Vec<_>>>()?
        .try_into()
        .map_err(|_| invalid("incorrect fixed-array length"))
}

fn identity_bytes(value: &Bound<'_, PyAny>) -> PyResult<Identity256> {
    if !value.is_exact_instance_of::<PyBytes>() {
        return Err(invalid("native identity requires exact builtin bytes"));
    }
    let bytes: [u8; 32] = value
        .cast::<PyBytes>()?
        .as_bytes()
        .try_into()
        .map_err(|_| invalid("native identity must contain exactly 32 bytes"))?;
    Ok(Identity256::from_bytes(bytes))
}

fn object_sequence<'py>(
    value: &Bound<'py, PyAny>,
    budget: &mut usize,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let items = if value.is_exact_instance_of::<PyTuple>() {
        let values = value.cast::<PyTuple>()?;
        if values.len() > *budget {
            return Err(invalid("cold parent transport exceeds its input bound"));
        }
        values.iter().collect::<Vec<_>>()
    } else if value.is_exact_instance_of::<PyList>() {
        let values = value.cast::<PyList>()?;
        if values.len() > *budget {
            return Err(invalid("cold parent transport exceeds its input bound"));
        }
        values.iter().collect::<Vec<_>>()
    } else {
        return Err(invalid(
            "cold parent records require an exact tuple or list",
        ));
    };
    *budget -= items.len();
    Ok(items)
}

fn parse_tensor_layout(value: &ColdValue) -> PyResult<SemanticTensorLayout> {
    let fields = value.fields(8)?;
    Ok(tensor_layout_from_values(
        [
            fields[0].unsigned()?,
            fields[1].unsigned()?,
            fields[2].unsigned()?,
            fields[3].unsigned()?,
            fields[4].unsigned()?,
            fields[5].unsigned()?,
        ],
        unsigned_array(&fields[6])?,
        unsigned_array(&fields[7])?,
    ))
}

fn tensor_layout_from_values(
    fields: [u64; 6],
    dimensions: [u64; 4],
    strides_bytes: [u64; 4],
) -> SemanticTensorLayout {
    SemanticTensorLayout {
        role: fields[0],
        index: fields[1],
        element_bytes: fields[2],
        scalar_type: fields[3],
        rank: fields[4],
        logical_axis: fields[5],
        dimensions,
        strides_bytes,
    }
}

fn parse_model_contract_layout(value: &ColdValue) -> PyResult<SemanticModelContractLayout> {
    let items = value.sequence()?;
    let (
        schema_begin,
        schema_bytes,
        schema_digest_offset,
        generation_offset,
        identity_offset,
        schema_digest_mode,
    ) = match items.len() {
        5 => {
            let [a, b, c, d, e] = unsigned_array::<5>(value)?;
            (a, b, c, d, e, 0u64)
        }
        6 => {
            let [a, b, c, d, e, mode] = unsigned_array::<6>(value)?;
            if mode > 1 {
                return Err(invalid(
                    "model_contract_layout schema_digest_mode must be 0 (v2) or 1 (v3)",
                ));
            }
            (a, b, c, d, e, mode)
        }
        _ => {
            return Err(invalid(
                "model_contract_layout requires 5 (v2) or 6 (v2/v3) unsigned entries",
            ));
        }
    };
    Ok(SemanticModelContractLayout {
        schema_begin,
        schema_bytes,
        schema_digest_offset,
        generation_offset,
        identity_offset,
        schema_digest_mode,
    })
}

fn read_nonterminal_intent(
    value: &Bound<'_, PyAny>,
    budget: &mut usize,
) -> PyResult<SemanticNonterminalIntentBinding> {
    const FIELDS: &[&str] = &[
        "plan_digest",
        "candidate_prefix_begin",
        "candidate_prefix_end",
    ];
    if !value.is_exact_instance_of::<PyDict>() {
        return Err(invalid("nonterminal intent requires an exact builtin dict"));
    }
    let value = value.cast::<PyDict>()?;
    if value.len() != FIELDS.len() {
        return Err(invalid(
            "nonterminal intent requires its complete operator binding",
        ));
    }
    for key in value.keys().iter() {
        if !key.is_exact_instance_of::<PyString>()
            || !FIELDS.contains(&key.cast::<PyString>()?.to_str()?)
        {
            return Err(invalid("unknown nonterminal intent binding field"));
        }
    }
    Ok(SemanticNonterminalIntentBinding {
        plan_digest: identity_bytes(&metadata_item(value, "plan_digest")?)?,
        candidate_prefix_begin: metadata_integer(value, "candidate_prefix_begin", budget)?,
        candidate_prefix_end: metadata_integer(value, "candidate_prefix_end", budget)?,
    })
}

fn metadata_item<'py>(metadata: &Bound<'py, PyDict>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    metadata
        .get_item(name)?
        .ok_or_else(|| invalid("missing required parent metadata field"))
}

fn metadata_value(
    metadata: &Bound<'_, PyDict>,
    name: &str,
    budget: &mut usize,
) -> PyResult<ColdValue> {
    ColdValue::read(&metadata_item(metadata, name)?, budget, 0)
}

fn metadata_integer(metadata: &Bound<'_, PyDict>, name: &str, budget: &mut usize) -> PyResult<u64> {
    metadata_value(metadata, name, budget)?.unsigned()
}

fn read_replay_capacity(value: &ColdValue) -> PyResult<Option<SemanticReplayAppendBinding>> {
    if *value == ColdValue::None {
        return Ok(None);
    }
    let fields = value.fields(8)?;
    Ok(Some(SemanticReplayAppendBinding {
        row_capacity: usize::try_from(fields[0].unsigned()?)
            .map_err(|_| invalid("replay row capacity overflows"))?,
        raw_byte_capacity: usize::try_from(fields[1].unsigned()?)
            .map_err(|_| invalid("replay raw byte capacity overflows"))?,
        append_capacity: usize::try_from(fields[2].unsigned()?)
            .map_err(|_| invalid("replay append capacity overflows"))?,
        metadata_bytes: fields[3].unsigned()?,
        max_material_bytes: fields[4].unsigned()?,
        total_material_bytes: fields[5].unsigned()?,
        max_evidence_bytes: fields[6].unsigned()?,
        payload_capacity_bytes: usize::try_from(fields[7].unsigned()?)
            .map_err(|_| invalid("replay payload capacity overflows"))?,
    }))
}

fn checked_digest(value: &ColdValue) -> PyResult<()> {
    let text = value.text()?;
    if text.len() != 64
        || !text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(invalid("expected a lowercase SHA-256 identity"));
    }
    Ok(())
}

fn replay_hash(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// Lossless projection of the data owner's sealed manifest set and LoaderConfig.
/// No roster or denominator is selected by this cold transport.
#[track_caller]
fn training_domain_records(value: &ColdValue) -> PyResult<(&[ColdValue], &[ColdValue])> {
    let fields = value.fields(2)?;
    Ok((fields[0].sequence()?, fields[1].fields(8)?))
}

fn read_training_domain(value: &ColdValue) -> PyResult<Option<SemanticTrainingDomain>> {
    if *value == ColdValue::None {
        return Ok(None);
    }
    let (manifest_values, loader) = training_domain_records(value)?;
    let mut manifests = Vec::with_capacity(manifest_values.len());
    for manifest in manifest_values {
        let manifest = manifest.fields(2)?;
        manifests.push(SemanticTrainingManifest {
            identity: replay_digest_identity(manifest[0].text()?)?,
            caps: unsigned_array(&manifest[1])?,
        });
    }
    let batch = unsigned_array::<4>(&loader[0])?;
    let ColdValue::Integer(training_seed) = &loader[3] else {
        return Err(invalid(
            "training domain seed requires an exact nonnegative integer",
        ));
    };
    Ok(Some(SemanticTrainingDomain {
        manifests,
        window: batch[0],
        pad_id: batch[1],
        mask_id: batch[2],
        block_size: batch[3],
        batch_size: loader[1].unsigned()?,
        mask_permille: loader[2].unsigned()?,
        training_seed: training_seed.clone(),
        mask_policy: replay_digest_identity(loader[4].text()?)?,
        mask_weighting: xlog_cuda::SemanticMaskWeightingLaw::from_wire_name(loader[5].text()?)
            .map_err(invalid)?,
        autoregressive_coefficient_bits: u32::try_from(loader[6].unsigned()?)
            .map_err(|_| invalid("original auxiliary AR coefficient exceeds FP32 bits"))?,
        clean_conditioning: xlog_cuda::SemanticCleanConditioningLaw::from_wire_name(
            loader[7].text()?,
        )
        .map_err(invalid)?,
    }))
}

fn read_training_objective(value: &ColdValue) -> PyResult<Option<SemanticTrainingObjective>> {
    if *value == ColdValue::None {
        return Ok(None);
    }
    let fields = value.fields(6)?;
    let bounds = fields[0].fields(2)?;
    let coefficient_values = fields[1].fields(9)?;
    let mut coefficients = [0.0f32; 9];
    for (index, value) in coefficient_values.iter().enumerate() {
        let bits = u32::try_from(value.unsigned()?)
            .map_err(|_| invalid("training objective coefficient is not an f32 bit pattern"))?;
        coefficients[index] = f32::from_bits(bits);
    }
    let cost = fields[2].fields(2)?;
    let truth_values = fields[3].fields(4)?;
    let mut truth_tokens = [0; 4];
    for (index, value) in truth_values.iter().enumerate() {
        truth_tokens[index] = value.unsigned()?;
    }
    let groups = fields[4]
        .sequence()?
        .iter()
        .map(|value| {
            let fields = value.fields(3)?;
            let kind = match fields[0].text()? {
                "masked-language" => SemanticTrainingObjectiveGroupKind::MaskedLanguage,
                "autoregressive-language" => {
                    SemanticTrainingObjectiveGroupKind::AutoregressiveLanguage
                }
                "semantic" => SemanticTrainingObjectiveGroupKind::Semantic,
                "edit" => SemanticTrainingObjectiveGroupKind::Edit,
                "execution" => SemanticTrainingObjectiveGroupKind::Execution,
                "retention-language" => SemanticTrainingObjectiveGroupKind::RetentionLanguage,
                "retention-symbolic" => SemanticTrainingObjectiveGroupKind::RetentionSymbolic,
                "actor-critic-cost" => SemanticTrainingObjectiveGroupKind::ActorCriticCost,
                _ => return Err(invalid("unknown training objective group kind")),
            };
            let row_ordinals = fields[2]
                .sequence()?
                .iter()
                .map(ColdValue::unsigned)
                .collect::<PyResult<Vec<_>>>()?;
            Ok(SemanticTrainingObjectiveGroup {
                kind,
                denominator: fields[1].unsigned()?,
                row_ordinals,
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let canaries = fields[5]
        .sequence()?
        .iter()
        .map(|value| {
            let fields = value.fields(8)?;
            let kind = match fields[0].text()? {
                "symbolic-utility" => SemanticTrainingCanaryKind::SymbolicUtility,
                "retained-behavior" => SemanticTrainingCanaryKind::RetainedBehavior,
                "logit-drift" => SemanticTrainingCanaryKind::LogitDrift,
                "goal-chain" => SemanticTrainingCanaryKind::GoalChain,
                "resource-limits" => SemanticTrainingCanaryKind::ResourceLimits,
                _ => return Err(invalid("unknown training canary kind")),
            };
            Ok(SemanticTrainingCanary {
                kind,
                row_ordinal: fields[1].unsigned()?,
                lower_bound: f64::from_bits(fields[2].unsigned()?),
                upper_bound: f64::from_bits(fields[3].unsigned()?),
                memory_limit: fields[4].unsigned()?,
                work_limit: fields[5].unsigned()?,
                obligation_positions: if fields[6] == ColdValue::None {
                    Vec::new()
                } else {
                    fields[6]
                        .sequence()?
                        .iter()
                        .map(ColdValue::unsigned)
                        .collect::<PyResult<Vec<_>>>()?
                },
                protected_positions: if fields[7] == ColdValue::None {
                    Vec::new()
                } else {
                    fields[7]
                        .sequence()?
                        .iter()
                        .map(ColdValue::unsigned)
                        .collect::<PyResult<Vec<_>>>()?
                },
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(Some(SemanticTrainingObjective {
        evaluator_min: f64::from_bits(bounds[0].unsigned()?),
        evaluator_max: f64::from_bits(bounds[1].unsigned()?),
        coefficients,
        cost_unit: replay_digest_identity(cost[0].text()?)?,
        cost_cap: cost[1].unsigned()?,
        truth_tokens,
        groups,
        canaries,
    }))
}

#[derive(Clone)]
struct NativeReplayBinding {
    material: xlog_cuda::SemanticReplayMaterial,
    original_decisions: OriginalReplayDecisions,
    checkpoint_source: Option<[u8; 32]>,
    _cache_metadata: Arc<xlog_cuda::SemanticReplayMaterialReservation>,
}

type OriginalReplayDecisions = Arc<xlog_cuda::SemanticReplayDecisionBytes>;

fn replay_digest_identity(text: &str) -> PyResult<Identity256> {
    checked_digest(&ColdValue::Text(text.to_owned()))?;
    let mut bytes = [0u8; 32];
    for (index, byte) in bytes.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[index * 2..index * 2 + 2], 16)
            .map_err(|_| invalid("native replay identity is not an exact SHA256 digest"))?;
    }
    Ok(Identity256::from_bytes(bytes))
}

#[expect(
    clippy::too_many_arguments,
    reason = "the native task evaluator has seven independent admitted inputs"
)]
fn read_task_evaluation_values(
    statements: &Bound<'_, PyAny>,
    supports: &Bound<'_, PyAny>,
    source: &Bound<'_, PyAny>,
    queries: &Bound<'_, PyAny>,
    scoring: &Bound<'_, PyAny>,
    truth_masks: &Bound<'_, PyAny>,
    actor_eligible: &Bound<'_, PyAny>,
    task_ground: &Bound<'_, PyAny>,
    budget: &mut usize,
) -> PyResult<Vec<ColdValue>> {
    let mut values = [
        statements,
        supports,
        source,
        queries,
        scoring,
        truth_masks,
        actor_eligible,
    ]
    .into_iter()
    .map(|value| ColdValue::read(value, budget, 0))
    .collect::<PyResult<Vec<_>>>()?;
    values.push(read_task_ground(task_ground, budget)?);
    Ok(values)
}

fn read_task_ground(value: &Bound<'_, PyAny>, budget: &mut usize) -> PyResult<ColdValue> {
    fn tuple<'py>(
        value: &Bound<'py, PyAny>,
        length: Option<usize>,
        remaining: usize,
    ) -> PyResult<Vec<Bound<'py, PyAny>>> {
        if !value.is_exact_instance_of::<PyTuple>() {
            return Err(invalid("task ground requires exact builtin tuples"));
        }
        let fields = value.cast::<PyTuple>()?.iter().collect::<Vec<_>>();
        if length.is_some_and(|length| fields.len() != length) || fields.len() > remaining {
            return Err(invalid("task ground has an invalid original tuple extent"));
        }
        Ok(fields)
    }
    let fields = tuple(value, Some(3), *budget)?;
    let tag = ColdValue::read(&fields[0], budget, 0)?;
    let bindings = tuple(&fields[1], None, *budget)?;
    if bindings.len() > u32::MAX as usize {
        return Err(invalid("task verification roster exceeds u32"));
    }
    let identity = |value: &Bound<'_, PyAny>, budget: &mut usize| -> PyResult<ColdValue> {
        let native = identity_bytes(value)?;
        *budget = budget
            .checked_sub(33)
            .ok_or_else(|| invalid("task ground exceeds its metadata budget"))?;
        Ok(ColdValue::Bytes(Arc::from(native.as_bytes().as_slice())))
    };
    let mut rows = Vec::with_capacity(bindings.len());
    for binding in bindings {
        let fields = tuple(&binding, Some(8), *budget)?;
        let mut row = vec![
            ColdValue::read(&fields[0], budget, 0)?,
            ColdValue::read(&fields[1], budget, 0)?,
        ];
        for field in &fields[2..6] {
            row.push(identity(field, budget)?);
        }
        row.push(ColdValue::read(&fields[6], budget, 0)?);
        row.push(if fields[7].is_none() {
            ColdValue::read(&fields[7], budget, 0)?
        } else {
            ColdValue::Sequence(
                tuple(&fields[7], Some(4), *budget)?
                    .iter()
                    .map(|field| identity(field, budget))
                    .collect::<PyResult<_>>()?,
            )
        });
        rows.push(ColdValue::Sequence(row));
    }
    let index = |value: &Bound<'_, PyAny>, budget: &mut usize| -> PyResult<ColdValue> {
        if !value.is_exact_instance_of::<PyInt>() || value.extract::<u32>().is_err() {
            return Err(invalid(
                "task attainment index requires an exact u32 integer",
            ));
        }
        ColdValue::read(value, budget, 0)
    };
    let mut requirements = Vec::new();
    for requirement in tuple(&fields[2], None, *budget)? {
        let row = tuple(&requirement, Some(3), *budget)?;
        let query = index(&row[0], budget)?;
        let mut dependencies = Vec::with_capacity(2);
        for field in &row[1..] {
            dependencies.push(ColdValue::Sequence(
                tuple(field, None, *budget)?
                    .iter()
                    .map(|value| index(value, budget))
                    .collect::<PyResult<Vec<_>>>()?,
            ));
        }
        requirements.push(ColdValue::Sequence(vec![
            query,
            dependencies.remove(0),
            dependencies.remove(0),
        ]));
    }
    let result = ColdValue::Sequence(vec![
        tag,
        ColdValue::Sequence(rows),
        ColdValue::Sequence(requirements),
    ]);
    task_ground_value(&result)?;
    Ok(result)
}

fn task_ground_value(value: &ColdValue) -> PyResult<xlog_cuda::SemanticTaskGround> {
    use xlog_cuda::{
        SemanticTaskAttainmentRequirement, SemanticTaskGround, SemanticTaskMeasurementBinding,
        SemanticTaskReceiptFamily, SemanticTaskVerificationBinding,
    };
    let fields = value.fields(3)?;
    let bindings = fields[1].sequence()?;
    let requirements = fields[2].sequence()?;
    match fields[0].text()? {
        "logical" if bindings.is_empty() && requirements.is_empty() => Ok(SemanticTaskGround::Logical),
        "coding" if !bindings.is_empty() && bindings.len() <= u32::MAX as usize => {
            let identity = |value: &ColdValue| -> PyResult<Identity256> {
                let ColdValue::Bytes(bytes) = value else {
                    return Err(invalid(
                        "task verification identity requires original 32-byte bytes",
                    ));
                };
                Ok(Identity256::from_bytes(bytes.as_ref().try_into().map_err(
                    |_| invalid("task verification identity must contain exactly 32 bytes"),
                )?))
            };
            let index = |value: &ColdValue| {
                u32::try_from(value.unsigned()?)
                    .map_err(|_| invalid("task verification index exceeds u32"))
            };
            let mut original_bindings = Vec::with_capacity(bindings.len());
            for binding in bindings {
                    let row = binding.fields(8)?;
                    let receipt_family = match row[6].text()? {
                        "build" => SemanticTaskReceiptFamily::Build,
                        "test" => SemanticTaskReceiptFamily::Test,
                        "proof" => SemanticTaskReceiptFamily::Proof,
                        "measurement" => SemanticTaskReceiptFamily::Measurement,
                        "environment" => SemanticTaskReceiptFamily::Environment,
                        _ => return Err(invalid("unknown task verification receipt family")),
                    };
                    let measurement = if row[7] == ColdValue::None {
                        None
                    } else {
                        let measurement = row[7].fields(4)?;
                        Some(SemanticTaskMeasurementBinding {
                            metric_identity: identity(&measurement[0])?,
                            comparator_identity: identity(&measurement[1])?,
                            tolerance_identity: identity(&measurement[2])?,
                            environment_identity: identity(&measurement[3])?,
                        })
                    };
                    if matches!(receipt_family, SemanticTaskReceiptFamily::Measurement)
                        != measurement.is_some()
                    {
                        return Err(invalid(
                            "task measurement binding differs from its original family",
                        ));
                    }
                    original_bindings.push(SemanticTaskVerificationBinding {
                        query: index(&row[0])?,
                        observation_record: index(&row[1])?,
                        obligation_identity: identity(&row[2])?,
                        requirement_identity: identity(&row[3])?,
                        verifier_plan_identity: identity(&row[4])?,
                        acceptance_condition_identity: identity(&row[5])?,
                        receipt_family,
                        measurement,
                    });
            }
            let mut original_requirements = Vec::with_capacity(requirements.len());
            for requirement in requirements {
                let row = requirement.fields(3)?;
                let query = index(&row[0])?;
                let goals = row[1].sequence()?;
                let mut required_goal_ordinals = Vec::with_capacity(goals.len());
                for goal in goals {
                    required_goal_ordinals.push(index(goal)?);
                }
                let bindings = row[2].sequence()?;
                let mut required_binding_ordinals = Vec::with_capacity(bindings.len());
                for binding in bindings {
                    required_binding_ordinals.push(index(binding)?);
                }
                original_requirements.push(SemanticTaskAttainmentRequirement {
                    query,
                    required_goal_ordinals,
                    required_binding_ordinals,
                });
            }
            Ok(SemanticTaskGround::Coding { bindings: original_bindings, requirements: original_requirements })
        }
        _ => Err(invalid(
            "task ground must be logical with no bindings or requirements, or coding with its original roster and attainment graph",
        )),
    }
}

/// Parsed original content; authority and the common namespace are bound once below.
struct TaskEvaluationContent {
    rule_library: Option<Arc<xlog_cuda::SemanticEvaluationRuleLibrary>>,
    evaluation_intervention: Option<xlog_cuda::SemanticEvaluationIntervention>,
    statement_records: Vec<u32>,
    task_ground: xlog_cuda::SemanticTaskGround,
    allowed_support_records: Vec<u32>,
    program: Arc<dyn xlog_cuda::SemanticTaskProgram>,
    scoring: xlog_cuda::SemanticTaskScoring,
    priority_levels: Vec<xlog_cuda::SemanticTaskPriorityLevel>,
    admissible_truth_masks: Vec<u8>,
    actor_eligible: bool,
    training_domain: Option<SemanticTrainingDomain>,
}

impl TaskEvaluationContent {
    fn bind(
        self,
        semantic_context: xlog_cuda::SemanticWorldContext,
    ) -> xlog_cuda::SemanticTaskEvaluationSpec {
        xlog_cuda::SemanticTaskEvaluationSpec {
            semantic_context,
            rule_library: self.rule_library,
            evaluation_intervention: self.evaluation_intervention,
            statement_records: self.statement_records,
            task_ground: self.task_ground,
            allowed_support_records: self.allowed_support_records,
            program: self.program,
            scoring: self.scoring,
            priority_levels: self.priority_levels,
            admissible_truth_masks: self.admissible_truth_masks,
            actor_eligible: self.actor_eligible,
            training_domain: self.training_domain,
        }
    }
}

fn task_evaluation_spec(
    values: &[ColdValue],
    priority_levels: Vec<xlog_cuda::SemanticTaskPriorityLevel>,
    editable_program: Option<Arc<cold_task::EditableProgramOwner>>,
    training_domain: &ColdValue,
    initial_program_source: Option<&str>,
) -> PyResult<TaskEvaluationContent> {
    task_evaluation_spec_owned(
        values,
        priority_levels,
        editable_program,
        training_domain,
        initial_program_source,
        None,
    )
}

fn task_evaluation_spec_owned(
    values: &[ColdValue],
    priority_levels: Vec<xlog_cuda::SemanticTaskPriorityLevel>,
    editable_program: Option<Arc<cold_task::EditableProgramOwner>>,
    training_domain: &ColdValue,
    initial_program_source: Option<&str>,
    material_sources: Option<&material_source::MaterialSourceRegistry>,
) -> PyResult<TaskEvaluationContent> {
    let material_budget = material_sources
        .map(|sources| sources.native_budget())
        .transpose()?;
    let mut diagnostic_handoff = None;
    let result = task_evaluation_spec_core(
        values,
        priority_levels,
        editable_program,
        training_domain,
        initial_program_source,
        material_budget.as_ref(),
        material_sources,
        &mut diagnostic_handoff,
    );
    if let Some(family) = diagnostic_handoff {
        // Known success or a known validation exit before compiler failure.
        // A published family has already been consumed and can never return.
        Python::attach(|py| {
            material_sources
                .expect("owned diagnostic loan retains its original registry")
                .return_compiler_diagnostic(py, family)
        })?;
    }
    result
}

fn task_evaluation_spec_core(
    values: &[ColdValue],
    priority_levels: Vec<xlog_cuda::SemanticTaskPriorityLevel>,
    editable_program: Option<Arc<cold_task::EditableProgramOwner>>,
    training_domain: &ColdValue,
    initial_program_source: Option<&str>,
    material_budget: Option<&xlog_cuda::SemanticReplayMaterialBudget>,
    material_sources: Option<&material_source::MaterialSourceRegistry>,
    diagnostic_handoff: &mut Option<crate::types::PreparedDiagnosticHandoff>,
) -> PyResult<TaskEvaluationContent> {
    if values.len() != 8 {
        return Err(invalid("incorrect task evaluation input count"));
    }
    let input_owner = material_budget
        .map(|budget| -> PyResult<Arc<dyn Send + Sync>> {
            let overflow = || invalid("task evaluator metadata allocation extent overflow");
            let ground = values[7].fields(3)?;
            let requirements = ground[2].sequence()?;
            let mut extent = std::mem::size_of::<xlog_cuda::SemanticTaskEvaluationSpec>()
                .checked_add(std::mem::size_of::<xlog_gpu::logic::SemanticLogicTaskProgram>())
                .ok_or_else(overflow)?
                .checked_add(4 * std::mem::size_of::<usize>())
                .ok_or_else(overflow)?;
            for (count, width) in [
                (values[0].sequence()?.len(), std::mem::size_of::<u32>()),
                (values[1].sequence()?.len(), std::mem::size_of::<u32>()),
                (values[3].sequence()?.len(), std::mem::size_of::<usize>()),
                (values[5].sequence()?.len(), std::mem::size_of::<u8>()),
                (
                    ground[1].sequence()?.len(),
                    std::mem::size_of::<xlog_cuda::SemanticTaskVerificationBinding>(),
                ),
                (
                    requirements.len(),
                    std::mem::size_of::<xlog_cuda::SemanticTaskAttainmentRequirement>(),
                ),
            ] {
                extent = extent
                    .checked_add(count.checked_mul(width).ok_or_else(overflow)?)
                    .ok_or_else(overflow)?;
            }
            for requirement in requirements {
                let row = requirement.fields(3)?;
                for ordinals in &row[1..] {
                    extent = extent
                        .checked_add(
                            ordinals
                                .sequence()?
                                .len()
                                .checked_mul(std::mem::size_of::<u32>())
                                .ok_or_else(overflow)?,
                        )
                        .ok_or_else(overflow)?;
                }
            }
            let source = match (&ground[0], &values[2]) {
                (ground, ColdValue::None) if ground.text()? == "coding" => initial_program_source
                    .ok_or_else(|| {
                    invalid("coding task requires its original admitted initial program")
                })?,
                (_, source) => source.text()?,
            };
            extent = extent.checked_add(source.len()).ok_or_else(overflow)?;
            if training_domain != &ColdValue::None {
                let (manifests, loader) = training_domain_records(training_domain)?;
                extent = extent
                    .checked_add(
                        manifests
                            .len()
                            .checked_mul(std::mem::size_of::<SemanticTrainingManifest>())
                            .ok_or_else(overflow)?,
                    )
                    .ok_or_else(overflow)?;
                let ColdValue::Integer(seed) = &loader[3] else {
                    return Err(invalid(
                        "training domain seed requires an exact nonnegative integer",
                    ));
                };
                extent = extent.checked_add(seed.len()).ok_or_else(overflow)?;
            }
            let reservation = budget
                .reserve_compiler_allocation(
                    u64::try_from(extent)
                        .map_err(|_| invalid("task evaluator metadata allocation exceeds u64"))?,
                )
                .map_err(|error| {
                    Python::attach(|py| {
                        let sources =
                            material_sources.expect("owned inputs retain their original registry");
                        match sources.take_compiler_diagnostic(py) {
                            Ok(family) => sources.publish_compiler_failure(py, family, error),
                            Err(blocking) => blocking,
                        }
                    })
                })?;
            Ok(reservation)
        })
        .transpose()?;
    let statements = &values[0];
    let statements = statements.sequence()?;
    if statements.is_empty() || statements.len() > u32::MAX as usize {
        return Err(invalid("task query roster must be finite and nonempty"));
    }
    let record_index = |value: &ColdValue| {
        u32::try_from(value.unsigned()?)
            .map_err(|_| invalid("native admitted record index exceeds u32"))
    };
    let mut statement_records = Vec::with_capacity(statements.len());
    for statement in statements {
        statement_records.push(record_index(statement)?);
    }
    let supports = values[1].sequence()?;
    let mut allowed_support_records = Vec::with_capacity(supports.len());
    for support in supports {
        allowed_support_records.push(record_index(support)?);
    }
    let task_ground = task_ground_value(&values[7])?;
    let source = match (&task_ground, &values[2]) {
        (xlog_cuda::SemanticTaskGround::Logical, source) => source.text()?.to_owned(),
        (xlog_cuda::SemanticTaskGround::Coding { .. }, ColdValue::None) => initial_program_source
            .ok_or_else(|| invalid("coding task requires its original admitted initial program"))?
            .to_owned(),
        (xlog_cuda::SemanticTaskGround::Coding { .. }, _) => {
            return Err(invalid("coding task has no independent observer reference"));
        }
    };
    let queries = &values[3];
    let queries = queries.sequence()?;
    let query_ordinal = |value: &ColdValue| {
        usize::try_from(value.unsigned()?)
            .map_err(|_| invalid("native task query ordinal exceeds host address space"))
    };
    let mut query_ordinals = Vec::with_capacity(queries.len());
    for query in queries {
        query_ordinals.push(query_ordinal(query)?);
    }
    if query_ordinals.len() != statement_records.len() {
        return Err(invalid(
            "task queries differ from the original statement roster",
        ));
    }
    if let Some(editable) = &editable_program {
        let original_queries = match &task_ground {
            xlog_cuda::SemanticTaskGround::Logical => query_ordinals
                .iter()
                .zip(&statement_records)
                .all(|(ordinal, record)| *ordinal == *record as usize),
            xlog_cuda::SemanticTaskGround::Coding { .. } => query_ordinals
                .iter()
                .enumerate()
                .all(|(index, ordinal)| *ordinal == index),
        };
        if editable.program.query_records != statement_records || !original_queries {
            return Err(invalid("editable task requires its original admitted query selection and source query order"));
        }
    }
    let scoring = &values[4];
    let scoring = scoring.fields(6)?;
    let weight = |value: &ColdValue| {
        u32::try_from(value.unsigned()?)
            .map_err(|_| invalid("native task scoring weight exceeds u32"))
    };
    let scoring = xlog_cuda::SemanticTaskScoring {
        correct_weight: weight(&scoring[0])?,
        all_correct_weight: weight(&scoring[1])?,
        work_weight: weight(&scoring[2])?,
        improvement_weight: weight(&scoring[3])?,
        refusal_weight: weight(&scoring[4])?,
        spent_weight: weight(&scoring[5])?,
    };
    let masks = &values[5];
    let masks = masks.sequence()?;
    if masks.len() != statement_records.len() {
        return Err(invalid(
            "task truth masks differ from the original query roster",
        ));
    }
    let mask = |value: &ColdValue| {
        u8::try_from(value.unsigned()?).map_err(|_| invalid("native task truth mask exceeds u8"))
    };
    let mut admissible_truth_masks = Vec::with_capacity(masks.len());
    for original_mask in masks {
        admissible_truth_masks.push(mask(original_mask)?);
    }
    let actor_eligible = values[6].boolean()?;
    if matches!(task_ground, xlog_cuda::SemanticTaskGround::Logical) {
        let offset = editable_program
            .as_ref()
            .map_or(0, |owner| owner.observer_record_offset as usize);
        for ordinal in &mut query_ordinals {
            *ordinal = ordinal.checked_sub(offset).ok_or_else(|| {
                invalid("task observer query precedes its original context record range")
            })?;
        }
    }
    let mut program = match material_budget {
        Some(budget) => {
            let sources = material_sources.expect("owned compiler retains its original registry");
            *diagnostic_handoff = Some(Python::attach(|py| sources.take_compiler_diagnostic(py))?);
            let result = xlog_gpu::logic::SemanticLogicTaskProgram::compile_with_allocation_owner(
                source,
                query_ordinals,
                &mut |extent| {
                    budget
                        .reserve_compiler_allocation(extent)
                        .map(|reservation| reservation as Arc<dyn Send + Sync>)
                },
            );
            match result {
                Ok(program) => {
                    Python::attach(|py| {
                        sources.return_compiler_diagnostic(
                            py,
                            diagnostic_handoff.take().expect(
                                "successful compiler retains its unbound diagnostic family",
                            ),
                        )
                    })?;
                    program
                }
                Err(error) => {
                    return Err(Python::attach(|py| {
                        let family = diagnostic_handoff.take().expect(
                            "owned compiler has its original pre-acquired diagnostic family",
                        );
                        material_sources
                            .expect("owned compiler retains its original registry")
                            .publish_compiler_failure(py, family, error)
                    }))
                }
            }
        }
        None => xlog_gpu::logic::SemanticLogicTaskProgram::compile(source, query_ordinals)
            .map_err(xlog_err)?,
    };
    if let Some(owner) = input_owner {
        program = program.retain_allocation_owner(owner);
    }
    let rule_library = editable_program
        .as_ref()
        .and_then(|owner| owner.rule_library.clone());
    if let Some(editable) = editable_program {
        program = program.with_editable_program(Arc::clone(&editable.program));
    }
    let program = Arc::new(program);
    Ok(TaskEvaluationContent {
        rule_library,
        evaluation_intervention: None,
        statement_records,
        task_ground,
        allowed_support_records,
        program,
        scoring,
        priority_levels,
        admissible_truth_masks,
        actor_eligible,
        training_domain: read_training_domain(training_domain)?,
    })
}

fn task_priority_levels_tuple(
    py: Python<'_>,
    levels: &[xlog_cuda::SemanticTaskPriorityLevel],
) -> PyResult<Py<PyTuple>> {
    let mut rows = Vec::with_capacity(levels.len());
    for level in levels {
        rows.push(
            PyTuple::new(
                py,
                level
                    .goals
                    .iter()
                    .map(|goal| (goal.query, goal.target_truth, goal.weight)),
            )?
            .unbind(),
        );
    }
    Ok(PyTuple::new(py, rows)?.unbind())
}

#[derive(Default)]
struct CheckpointColdWriter {
    bytes: Option<Vec<u8>>,
    length: usize,
}

impl CheckpointColdWriter {
    fn allocated(length: usize) -> PyResult<Self> {
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(length)
            .map_err(|_| invalid("checkpoint task storage allocation failed"))?;
        Ok(Self {
            bytes: Some(bytes),
            length: 0,
        })
    }

    fn append(&mut self, value: &[u8]) -> PyResult<()> {
        self.length = self
            .length
            .checked_add(value.len())
            .ok_or_else(|| invalid("checkpoint task extent exceeds this host"))?;
        if let Some(bytes) = &mut self.bytes {
            if self.length > bytes.capacity() {
                return Err(invalid("checkpoint task changed its counted extent"));
            }
            bytes.extend_from_slice(value);
        }
        Ok(())
    }

    fn header(&mut self) -> PyResult<()> {
        self.append(b"XLOG-CHECKPOINT-TASK\0")?;
        self.append(&6u32.to_le_bytes())
    }

    fn sequence(&mut self, count: usize) -> PyResult<()> {
        self.append(&[4])?;
        self.append(
            &u64::try_from(count)
                .map_err(|_| invalid("checkpoint sequence extent exceeds u64"))?
                .to_le_bytes(),
        )
    }

    fn scalar(&mut self, tag: u8, value: &[u8]) -> PyResult<()> {
        self.append(&[tag])?;
        self.append(
            &u64::try_from(value.len())
                .map_err(|_| invalid("checkpoint scalar extent exceeds u64"))?
                .to_le_bytes(),
        )?;
        self.append(value)
    }

    fn unsigned(&mut self, mut value: u64) -> PyResult<()> {
        let mut digits = [0u8; 20];
        let mut begin = digits.len();
        loop {
            begin -= 1;
            digits[begin] = b'0' + (value % 10) as u8;
            value /= 10;
            if value == 0 {
                break;
            }
        }
        self.scalar(2, &digits[begin..])
    }

    fn value(&mut self, value: &ColdValue) -> PyResult<()> {
        match value {
            ColdValue::None => self.append(&[0]),
            ColdValue::Bool(value) => self.append(&[1, u8::from(*value)]),
            ColdValue::Integer(value) => self.scalar(2, value.as_bytes()),
            ColdValue::Text(value) => self.scalar(3, value.as_bytes()),
            ColdValue::Sequence(values) => {
                self.sequence(values.len())?;
                for value in values {
                    self.value(value)?;
                }
                Ok(())
            }
            ColdValue::Bytes(value) => self.scalar(5, value),
            ColdValue::ReplayBytes(value) => self.scalar(5, value.bytes()),
            ColdValue::Stored(value) => {
                self.append(&[6])?;
                for coordinate in value.store.0 {
                    self.append(&coordinate.to_le_bytes())?;
                }
                self.append(&value.size.to_le_bytes())?;
                self.append(&value.digest_bytes()?)
            }
        }
    }

    fn finish(self, expected: usize) -> PyResult<Vec<u8>> {
        if self.length != expected {
            return Err(invalid("checkpoint task changed its counted extent"));
        }
        self.bytes
            .ok_or_else(|| invalid("checkpoint task has no original output storage"))
    }
}

fn checkpoint_cold_value_bytes(value: &ColdValue) -> Vec<u8> {
    let mut count = CheckpointColdWriter::default();
    count
        .header()
        .and_then(|_| count.value(value))
        .expect("original checked checkpoint value extent");
    let mut writer =
        CheckpointColdWriter::allocated(count.length).expect("original checkpoint value storage");
    writer
        .header()
        .and_then(|_| writer.value(value))
        .expect("original checked checkpoint value encoding");
    writer
        .finish(count.length)
        .expect("original counted checkpoint encoding")
}

struct CheckedCheckpointColdValue<'a> {
    value: Option<ColdValue>,
    selected: Option<&'a [u8]>,
    owned_bytes: u64,
}

fn checkpoint_cold_value(bytes: &[u8], byte_budget: usize) -> PyResult<ColdValue> {
    checked_checkpoint_cold_value(bytes, byte_budget, true, None)?
        .value
        .ok_or_else(|| invalid("checkpoint task capsule has no retained value"))
}

fn checked_checkpoint_cold_value<'a>(
    bytes: &'a [u8],
    mut byte_budget: usize,
    retain: bool,
    selected: Option<&[usize]>,
) -> PyResult<CheckedCheckpointColdValue<'a>> {
    fn take<'a>(remaining: &mut &'a [u8], count: usize) -> PyResult<&'a [u8]> {
        if count > remaining.len() {
            return Err(invalid("checkpoint task capsule is truncated"));
        }
        let (value, rest) = remaining.split_at(count);
        *remaining = rest;
        Ok(value)
    }

    fn length(remaining: &mut &[u8]) -> PyResult<usize> {
        let encoded: [u8; 8] = take(remaining, 8)?.try_into().unwrap();
        usize::try_from(u64::from_le_bytes(encoded))
            .map_err(|_| invalid("checkpoint task capsule length exceeds this host"))
    }

    fn charge(owned_bytes: &mut u64, bytes: usize) -> PyResult<()> {
        *owned_bytes = owned_bytes
            .checked_add(
                u64::try_from(bytes)
                    .map_err(|_| invalid("checkpoint task metadata exceeds u64"))?,
            )
            .ok_or_else(|| invalid("checkpoint task metadata extent overflow"))?;
        Ok(())
    }

    fn decode<'a>(
        remaining: &mut &'a [u8],
        budget: &mut usize,
        depth: usize,
        retain: bool,
        selected: Option<&[usize]>,
        owned_bytes: &mut u64,
    ) -> PyResult<(Option<ColdValue>, Option<&'a [u8]>)> {
        if depth > 32 || *budget == 0 {
            return Err(invalid(
                "checkpoint task capsule exceeds its structural bound",
            ));
        }
        *budget -= 1;
        let start = *remaining;
        let tag = take(remaining, 1)?[0];
        let mut selected_bytes = None;
        let value = match tag {
            0 => retain.then_some(ColdValue::None),
            1 => {
                let value = match take(remaining, 1)?[0] {
                    0 => false,
                    1 => true,
                    _ => {
                        return Err(invalid(
                            "checkpoint task capsule contains an invalid boolean",
                        ))
                    }
                };
                retain.then_some(ColdValue::Bool(value))
            }
            2 | 3 => {
                let count = length(remaining)?;
                *budget = budget
                    .checked_sub(count)
                    .ok_or_else(|| invalid("checkpoint task capsule exceeds its byte bound"))?;
                let value = std::str::from_utf8(take(remaining, count)?)
                    .map_err(|_| invalid("checkpoint task capsule contains invalid UTF-8"))?;
                charge(owned_bytes, count)?;
                if retain {
                    Some(if tag == 2 {
                        ColdValue::Integer(value.to_owned())
                    } else {
                        ColdValue::Text(value.to_owned())
                    })
                } else {
                    None
                }
            }
            4 => {
                let count = length(remaining)?;
                if count > *budget || count > remaining.len() {
                    return Err(invalid(
                        "checkpoint task capsule sequence exceeds its bound",
                    ));
                }
                charge(
                    owned_bytes,
                    count
                        .checked_mul(std::mem::size_of::<ColdValue>())
                        .ok_or_else(|| invalid("checkpoint task metadata extent overflow"))?,
                )?;
                let mut values = retain.then(|| Vec::with_capacity(count));
                for index in 0..count {
                    let child_selection = selected.and_then(|path| {
                        path.split_first()
                            .and_then(|(first, rest)| (*first == index).then_some(rest))
                    });
                    let (value, selection) = decode(
                        remaining,
                        budget,
                        depth + 1,
                        retain,
                        child_selection,
                        owned_bytes,
                    )?;
                    if let Some(values) = values.as_mut() {
                        values.push(value.expect("retained checkpoint child"));
                    }
                    if selection.is_some() {
                        selected_bytes = selection;
                    }
                }
                values.map(ColdValue::Sequence)
            }
            5 => {
                let count = length(remaining)?;
                *budget = budget
                    .checked_sub(count)
                    .ok_or_else(|| invalid("checkpoint task payload exceeds its byte bound"))?;
                let bytes = take(remaining, count)?;
                charge(
                    owned_bytes,
                    count
                        .checked_add(2 * std::mem::size_of::<usize>())
                        .ok_or_else(|| invalid("checkpoint task metadata extent overflow"))?,
                )?;
                retain.then(|| ColdValue::Bytes(Arc::from(bytes)))
            }
            6 => {
                *budget = budget.checked_sub(56).ok_or_else(|| {
                    invalid("checkpoint stored material exceeds its metadata bound")
                })?;
                let store = [
                    u64::from_le_bytes(take(remaining, 8)?.try_into().unwrap()),
                    u64::from_le_bytes(take(remaining, 8)?.try_into().unwrap()),
                ];
                let size = u64::from_le_bytes(take(remaining, 8)?.try_into().unwrap());
                if size == 0 {
                    return Err(invalid("checkpoint stored material size must be positive"));
                }
                let digest = take(remaining, 32)?;
                charge(owned_bytes, 64)?;
                retain.then(|| {
                    let mut encoded_digest = String::with_capacity(64);
                    for byte in digest {
                        encoded_digest
                            .push(char::from(b"0123456789abcdef"[usize::from(byte >> 4)]));
                        encoded_digest
                            .push(char::from(b"0123456789abcdef"[usize::from(byte & 15)]));
                    }
                    ColdValue::Stored(material_source::StoredMaterial {
                        store: material_source::MaterialStoreIdentity(store),
                        digest: encoded_digest,
                        size,
                        source: std::sync::Weak::new(),
                    })
                })
            }
            _ => return Err(invalid("checkpoint task capsule contains an unknown tag")),
        };
        if selected.is_some_and(|path| path.is_empty()) {
            selected_bytes = Some(&start[..start.len() - remaining.len()]);
        }
        Ok((value, selected_bytes))
    }

    let mut remaining = bytes;
    if take(&mut remaining, 21)? != b"XLOG-CHECKPOINT-TASK\0"
        || u32::from_le_bytes(take(&mut remaining, 4)?.try_into().unwrap()) != 6
    {
        return Err(invalid(
            "checkpoint task capsule has another domain or version",
        ));
    }
    let mut owned_bytes = std::mem::size_of::<ColdValue>() as u64;
    let (value, selected) = decode(
        &mut remaining,
        &mut byte_budget,
        0,
        retain,
        selected,
        &mut owned_bytes,
    )?;
    if !remaining.is_empty() {
        return Err(invalid("checkpoint task capsule has trailing bytes"));
    }
    Ok(CheckedCheckpointColdValue {
        value,
        selected,
        owned_bytes,
    })
}

fn policy_layout_object(
    py: Python<'_>,
    layout: &xlog_cuda::SemanticPolicyLayout,
    binding: xlog_cuda::SemanticCatalogueBinding,
) -> PyResult<Py<PyTuple>> {
    let fields = PyTuple::new(
        py,
        layout.fields.iter().map(|field| {
            (
                field.cardinality,
                field.null_category,
                (field.embeddings.start, field.embeddings.end),
                (field.biases.start, field.biases.end),
            )
        }),
    )?;
    Ok((
        (
            binding.generation,
            PyBytes::new(py, binding.digest.as_bytes()),
        ),
        (layout.z.start, layout.z.end),
        (layout.recurrence.start, layout.recurrence.end),
        (layout.positions.start, layout.positions.end),
        fields,
        layout.parameter_cells,
    )
        .into_pyobject(py)?
        .unbind())
}

fn policy_support_layout_object(
    py: Python<'_>,
    binding: xlog_cuda::SemanticCatalogueBinding,
    spans: impl ExactSizeIterator<Item = std::ops::Range<usize>>,
    cells: usize,
) -> PyResult<Py<PyTuple>> {
    let spans: Vec<_> = spans.map(|span| (span.start, span.end)).collect();
    Ok((
        (
            binding.generation,
            PyBytes::new(py, binding.digest.as_bytes()),
        ),
        spans,
        cells,
    )
        .into_pyobject(py)?
        .unbind())
}

fn feedback_schema_object(py: Python<'_>, schema: &FeedbackSchema) -> PyResult<Py<PyTuple>> {
    world::value_schema_object(py, schema.statement_bytes)
}

/// One canonical byte-backed material projected from a completed action owner.
#[cfg(feature = "semantic-policy")]
#[pyclass(name = "SemanticCompletedMaterial", module = "pyxlog._native", frozen)]
pub(crate) struct PySemanticCompletedMaterial {
    inner: xlog_cuda::SemanticCompletedStepWitnessMaterial,
}

#[cfg(feature = "semantic-policy")]
fn completed_action_material(
    py: Python<'_>,
    material: &xlog_cuda::SemanticCompletedStepWitnessMaterial,
) -> PyResult<Py<PySemanticCompletedMaterial>> {
    Py::new(
        py,
        PySemanticCompletedMaterial {
            inner: material.clone(),
        },
    )
}

fn completed_publication_identity(
    py: Python<'_>,
    value: xlog_cuda::SemanticPublishedIdentity,
) -> PyResult<Py<PyTuple>> {
    Ok((
        PyBytes::new(py, value.instance.as_bytes()),
        value.word,
        PyBytes::new(py, value.logical_digest.as_bytes()),
    )
        .into_pyobject(py)?
        .unbind())
}

#[cfg(feature = "semantic-policy")]
fn completed_u192(py: Python<'_>, limbs: [u64; 3]) -> PyResult<Py<PyAny>> {
    let mut bytes = [0u8; 24];
    for (chunk, limb) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(limbs) {
        chunk.copy_from_slice(&limb.to_le_bytes());
    }
    Ok(py
        .get_type::<PyInt>()
        .call_method1("from_bytes", (PyBytes::new(py, &bytes), "little"))?
        .unbind())
}

#[cfg(feature = "semantic-policy")]
fn completed_truth_kind(code: u64) -> &'static str {
    match code {
        0 => "NEITHER",
        1 => "TRUE",
        2 => "FALSE",
        3 => "BOTH",
        _ => unreachable!("native completed task truth was validated"),
    }
}

#[cfg(feature = "semantic-policy")]
fn completed_truth_codes(truth: &[xlog_cuda::SemanticTruth]) -> Vec<u64> {
    truth.iter().map(|value| *value as u64).collect()
}

#[cfg(feature = "semantic-policy")]
fn completed_truth_kinds(truth: &[xlog_cuda::SemanticTruth]) -> Vec<&'static str> {
    completed_truth_codes(truth)
        .into_iter()
        .map(completed_truth_kind)
        .collect()
}

#[cfg(feature = "semantic-policy")]
fn completed_point_truth_codes(truth: &[Option<xlog_cuda::SemanticTruth>]) -> Vec<Option<u64>> {
    truth
        .iter()
        .map(|value| value.map(|value| value as u64))
        .collect()
}

#[cfg(feature = "semantic-policy")]
fn completed_point_truth_kinds(
    truth: &[Option<xlog_cuda::SemanticTruth>],
) -> Vec<Option<&'static str>> {
    completed_point_truth_codes(truth)
        .into_iter()
        .map(|value| value.map(completed_truth_kind))
        .collect()
}

#[cfg(feature = "semantic-policy")]
#[pymethods]
impl PySemanticCompletedMaterial {
    #[getter]
    fn identity(&self, py: Python<'_>) -> Py<PyBytes> {
        PyBytes::new(py, self.inner.identity.as_bytes()).unbind()
    }

    #[getter]
    fn bytes(&self, py: Python<'_>) -> Py<PyBytes> {
        PyBytes::new(py, &self.inner.bytes).unbind()
    }

    #[getter]
    fn bytes_sha256(&self, py: Python<'_>) -> Py<PyBytes> {
        PyBytes::new(py, &Sha256::digest(&self.inner.bytes)).unbind()
    }
}

#[cfg(feature = "semantic-policy")]
#[pyclass(
    name = "SemanticCompletedActionComponent",
    module = "pyxlog._native",
    frozen
)]
pub(crate) struct PySemanticCompletedActionComponent {
    inner: xlog_cuda::SemanticCompletedActionComponentMaterial,
    proposal: u64,
    stream_serial: u64,
    family_id: u64,
    action_law_generation: u64,
    model_generation: u64,
}

#[cfg(feature = "semantic-policy")]
#[pymethods]
impl PySemanticCompletedActionComponent {
    #[getter]
    fn ordinal(&self) -> u32 {
        self.inner.ordinal
    }
    #[getter]
    fn null(&self) -> bool {
        self.inner.null
    }
    #[getter]
    fn selected_index(&self) -> u32 {
        self.inner.choice
    }
    #[getter]
    fn legal_count(&self) -> u32 {
        self.inner.legal_count
    }
    #[getter]
    fn active_count(&self) -> u32 {
        self.inner.active_count
    }
    #[getter]
    fn pi_numerator(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        completed_u192(py, self.inner.probability_numerator)
    }
    #[getter]
    fn pi_denominator(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        completed_u192(py, self.inner.probability_denominator)
    }
    #[getter]
    fn importance_denominator(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        completed_u192(py, self.inner.importance_denominator)
    }
    #[getter]
    fn cumulative_mass_below(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        completed_u192(py, self.inner.cumulative_mass_below)
    }
    #[getter]
    fn cdf_lower(&self) -> u64 {
        self.inner.cdf_start
    }
    #[getter]
    fn cdf_upper(&self) -> u64 {
        self.inner.cdf_end
    }
    #[getter]
    fn behavior_mass(&self) -> u64 {
        self.inner.mass
    }
    #[getter]
    fn selected_rank(&self) -> u32 {
        self.inner.selected_rank
    }
    #[getter]
    fn draw(&self) -> u64 {
        self.inner.draw
    }
    #[getter]
    fn proposal_ordinal(&self) -> u64 {
        self.proposal
    }
    #[getter]
    fn stream_serial(&self) -> u64 {
        self.stream_serial
    }
    #[getter]
    fn family_id(&self) -> u64 {
        self.family_id
    }
    #[getter]
    fn action_law_generation(&self) -> u64 {
        self.action_law_generation
    }
    #[getter]
    fn model_generation_serial(&self) -> u64 {
        self.model_generation
    }
    #[getter]
    fn philox_key(&self) -> (u32, u32) {
        self.inner.key.into()
    }
    #[getter]
    fn philox_counter(&self) -> (u32, u32, u32, u32) {
        self.inner.counter.into()
    }
    #[getter]
    fn final_mask(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.inner.final_mask)
    }
    #[getter]
    fn pwl_cell(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.inner.pwl_cell)
    }
    #[getter]
    fn active_set(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.inner.active_set)
    }
    #[getter]
    fn vjp(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.inner.vjp)
    }
    #[getter]
    fn receipt(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.inner.component_receipt)
    }
    #[getter]
    fn decode_receipt(&self, py: Python<'_>) -> PyResult<Option<Py<PySemanticCompletedMaterial>>> {
        self.inner
            .hard_decode_receipt
            .as_ref()
            .map(|material| completed_action_material(py, material))
            .transpose()
    }
}

#[cfg(feature = "semantic-policy")]
#[pyclass(
    name = "SemanticCompletedTextAction",
    module = "pyxlog._native",
    frozen
)]
pub(crate) struct PySemanticCompletedTextAction {
    source_slot: u32,
    token_id: u32,
}

#[cfg(feature = "semantic-policy")]
#[pymethods]
impl PySemanticCompletedTextAction {
    #[getter]
    fn source_slot(&self) -> u32 {
        self.source_slot
    }
    #[getter]
    fn token_id(&self) -> u32 {
        self.token_id
    }
}

#[cfg(feature = "semantic-policy")]
#[pyclass(
    name = "SemanticCompletedDecodedEdit",
    module = "pyxlog._native",
    frozen
)]
pub(crate) struct PySemanticCompletedDecodedEdit {
    choices: [u32; 18],
    receipt: xlog_cuda::SemanticCompletedStepWitnessMaterial,
}

#[cfg(feature = "semantic-policy")]
#[pymethods]
impl PySemanticCompletedDecodedEdit {
    #[getter]
    fn action_class(&self) -> &'static str {
        match self.choices[0] {
            0 => "NO_EDIT",
            1 => "APPLY",
            _ => unreachable!("native action class is validated by the action law"),
        }
    }
    #[getter]
    fn opcode(&self) -> Option<u32> {
        (self.choices[1] != 0).then_some(self.choices[1])
    }
    #[getter]
    fn target_handle(&self) -> Option<u32> {
        (self.choices[2] != 0).then_some(self.choices[2])
    }
    #[getter]
    fn operands(&self) -> [Option<u32>; 4] {
        std::array::from_fn(|index| {
            let value = self.choices[3 + index];
            (value != 0).then_some(value)
        })
    }
    #[getter]
    fn bindings(&self) -> [Option<u32>; 4] {
        std::array::from_fn(|index| {
            let value = self.choices[7 + index];
            (value != 0).then_some(value)
        })
    }
    #[getter]
    fn qualifier_bundle(&self) -> Option<u32> {
        (self.choices[11] != 0).then_some(self.choices[11])
    }
    #[getter]
    fn guard_descriptor(&self) -> Option<u32> {
        (self.choices[12] != 0).then_some(self.choices[12])
    }
    #[getter]
    fn edges(&self) -> [Option<u32>; 4] {
        std::array::from_fn(|index| {
            let value = self.choices[13 + index];
            (value != 0).then_some(value)
        })
    }
    #[getter]
    fn leaf_payload(&self) -> Option<u32> {
        (self.choices[17] != 0).then_some(self.choices[17])
    }
    #[getter]
    fn decode_receipt(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.receipt)
    }
}

#[cfg(feature = "semantic-policy")]
#[pyclass(
    name = "SemanticCompletedActionLane",
    module = "pyxlog._native",
    frozen
)]
pub(crate) struct PySemanticCompletedActionLane {
    slot: usize,
    inner: xlog_cuda::SemanticCompletedActionLaneMaterial,
}

#[cfg(feature = "semantic-policy")]
#[pymethods]
impl PySemanticCompletedActionLane {
    #[getter]
    fn slot(&self) -> usize {
        self.slot
    }
    #[getter]
    fn decoded_text_actions(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        let actions = self
            .inner
            .text_actions
            .iter()
            .copied()
            .map(|(source_slot, token_id)| {
                Py::new(
                    py,
                    PySemanticCompletedTextAction {
                        source_slot,
                        token_id,
                    },
                )
            })
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, actions).map(Bound::unbind)
    }
    #[getter]
    fn decoded_edit_actions(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        let actions = self
            .inner
            .edit_actions
            .iter()
            .copied()
            .zip(self.inner.hard_decode_receipts.iter().cloned())
            .map(|(choices, receipt)| {
                Py::new(py, PySemanticCompletedDecodedEdit { choices, receipt })
            })
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, actions).map(Bound::unbind)
    }
    #[getter]
    fn admitted(&self) -> bool {
        self.inner.admitted
    }
    #[getter]
    fn refusal_scope(&self) -> Option<(&'static str, usize)> {
        (!self.inner.admitted).then_some(("SPECIFIC", self.slot))
    }
    #[getter]
    fn refusal_reason(&self) -> Option<&'static str> {
        self.inner.refusal_reason
    }
    #[getter]
    fn admission(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.inner.admission)
    }
    #[getter]
    fn hard_decode_receipts(
        &self,
        py: Python<'_>,
    ) -> PyResult<(
        Py<PySemanticCompletedMaterial>,
        Py<PySemanticCompletedMaterial>,
    )> {
        Ok((
            completed_action_material(py, &self.inner.hard_decode_receipts[0])?,
            completed_action_material(py, &self.inner.hard_decode_receipts[1])?,
        ))
    }
}

#[cfg(feature = "semantic-policy")]
#[pyclass(
    name = "SemanticCompletedTheoryDelta",
    module = "pyxlog._native",
    frozen
)]
pub(crate) struct PySemanticCompletedTheoryDelta {
    inner: xlog_cuda::SemanticCompletedTheoryDeltaMaterial,
}

#[cfg(feature = "semantic-policy")]
#[pymethods]
impl PySemanticCompletedTheoryDelta {
    #[getter]
    fn kind(&self) -> &'static str {
        self.inner.kind
    }
    #[getter]
    fn delta(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.inner.delta)
    }
    #[getter]
    fn theory_generation(&self, py: Python<'_>) -> Py<PyBytes> {
        PyBytes::new(py, self.inner.theory_generation.as_bytes()).unbind()
    }
    #[getter]
    fn verdict(&self) -> &'static str {
        self.inner.verdict
    }
    #[getter]
    fn evidence(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.inner.evidence)
    }
    #[getter]
    fn lane(&self) -> u32 {
        self.inner.lane
    }
    #[getter]
    fn slot(&self) -> u32 {
        self.inner.slot
    }
}

#[cfg(feature = "semantic-policy")]
#[pyclass(name = "SemanticCompletedTaskFacts", module = "pyxlog._native", frozen)]
pub(crate) struct PySemanticCompletedTaskFacts {
    slot: usize,
    inner: xlog_cuda::SemanticTaskFacts,
    _metadata: Option<xlog_cuda::SemanticReplayMaterialReservation>,
    _selected_owner: Option<Arc<xlog_cuda::SemanticSelectedTaskFacts>>,
}

#[cfg(feature = "semantic-policy")]
#[pymethods]
impl PySemanticCompletedTaskFacts {
    #[getter]
    fn slot(&self) -> usize {
        self.slot
    }
    #[getter]
    fn truth_codes(&self, py: Python<'_>) -> PyResult<Option<Py<PyTuple>>> {
        (!self.inner.truth.is_empty())
            .then(|| PyTuple::new(py, &self.inner.truth).map(Bound::unbind))
            .transpose()
    }
    #[getter]
    fn truth_kinds(&self, py: Python<'_>) -> PyResult<Option<Py<PyTuple>>> {
        (!self.inner.truth.is_empty())
            .then(|| {
                PyTuple::new(
                    py,
                    self.inner
                        .truth
                        .iter()
                        .map(|value| value.map(completed_truth_kind)),
                )
                .map(Bound::unbind)
            })
            .transpose()
    }
    #[getter]
    fn correct(&self, py: Python<'_>) -> PyResult<Option<Py<PyTuple>>> {
        self.inner
            .correct
            .as_ref()
            .filter(|values| !values.is_empty())
            .map(|values| PyTuple::new(py, values).map(Bound::unbind))
            .transpose()
    }
    #[getter]
    fn attained(&self, py: Python<'_>) -> PyResult<Option<Py<PyTuple>>> {
        (!self.inner.attained.is_empty())
            .then(|| PyTuple::new(py, &self.inner.attained).map(Bound::unbind))
            .transpose()
    }
    #[getter]
    fn correct_count(&self) -> Option<u64> {
        self.inner
            .correct
            .as_ref()
            .filter(|values| !values.is_empty())
            .and_then(|values| values.iter().copied().sum())
    }
    #[getter]
    fn solves_expected_truths(&self) -> Option<bool> {
        self.correct_count().map(|_| self.inner.complete == 1)
    }
    #[getter]
    fn attained_count(&self) -> Option<u64> {
        (!self.inner.attained.is_empty())
            .then(|| self.inner.attained.iter().copied().sum())
            .flatten()
    }
    #[getter]
    fn all_goals_attained(&self) -> Option<bool> {
        self.inner
            .correct
            .is_none()
            .then(|| self.attained_count().map(|_| self.inner.complete == 1))
            .flatten()
    }
    #[getter]
    fn measured_work(&self) -> u64 {
        self.inner.c
    }
    #[getter]
    fn expected_g_bits(&self) -> u64 {
        self.inner.expected_g_bits
    }
    #[getter]
    fn expected_p_bits(&self) -> u64 {
        self.inner.expected_p_bits
    }
    #[getter]
    fn value_bits(&self) -> u64 {
        self.inner.value_bits
    }
    #[getter]
    fn query_kinds(&self, py: Python<'_>) -> PyResult<Option<Py<PyTuple>>> {
        (!self.inner.query_kinds.is_empty())
            .then(|| PyTuple::new(py, &self.inner.query_kinds).map(Bound::unbind))
            .transpose()
    }
    #[getter]
    fn query_masses_bits(&self, py: Python<'_>) -> PyResult<Option<Py<PyTuple>>> {
        (!self.inner.query_masses_bits.is_empty())
            .then(|| {
                PyTuple::new(
                    py,
                    self.inner
                        .query_masses_bits
                        .iter()
                        .map(|row| (row[0], row[1], row[2], row[3])),
                )
                .map(Bound::unbind)
            })
            .transpose()
    }
    #[getter]
    fn attainment_mass_bits(&self, py: Python<'_>) -> PyResult<Option<Py<PyTuple>>> {
        (!self.inner.attainment_mass_bits.is_empty())
            .then(|| PyTuple::new(py, &self.inner.attainment_mass_bits).map(Bound::unbind))
            .transpose()
    }
    #[getter]
    fn eligible(&self) -> bool {
        self.inner.eligible == 1
    }
}

#[cfg(feature = "semantic-policy")]
#[pyclass(
    name = "SemanticCompletedLaneOutcome",
    module = "pyxlog._native",
    frozen
)]
pub(crate) struct PySemanticCompletedLaneOutcome {
    slot: usize,
    inner: xlog_cuda::SemanticCompletedLaneOutcomeMaterial,
}

#[cfg(feature = "semantic-policy")]
#[pymethods]
impl PySemanticCompletedLaneOutcome {
    #[getter]
    fn slot(&self) -> usize {
        self.slot
    }
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.inner {
            xlog_cuda::SemanticCompletedLaneOutcomeMaterial::Executed(_) => "EXECUTED",
            xlog_cuda::SemanticCompletedLaneOutcomeMaterial::Refused(_) => "REFUSED",
        }
    }
    #[getter]
    fn truth_codes(&self, py: Python<'_>) -> PyResult<Option<Py<PyTuple>>> {
        match &self.inner {
            xlog_cuda::SemanticCompletedLaneOutcomeMaterial::Executed(truth) => {
                PyTuple::new(py, completed_point_truth_codes(truth))
                    .map(|value| Some(value.unbind()))
            }
            xlog_cuda::SemanticCompletedLaneOutcomeMaterial::Refused(_) => Ok(None),
        }
    }
    #[getter]
    fn truth_kinds(&self, py: Python<'_>) -> PyResult<Option<Py<PyTuple>>> {
        match &self.inner {
            xlog_cuda::SemanticCompletedLaneOutcomeMaterial::Executed(truth) => {
                PyTuple::new(py, completed_point_truth_kinds(truth))
                    .map(|value| Some(value.unbind()))
            }
            xlog_cuda::SemanticCompletedLaneOutcomeMaterial::Refused(_) => Ok(None),
        }
    }
    #[getter]
    fn refusal_kind(&self) -> Option<&'static str> {
        match &self.inner {
            xlog_cuda::SemanticCompletedLaneOutcomeMaterial::Executed(_) => None,
            xlog_cuda::SemanticCompletedLaneOutcomeMaterial::Refused(refusal) => {
                Some(refusal.canonical_kind())
            }
        }
    }
}

#[cfg(feature = "semantic-policy")]
#[pyclass(
    name = "SemanticCompletedTaskGround",
    module = "pyxlog._native",
    frozen
)]
pub(crate) struct PySemanticCompletedTaskGround {
    inner: xlog_cuda::SemanticCompletedTaskGroundMaterial,
}

#[cfg(feature = "semantic-policy")]
#[pymethods]
impl PySemanticCompletedTaskGround {
    #[getter]
    fn identity(&self, py: Python<'_>) -> Py<PyBytes> {
        PyBytes::new(py, self.inner.witness.identity.as_bytes()).unbind()
    }
    #[getter]
    fn witness(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.inner.witness)
    }
    #[getter]
    fn task_ground(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        let ground = &self.inner.ground;
        let mut bindings = Vec::with_capacity(ground.bindings().len());
        for binding in ground.bindings() {
            let measurement = binding
                .measurement
                .as_ref()
                .map(|measurement| {
                    (
                        PyBytes::new(py, measurement.metric_identity.as_bytes()),
                        PyBytes::new(py, measurement.comparator_identity.as_bytes()),
                        PyBytes::new(py, measurement.tolerance_identity.as_bytes()),
                        PyBytes::new(py, measurement.environment_identity.as_bytes()),
                    )
                        .into_pyobject(py)
                        .map(Bound::unbind)
                })
                .transpose()?;
            bindings.push(
                (
                    binding.query,
                    binding.observation_record,
                    PyBytes::new(py, binding.obligation_identity.as_bytes()),
                    PyBytes::new(py, binding.requirement_identity.as_bytes()),
                    PyBytes::new(py, binding.verifier_plan_identity.as_bytes()),
                    PyBytes::new(py, binding.acceptance_condition_identity.as_bytes()),
                    binding.receipt_family.name(),
                    measurement,
                )
                    .into_pyobject(py)?
                    .unbind(),
            );
        }
        let mut requirements = Vec::with_capacity(ground.requirements().len());
        for requirement in ground.requirements() {
            requirements.push(
                (
                    requirement.query,
                    PyTuple::new(py, requirement.required_goal_ordinals.iter().copied())?,
                    PyTuple::new(py, requirement.required_binding_ordinals.iter().copied())?,
                )
                    .into_pyobject(py)?
                    .unbind(),
            );
        }
        let kind = match ground {
            xlog_cuda::SemanticTaskGround::Logical => "logical",
            xlog_cuda::SemanticTaskGround::Coding { .. } => "coding",
        };
        Ok((
            kind,
            PyTuple::new(py, bindings)?,
            PyTuple::new(py, requirements)?,
        )
            .into_pyobject(py)?
            .unbind())
    }
    #[getter]
    fn scoring_law(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.inner.scoring_law)
    }
    #[getter]
    fn scoring_weights(&self) -> [u64; 6] {
        let scoring = self.inner.scoring;
        [
            scoring.correct_weight.into(),
            scoring.all_correct_weight.into(),
            scoring.work_weight.into(),
            scoring.improvement_weight.into(),
            scoring.refusal_weight.into(),
            scoring.spent_weight.into(),
        ]
    }
    #[getter]
    fn priority_levels(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        task_priority_levels_tuple(py, &self.inner.priority_levels)
    }
    #[getter]
    fn return_bound(&self) -> i64 {
        self.inner.return_bound
    }
    #[getter]
    fn structural_cost_descriptor(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        let descriptor = self.inner.structural_cost;
        Ok(
            (PyBytes::new(py, descriptor.unit.as_bytes()), descriptor.cap)
                .into_pyobject(py)?
                .unbind(),
        )
    }

    #[getter]
    fn task_identity(&self, py: Python<'_>) -> Py<PyBytes> {
        PyBytes::new(py, self.inner.task_identity.as_bytes()).unbind()
    }
    #[getter]
    fn query_identity(&self, py: Python<'_>) -> Py<PyBytes> {
        PyBytes::new(py, self.inner.content.query.as_bytes()).unbind()
    }
    #[getter]
    fn theory_program_identity(&self, py: Python<'_>) -> Py<PyBytes> {
        PyBytes::new(py, self.inner.content.theory_program.as_bytes()).unbind()
    }
    #[getter]
    fn expected_result_identity(&self, py: Python<'_>) -> Option<Py<PyBytes>> {
        self.inner
            .expected_truth
            .as_ref()
            .map(|_| PyBytes::new(py, self.inner.content.result.as_bytes()).unbind())
    }
    #[getter]
    fn initial_result_identity(&self, py: Python<'_>) -> Py<PyBytes> {
        PyBytes::new(py, self.inner.content.result.as_bytes()).unbind()
    }
    #[getter]
    fn base(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        completed_publication_identity(py, self.inner.base)
    }
    #[getter]
    fn expected_truth_codes(&self, py: Python<'_>) -> PyResult<Option<Py<PyTuple>>> {
        self.inner
            .expected_truth
            .as_ref()
            .map(|truth| PyTuple::new(py, completed_truth_codes(truth)).map(Bound::unbind))
            .transpose()
    }
    #[getter]
    fn expected_truth_kinds(&self, py: Python<'_>) -> PyResult<Option<Py<PyTuple>>> {
        self.inner
            .expected_truth
            .as_ref()
            .map(|truth| PyTuple::new(py, completed_truth_kinds(truth)).map(Bound::unbind))
            .transpose()
    }
    #[getter]
    fn base_truth_codes(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        PyTuple::new(py, completed_point_truth_codes(&self.inner.base_truth)).map(Bound::unbind)
    }
    #[getter]
    fn base_truth_kinds(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        PyTuple::new(py, completed_point_truth_kinds(&self.inner.base_truth)).map(Bound::unbind)
    }
    #[getter]
    fn semantic_goal_root(&self, py: Python<'_>) -> Py<PyBytes> {
        PyBytes::new(py, self.inner.goal.semantic_root.as_bytes()).unbind()
    }
    #[getter]
    fn authority_root(&self, py: Python<'_>) -> Py<PyBytes> {
        PyBytes::new(py, self.inner.goal.authority_root.as_bytes()).unbind()
    }
    #[getter]
    fn mandatory_links_root(&self, py: Python<'_>) -> Py<PyBytes> {
        PyBytes::new(py, self.inner.goal.mandatory_links_root.as_bytes()).unbind()
    }
    #[getter]
    fn constraints_root(&self, py: Python<'_>) -> Py<PyBytes> {
        PyBytes::new(py, self.inner.goal.constraints_root.as_bytes()).unbind()
    }
    #[getter]
    fn mandatory_link_count(&self) -> u64 {
        self.inner.goal.mandatory_link_count
    }
    #[getter]
    fn constraint_count(&self) -> u64 {
        self.inner.goal.constraint_count
    }
    #[getter]
    fn facts(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        let facts = self
            .inner
            .facts
            .iter()
            .cloned()
            .enumerate()
            .map(|(slot, inner)| {
                Py::new(
                    py,
                    PySemanticCompletedTaskFacts {
                        slot,
                        inner,
                        _metadata: None,
                        _selected_owner: None,
                    },
                )
            })
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, facts).map(Bound::unbind)
    }
    #[getter]
    fn lane_outcomes(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        let outcomes = self
            .inner
            .lane_outcomes
            .iter()
            .cloned()
            .enumerate()
            .map(|(lane, inner)| {
                Py::new(
                    py,
                    PySemanticCompletedLaneOutcome {
                        slot: lane + 1,
                        inner,
                    },
                )
            })
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, outcomes).map(Bound::unbind)
    }
}

#[cfg(feature = "semantic-policy")]
#[pyclass(
    name = "SemanticCompletedEditSolution",
    module = "pyxlog._native",
    frozen
)]
pub(crate) struct PySemanticCompletedEditSolution {
    inner: xlog_cuda::SemanticCompletedEditSolutionMaterial,
}

#[cfg(feature = "semantic-policy")]
#[pymethods]
impl PySemanticCompletedEditSolution {
    #[getter]
    fn identity(&self, py: Python<'_>) -> Py<PyBytes> {
        PyBytes::new(py, self.inner.witness.identity.as_bytes()).unbind()
    }
    #[getter]
    fn witness(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.inner.witness)
    }
    #[getter]
    fn selected_lane(&self) -> u64 {
        self.inner.lane
    }
    #[getter]
    fn component_begin(&self) -> u64 {
        self.inner.component_begin
    }
    #[getter]
    fn component_end(&self) -> u64 {
        self.inner.component_end
    }
    #[getter]
    fn edit_commands(&self) -> u64 {
        self.inner.structural_delta.edit_commands
    }
    #[getter]
    fn added_supports(&self) -> u64 {
        self.inner.structural_delta.added_supports
    }
    #[getter]
    fn defined_truth_changes(&self) -> u64 {
        self.inner.structural_delta.defined_truth_changes
    }
    #[getter]
    fn resulting_state_receipt(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.inner.resulting_state_receipt)
    }
}

#[cfg(feature = "semantic-policy")]
#[pyclass(
    name = "SemanticCompletedActionProjection",
    module = "pyxlog._native",
    frozen
)]
pub(crate) struct PySemanticCompletedActionProjection {
    inner: xlog_cuda::SemanticCompletedActionProjectionMaterial,
}

#[cfg(feature = "semantic-policy")]
#[pymethods]
impl PySemanticCompletedActionProjection {
    #[getter]
    fn owner(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.inner.owner)
    }
    #[getter]
    fn initial_prefill(&self, py: Python<'_>) -> PyResult<Option<Py<PySemanticCompletedMaterial>>> {
        self.inner
            .initial_prefill
            .as_ref()
            .map(|material| completed_action_material(py, material))
            .transpose()
    }
    #[getter]
    fn pre_action_checkpoint(
        &self,
        py: Python<'_>,
    ) -> PyResult<Option<Py<PySemanticCompletedMaterial>>> {
        self.inner
            .pre_action_checkpoint
            .as_ref()
            .map(|material| completed_action_material(py, material))
            .transpose()
    }
    #[getter]
    fn world_root(&self, py: Python<'_>) -> PyResult<Option<Py<PySemanticCompletedMaterial>>> {
        self.inner
            .world_root
            .as_ref()
            .map(|material| completed_action_material(py, material))
            .transpose()
    }
    #[getter]
    fn schema_generation(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.inner.schema_generation)
    }
    #[getter]
    fn engine_generation(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.inner.action_law)
    }
    #[getter]
    fn action_law(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.inner.action_law)
    }
    #[getter]
    fn edit_codebook(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.inner.edit_codebook)
    }
    #[getter]
    fn roster(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.inner.roster)
    }
    /// Original native pre-draw physical certificate, never a selected VJP bound.
    #[getter]
    fn estimator_bound(&self, py: Python<'_>) -> PyResult<Option<Py<PySemanticCompletedMaterial>>> {
        self.inner
            .estimator_bound
            .as_ref()
            .map(|material| completed_action_material(py, material))
            .transpose()
    }
    #[getter]
    fn predecessor_semantic_root_digest(&self, py: Python<'_>) -> Py<PyBytes> {
        PyBytes::new(py, self.inner.predecessor_semantic_root_digest.as_bytes()).unbind()
    }
    #[getter]
    fn theory_deltas(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        let deltas = self
            .inner
            .theory_deltas
            .iter()
            .cloned()
            .map(|inner| Py::new(py, PySemanticCompletedTheoryDelta { inner }))
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, deltas).map(Bound::unbind)
    }
    #[getter]
    fn predecessor(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        completed_publication_identity(py, self.inner.predecessor)
    }
    #[getter]
    fn successor(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        completed_publication_identity(py, self.inner.successor)
    }
    #[getter]
    fn result_identity(&self, py: Python<'_>) -> Py<PyBytes> {
        PyBytes::new(py, self.inner.result.identity.as_bytes()).unbind()
    }
    #[getter]
    fn result_material(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.inner.result)
    }
    #[getter]
    fn observation(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.inner.result)
    }
    #[getter]
    fn base_logical_digest(&self, py: Python<'_>) -> Py<PyBytes> {
        PyBytes::new(py, self.inner.predecessor.logical_digest.as_bytes()).unbind()
    }
    #[getter]
    fn successor_logical_digest(&self, py: Python<'_>) -> Py<PyBytes> {
        PyBytes::new(py, self.inner.successor.logical_digest.as_bytes()).unbind()
    }
    #[getter]
    fn proposal_ordinal(&self) -> u64 {
        self.inner.proposal
    }
    #[getter]
    fn stream_serial(&self) -> u64 {
        self.inner.stream_serial
    }
    #[getter]
    fn family_id(&self) -> u64 {
        self.inner.family_id
    }
    #[getter]
    fn action_law_generation(&self) -> u64 {
        self.inner.action_law_generation
    }
    #[getter]
    fn model_generation_serial(&self) -> u64 {
        self.inner.model_generation
    }
    #[getter]
    fn winner(&self) -> u64 {
        self.inner.winner
    }
    #[getter]
    fn actor_eligible(&self) -> bool {
        self.inner.actor_eligible
    }
    #[getter]
    fn total_return_bits(&self) -> u64 {
        self.inner.total_return_bits
    }
    #[getter]
    fn total_return(&self) -> f64 {
        f64::from_bits(self.inner.total_return_bits)
    }
    #[getter]
    fn batch_root(&self, py: Python<'_>) -> Py<PyBytes> {
        PyBytes::new(py, self.inner.batch_root.as_bytes()).unbind()
    }
    #[getter]
    fn batch_receipt(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.inner.batch_receipt)
    }
    #[getter]
    fn action_rng_base(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.inner.action_rng_base)
    }
    #[getter]
    fn action_rng_successor(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.inner.action_rng_successor)
    }
    #[getter]
    fn base_logical_state(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.inner.base_logical_state)
    }
    #[getter]
    fn successor_logical_state(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.inner.successor_logical_state)
    }
    #[getter]
    fn slot_zero_admission(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.inner.slot_zero_admission)
    }
    #[getter]
    fn slot_zero_admitted(&self) -> bool {
        true
    }
    #[getter]
    fn lanes(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        let lanes = self
            .inner
            .lanes
            .iter()
            .cloned()
            .enumerate()
            .map(|(lane, inner)| {
                Py::new(
                    py,
                    PySemanticCompletedActionLane {
                        slot: lane + 1,
                        inner,
                    },
                )
            })
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, lanes).map(Bound::unbind)
    }
    #[getter]
    fn components(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        let components = self
            .inner
            .components
            .iter()
            .cloned()
            .map(|inner| {
                Py::new(
                    py,
                    PySemanticCompletedActionComponent {
                        inner,
                        proposal: self.inner.proposal,
                        stream_serial: self.inner.stream_serial,
                        family_id: self.inner.family_id,
                        action_law_generation: self.inner.action_law_generation,
                        model_generation: self.inner.model_generation,
                    },
                )
            })
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, components).map(Bound::unbind)
    }
    #[getter]
    fn task_ground(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedTaskGround>> {
        Py::new(
            py,
            PySemanticCompletedTaskGround {
                inner: self.inner.task_ground.clone(),
            },
        )
    }
    #[getter]
    fn edit_solution(
        &self,
        py: Python<'_>,
    ) -> PyResult<Option<Py<PySemanticCompletedEditSolution>>> {
        self.inner
            .edit_solution
            .as_ref()
            .cloned()
            .map(|inner| Py::new(py, PySemanticCompletedEditSolution { inner }))
            .transpose()
    }
    #[getter]
    fn attempt_receipt(&self, py: Python<'_>) -> PyResult<Py<PySemanticCompletedMaterial>> {
        completed_action_material(py, &self.inner.attempt_receipt)
    }
}

fn scalar_type(code: u8) -> PyResult<ScalarType> {
    ScalarType::from_code(code)
        .ok_or_else(|| PyValueError::new_err(format!("invalid XLOG scalar type code {code}")))
}

fn parse_argument(code: u8, value: &Bound<'_, PyAny>) -> PyResult<SemanticArgument> {
    let scalar = scalar_type(code)?;
    if scalar == ScalarType::Bool {
        if !value.is_instance_of::<PyBool>() {
            return Err(PyTypeError::new_err(
                "semantic bool argument requires a Python bool",
            ));
        }
    } else if !value.is_instance_of::<PyInt>() || value.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "semantic numeric bits and symbol IDs require a Python int, excluding bool",
        ));
    }
    Ok(match scalar {
        ScalarType::U32 => SemanticArgument::U32(value.extract()?),
        ScalarType::U64 => SemanticArgument::U64(value.extract()?),
        ScalarType::I32 => SemanticArgument::I32(value.extract()?),
        ScalarType::I64 => SemanticArgument::I64(value.extract()?),
        ScalarType::F32 => SemanticArgument::F32Bits(value.extract()?),
        ScalarType::F64 => SemanticArgument::F64Bits(value.extract()?),
        ScalarType::Bool => SemanticArgument::Bool(value.extract()?),
        ScalarType::Symbol => SemanticArgument::Symbol(value.extract()?),
    })
}

fn parse_admission(
    py: Python<'_>,
    predicates: Vec<PredicateInput>,
    records: Vec<RecordInput>,
    supports: Vec<SupportInput>,
) -> PyResult<SemanticAdmissionRecords> {
    let predicates = predicates
        .into_iter()
        .map(|(predicate, role, columns, key_columns)| {
            let role = match role.as_str() {
                "statement" => SemanticRecordRole::Statement,
                "qualifier" => SemanticRecordRole::Qualifier,
                "provenance" => SemanticRecordRole::Provenance,
                "source" => SemanticRecordRole::Source,
                "context" => SemanticRecordRole::Context,
                "scope" => SemanticRecordRole::Scope,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "invalid semantic record role {role:?}"
                    )))
                }
            };
            let mut labels = Vec::with_capacity(columns.len());
            let columns = columns
                .into_iter()
                .map(|(name, code, label)| {
                    labels.push(label);
                    Ok((name, scalar_type(code)?))
                })
                .collect::<PyResult<Vec<_>>>()?;
            let mut schema = Schema::new(columns)
                .with_sort_labels(labels)
                .map_err(val_err)?;
            schema.key_columns = key_columns;
            Ok(SemanticPredicateRecord {
                predicate: RelId(predicate),
                role,
                schema,
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let records = records
        .into_iter()
        .map(|(predicate, arguments, qualifiers)| {
            Ok(SemanticTypedRecord {
                predicate: RelId(predicate),
                arguments: arguments
                    .into_iter()
                    .map(|(code, value)| parse_argument(code, value.bind(py)))
                    .collect::<PyResult<Vec<_>>>()?,
                qualifiers,
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let supports = supports
        .into_iter()
        .map(
            |(statement, polarity, provenance, source, context, scope)| {
                Ok(SemanticSupportRecord {
                    statement,
                    polarity: match polarity.as_str() {
                        "pro" => SemanticPolarity::Pro,
                        "contra" => SemanticPolarity::Contra,
                        _ => {
                            return Err(PyValueError::new_err(format!(
                                "invalid semantic support polarity {polarity:?}"
                            )))
                        }
                    },
                    provenance,
                    source,
                    context,
                    scope,
                })
            },
        )
        .collect::<PyResult<Vec<_>>>()?;
    Ok(SemanticAdmissionRecords {
        predicates,
        records,
        supports,
    })
}
