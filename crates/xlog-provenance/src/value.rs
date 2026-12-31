//! Typed scalar values, tuples, and lazily indexed relations for pure-CPU execution.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::Deref;
use std::sync::{Arc, RwLock};

use serde::Serialize;
use xlog_core::float_order::{f32_total_order_key, f64_total_order_key};
use xlog_core::{symbol, Result, ScalarType, Schema, XlogError};
use xlog_ir::ConstValue;
use xlog_logic::ast::Term;

/// A typed scalar value matching [`xlog_core::ScalarType`] 1-to-1.
///
/// Floating-point equality, hashing, and total ordering use
/// [`xlog_core::float_order`] so CPU deduplication, join keys, and ordering
/// match XLOG's canonical IEEE-754 total order bit-for-bit.
#[derive(Debug, Clone, Copy, Serialize)]
pub enum ScalarValue {
    /// Boolean scalar.
    Bool(bool),
    /// Unsigned 32-bit integer.
    U32(u32),
    /// Signed 32-bit integer.
    I32(i32),
    /// Unsigned 64-bit integer.
    U64(u64),
    /// Signed 64-bit integer.
    I64(i64),
    /// 32-bit IEEE-754 float.
    F32(f32),
    /// 64-bit IEEE-754 float.
    F64(f64),
    /// Interned symbol identifier from [`xlog_core::symbol`].
    Symbol(u32),
}

impl ScalarValue {
    /// Intern `text` in [`xlog_core::symbol`] and return a [`ScalarValue::Symbol`].
    pub fn symbol(text: &str) -> Self {
        Self::Symbol(symbol::intern(text))
    }

    /// Look up an already-interned symbol in [`xlog_core::symbol`] without interning `text`.
    ///
    /// Returns `None` if `text` is not currently registered, avoiding unbounded
    /// growth of the global symbol registry on read-only queries.
    /// Note: [`ScalarValue::Symbol`] compares and orders by integer ID, not UTF-8 order.
    pub fn lookup_symbol(text: &str) -> Option<Self> {
        symbol::lookup(text).map(Self::Symbol)
    }

    /// Resolve a symbol value back to its interned string text.
    pub fn as_symbol_str(self) -> Option<String> {
        match self {
            Self::Symbol(id) => Some(symbol::resolve(id)),
            _ => None,
        }
    }

    /// Return the [`ScalarType`] of this value.
    pub const fn scalar_type(self) -> ScalarType {
        match self {
            Self::Bool(_) => ScalarType::Bool,
            Self::U32(_) => ScalarType::U32,
            Self::I32(_) => ScalarType::I32,
            Self::U64(_) => ScalarType::U64,
            Self::I64(_) => ScalarType::I64,
            Self::F32(_) => ScalarType::F32,
            Self::F64(_) => ScalarType::F64,
            Self::Symbol(_) => ScalarType::Symbol,
        }
    }

    /// Return the default zero value for a [`ScalarType`] (used by outer joins).
    pub const fn zero_for_type(ty: ScalarType) -> Self {
        match ty {
            ScalarType::Bool => Self::Bool(false),
            ScalarType::U32 => Self::U32(0),
            ScalarType::I32 => Self::I32(0),
            ScalarType::U64 => Self::U64(0),
            ScalarType::I64 => Self::I64(0),
            ScalarType::F32 => Self::F32(0.0),
            ScalarType::F64 => Self::F64(0.0),
            ScalarType::Symbol => Self::Symbol(0),
        }
    }

    /// Convert an IR [`ConstValue`] into a [`ScalarValue`].
    pub fn from_const(value: &ConstValue) -> Self {
        match value {
            ConstValue::Bool(v) => Self::Bool(*v),
            ConstValue::U32(v) => Self::U32(*v),
            ConstValue::I32(v) => Self::I32(*v),
            ConstValue::U64(v) => Self::U64(*v),
            ConstValue::I64(v) => Self::I64(*v),
            ConstValue::F32(v) => Self::F32(*v),
            ConstValue::F64(v) => Self::F64(*v),
            ConstValue::Symbol(s) => Self::Symbol(symbol::intern(s)),
        }
    }

    /// Coerce this value to `target` when compatible (for example integer literal
    /// widths or explicit casts), failing closed on out-of-range or invalid conversions.
    pub fn coerce_to(self, target: ScalarType) -> Result<Self> {
        if self.scalar_type() == target {
            return Ok(self);
        }
        match (self, target) {
            (Self::I64(v), ScalarType::U32) => u32::try_from(v)
                .map(Self::U32)
                .map_err(|_| XlogError::Type(format!("i64 {v} out of range for u32"))),
            (Self::I64(v), ScalarType::I32) => i32::try_from(v)
                .map(Self::I32)
                .map_err(|_| XlogError::Type(format!("i64 {v} out of range for i32"))),
            (Self::I64(v), ScalarType::U64) => u64::try_from(v)
                .map(Self::U64)
                .map_err(|_| XlogError::Type(format!("i64 {v} out of range for u64"))),
            (Self::I64(v), ScalarType::F32) => Ok(Self::F32(v as f32)),
            (Self::I64(v), ScalarType::F64) => Ok(Self::F64(v as f64)),
            (Self::I64(v), ScalarType::Bool) => match v {
                0 => Ok(Self::Bool(false)),
                1 => Ok(Self::Bool(true)),
                _ => Err(XlogError::Type(format!("bool expects 0/1, got {v}"))),
            },
            (Self::I32(v), ScalarType::I64) => Ok(Self::I64(i64::from(v))),
            (Self::I32(v), ScalarType::U32) => u32::try_from(v)
                .map(Self::U32)
                .map_err(|_| XlogError::Type(format!("i32 {v} out of range for u32"))),
            (Self::I32(v), ScalarType::U64) => u64::try_from(v)
                .map(Self::U64)
                .map_err(|_| XlogError::Type(format!("i32 {v} out of range for u64"))),
            (Self::I32(v), ScalarType::F32) => Ok(Self::F32(v as f32)),
            (Self::I32(v), ScalarType::F64) => Ok(Self::F64(f64::from(v))),
            (Self::U32(v), ScalarType::U64) => Ok(Self::U64(u64::from(v))),
            (Self::U32(v), ScalarType::I64) => Ok(Self::I64(i64::from(v))),
            (Self::U32(v), ScalarType::I32) => i32::try_from(v)
                .map(Self::I32)
                .map_err(|_| XlogError::Type(format!("u32 {v} out of range for i32"))),
            (Self::U32(v), ScalarType::F32) => Ok(Self::F32(v as f32)),
            (Self::U32(v), ScalarType::F64) => Ok(Self::F64(f64::from(v))),
            (Self::U32(v), ScalarType::Symbol) => Ok(Self::Symbol(v)),
            (Self::U64(v), ScalarType::I64) => i64::try_from(v)
                .map(Self::I64)
                .map_err(|_| XlogError::Type(format!("u64 {v} out of range for i64"))),
            (Self::U64(v), ScalarType::U32) => u32::try_from(v)
                .map(Self::U32)
                .map_err(|_| XlogError::Type(format!("u64 {v} out of range for u32"))),
            (Self::U64(v), ScalarType::I32) => i32::try_from(v)
                .map(Self::I32)
                .map_err(|_| XlogError::Type(format!("u64 {v} out of range for i32"))),
            (Self::U64(v), ScalarType::F32) => Ok(Self::F32(v as f32)),
            (Self::U64(v), ScalarType::F64) => Ok(Self::F64(v as f64)),
            (Self::F32(v), ScalarType::F64) => Ok(Self::F64(f64::from(v))),
            (Self::F64(v), ScalarType::F32) => Ok(Self::F32(v as f32)),
            (Self::F32(v), ScalarType::I32) => Ok(Self::I32(v as i32)),
            (Self::F32(v), ScalarType::I64) => Ok(Self::I64(v as i64)),
            (Self::F32(v), ScalarType::U32) => Ok(Self::U32(v as u32)),
            (Self::F32(v), ScalarType::U64) => Ok(Self::U64(v as u64)),
            (Self::F64(v), ScalarType::I32) => Ok(Self::I32(v as i32)),
            (Self::F64(v), ScalarType::I64) => Ok(Self::I64(v as i64)),
            (Self::F64(v), ScalarType::U32) => Ok(Self::U32(v as u32)),
            (Self::F64(v), ScalarType::U64) => Ok(Self::U64(v as u64)),
            (Self::Bool(v), ScalarType::I32) => Ok(Self::I32(i32::from(v))),
            (Self::Bool(v), ScalarType::I64) => Ok(Self::I64(i64::from(v))),
            (Self::Bool(v), ScalarType::U32) => Ok(Self::U32(u32::from(v))),
            (Self::Bool(v), ScalarType::U64) => Ok(Self::U64(u64::from(v))),
            (Self::Symbol(id), ScalarType::U32) => Ok(Self::U32(id)),
            (val, dst) => Err(XlogError::Type(format!(
                "Cannot coerce {:?} to {:?}",
                val.scalar_type(),
                dst
            ))),
        }
    }

    /// Encode a parsed ground [`Term`] into a [`ScalarValue`] matching `scalar_type`,
    /// following [`xlog_logic::ground_term_encoding`] semantics.
    pub fn from_ground_term(term: &Term, scalar_type: ScalarType) -> Result<Self> {
        match (scalar_type, term) {
            (ScalarType::U32, Term::Integer(v)) => u32::try_from(*v)
                .map(Self::U32)
                .map_err(|_| XlogError::Type(format!("u32 out of range: {v}"))),
            (ScalarType::U64, Term::Integer(v)) => u64::try_from(*v)
                .map(Self::U64)
                .map_err(|_| XlogError::Type(format!("u64 out of range: {v}"))),
            (ScalarType::I32, Term::Integer(v)) => i32::try_from(*v)
                .map(Self::I32)
                .map_err(|_| XlogError::Type(format!("i32 out of range: {v}"))),
            (ScalarType::I64, Term::Integer(v)) => i64::try_from(*v)
                .map(Self::I64)
                .map_err(|_| XlogError::Type(format!("i64 out of range: {v}"))),
            (ScalarType::F32, Term::Float(v)) => Ok(Self::F32(*v as f32)),
            (ScalarType::F32, Term::Integer(v)) => Ok(Self::F32(*v as f32)),
            (ScalarType::F64, Term::Float(v)) => Ok(Self::F64(*v)),
            (ScalarType::F64, Term::Integer(v)) => Ok(Self::F64(*v as f64)),
            (ScalarType::Bool, Term::Integer(0)) => Ok(Self::Bool(false)),
            (ScalarType::Bool, Term::Integer(1)) => Ok(Self::Bool(true)),
            (ScalarType::Bool, Term::Integer(v)) => {
                Err(XlogError::Type(format!("bool expects 0/1, got {v}")))
            }
            (ScalarType::Bool, Term::Symbol(id)) => match symbol::resolve(*id).as_str() {
                "true" => Ok(Self::Bool(true)),
                "false" => Ok(Self::Bool(false)),
                other => Err(XlogError::Type(format!(
                    "Expected boolean symbol 'true' or 'false', got '{other}'"
                ))),
            },
            (ScalarType::Symbol, Term::Symbol(id)) => Ok(Self::Symbol(*id)),
            (ScalarType::Symbol, Term::String(s)) => Ok(Self::Symbol(symbol::intern(s))),
            (expected, actual) => Err(XlogError::Type(format!(
                "Type mismatch in fact: expected {expected:?}, got {actual:?}"
            ))),
        }
    }

    const fn discriminant_rank(self) -> u8 {
        match self {
            Self::Bool(_) => 0,
            Self::U32(_) => 1,
            Self::I32(_) => 2,
            Self::U64(_) => 3,
            Self::I64(_) => 4,
            Self::F32(_) => 5,
            Self::F64(_) => 6,
            Self::Symbol(_) => 7,
        }
    }
}

impl PartialEq for ScalarValue {
    fn eq(&self, other: &Self) -> bool {
        match (*self, *other) {
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::U32(a), Self::U32(b)) => a == b,
            (Self::I32(a), Self::I32(b)) => a == b,
            (Self::U64(a), Self::U64(b)) => a == b,
            (Self::I64(a), Self::I64(b)) => a == b,
            (Self::F32(a), Self::F32(b)) => f32_total_order_key(a) == f32_total_order_key(b),
            (Self::F64(a), Self::F64(b)) => f64_total_order_key(a) == f64_total_order_key(b),
            (Self::Symbol(a), Self::Symbol(b)) => a == b,
            _ => false,
        }
    }
}

impl Eq for ScalarValue {}

impl Hash for ScalarValue {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.discriminant_rank().hash(state);
        match *self {
            Self::Bool(v) => v.hash(state),
            Self::U32(v) => v.hash(state),
            Self::I32(v) => v.hash(state),
            Self::U64(v) => v.hash(state),
            Self::I64(v) => v.hash(state),
            Self::F32(v) => f32_total_order_key(v).hash(state),
            Self::F64(v) => f64_total_order_key(v).hash(state),
            Self::Symbol(v) => v.hash(state),
        }
    }
}

impl PartialOrd for ScalarValue {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ScalarValue {
    fn cmp(&self, other: &Self) -> Ordering {
        match (*self, *other) {
            (Self::Bool(a), Self::Bool(b)) => a.cmp(&b),
            (Self::U32(a), Self::U32(b)) => a.cmp(&b),
            (Self::I32(a), Self::I32(b)) => a.cmp(&b),
            (Self::U64(a), Self::U64(b)) => a.cmp(&b),
            (Self::I64(a), Self::I64(b)) => a.cmp(&b),
            (Self::F32(a), Self::F32(b)) => f32_total_order_key(a).cmp(&f32_total_order_key(b)),
            (Self::F64(a), Self::F64(b)) => f64_total_order_key(a).cmp(&f64_total_order_key(b)),
            (Self::Symbol(a), Self::Symbol(b)) => a.cmp(&b),
            (a, b) => a.discriminant_rank().cmp(&b.discriminant_rank()),
        }
    }
}

impl ScalarValue {
    /// Compare two scalar values in a cross-session deterministic order.
    ///
    /// Unlike [`Ord::cmp`] (which compares [`Self::Symbol`] by process-local
    /// intern ID for fast internal hashing/sorting), this method resolves
    /// symbols lexicographically by their text, matching GPU export ordering
    /// and ensuring canonical output and provenance truncation never depend on
    /// prior symbol-interning history.
    pub fn cmp_canonical(&self, other: &Self) -> Ordering {
        match (*self, *other) {
            (Self::Symbol(a), Self::Symbol(b)) => {
                if a == b {
                    return Ordering::Equal;
                }
                match (symbol::resolve_checked(a), symbol::resolve_checked(b)) {
                    (Some(sa), Some(sb)) => sa.cmp(&sb).then_with(|| a.cmp(&b)),
                    (Some(_), None) => Ordering::Less,
                    (None, Some(_)) => Ordering::Greater,
                    (None, None) => a.cmp(&b),
                }
            }
            _ => self.cmp(other),
        }
    }
}

impl fmt::Display for ScalarValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Bool(v) => write!(f, "{v}"),
            Self::U32(v) => write!(f, "{v}"),
            Self::I32(v) => write!(f, "{v}"),
            Self::U64(v) => write!(f, "{v}"),
            Self::I64(v) => write!(f, "{v}"),
            Self::F32(v) => write!(f, "{v}"),
            Self::F64(v) => write!(f, "{v}"),
            Self::Symbol(id) => write!(f, "{}", symbol::resolve(id)),
        }
    }
}

/// Three-valued truth status of a ground atom under Well-Founded / Founded FAEEL semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum TruthValue {
    /// Definitely true (present in the lower / founded extension `L`).
    True,
    /// Undefined / contested (absent from `L`, present in the upper / possible extension `U`).
    Undefined,
    /// Definitely false / unfounded (absent from `U`).
    False,
}

/// Compact immutable row of typed [`ScalarValue`] elements.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
pub struct Tuple(Box<[ScalarValue]>);

impl Tuple {
    /// Create a tuple from a vector of scalar values.
    pub fn new(values: Vec<ScalarValue>) -> Self {
        Self(values.into_boxed_slice())
    }

    /// Create an empty (0-arity) tuple.
    pub fn empty() -> Self {
        Self(Box::new([]))
    }

    /// Return the underlying slice of scalar values.
    pub fn as_slice(&self) -> &[ScalarValue] {
        &self.0
    }

    /// Consume the tuple and return an owned `Vec<ScalarValue>`.
    pub fn into_vec(self) -> Vec<ScalarValue> {
        self.0.into_vec()
    }

    /// Conservative host-memory footprint estimate for quota accounting.
    pub fn estimated_bytes(&self) -> u64 {
        (std::mem::size_of::<Self>() + self.0.len() * std::mem::size_of::<ScalarValue>()) as u64
    }

    /// Compare two tuples in cross-session canonical order (resolving
    /// [`ScalarValue::Symbol`] columns lexicographically by symbol text).
    pub fn cmp_canonical(&self, other: &Self) -> Ordering {
        for (a, b) in self.0.iter().zip(other.0.iter()) {
            let ord = a.cmp_canonical(b);
            if ord != Ordering::Equal {
                return ord;
            }
        }
        self.0.len().cmp(&other.0.len())
    }
}

impl Deref for Tuple {
    type Target = [ScalarValue];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl From<Vec<ScalarValue>> for Tuple {
    fn from(values: Vec<ScalarValue>) -> Self {
        Self::new(values)
    }
}

impl From<&[ScalarValue]> for Tuple {
    fn from(values: &[ScalarValue]) -> Self {
        Self(values.to_vec().into_boxed_slice())
    }
}

/// Key-column projection used for lazy hash indexes on [`CpuRelation`].
pub type JoinKey = Box<[ScalarValue]>;

/// Shared immutable per-key hash index built lazily on demand.
pub type JoinIndex = Arc<HashMap<JoinKey, Vec<Tuple>>>;

/// Typed set of tuples with lazy per-key-column hash indexes for fast DRed joins.
///
/// Lazy hash indexes use interior synchronization (`RwLock` + `Arc`) so copy-on-write
/// forks (`CpuSession::fork_cow`) can probe and populate indexes on untouched shared
/// relations without triggering row clones.
#[derive(Debug)]
pub struct CpuRelation {
    schema: Schema,
    rows: HashSet<Tuple>,
    /// Lazily populated hash indexes keyed by ordered key-column indices.
    /// Cleared whenever `rows` is mutated so stale rows are never served.
    key_indexes: RwLock<HashMap<Box<[usize]>, JoinIndex>>,
}

impl Clone for CpuRelation {
    fn clone(&self) -> Self {
        let key_indexes = self
            .key_indexes
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        Self {
            schema: self.schema.clone(),
            rows: self.rows.clone(),
            key_indexes: RwLock::new(key_indexes),
        }
    }
}

impl CpuRelation {
    /// Create an empty relation with the given schema.
    pub fn new(schema: Schema) -> Self {
        Self {
            schema,
            rows: HashSet::new(),
            key_indexes: RwLock::new(HashMap::new()),
        }
    }

    /// Create an empty 0-arity relation.
    pub fn empty_unit() -> Self {
        Self::new(Schema::new(Vec::new()))
    }

    /// Create a 0-arity unit relation containing the single empty tuple `{()}`.
    pub fn unit() -> Self {
        let mut rel = Self::empty_unit();
        rel.rows.insert(Tuple::empty());
        rel
    }

    /// Return the relation's schema.
    pub fn schema(&self) -> &Schema {
        &self.schema
    }

    /// Return the number of distinct tuples stored in this relation.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Return `true` when the relation contains no tuples.
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Return `true` when `tuple` is present in this relation.
    pub fn contains(&self, tuple: &[ScalarValue]) -> bool {
        if tuple.len() != self.schema.arity() {
            return false;
        }
        // Build temporary lookup tuple.
        let key = Tuple::from(tuple);
        self.rows.contains(&key)
    }

    /// Return `true` when owned `tuple` is present without cloning.
    pub fn contains_tuple(&self, tuple: &Tuple) -> bool {
        self.rows.contains(tuple)
    }

    /// Iterate over all tuples in arbitrary hash order.
    pub fn iter(&self) -> impl Iterator<Item = &Tuple> {
        self.rows.iter()
    }

    /// Return all tuples sorted in cross-session canonical deterministic order
    /// (with [`ScalarValue::Symbol`] columns ordered lexicographically by text).
    pub fn sorted_tuples(&self) -> Vec<Tuple> {
        let mut out: Vec<Tuple> = self.rows.iter().cloned().collect();
        out.sort_by(Tuple::cmp_canonical);
        out
    }

    /// Validate that `tuple` matches this relation's schema and insert it.
    /// Returns `Ok(true)` if the tuple was newly inserted.
    pub fn insert_checked(&mut self, tuple: Tuple) -> Result<bool> {
        self.validate_tuple(&tuple)?;
        let inserted = self.rows.insert(tuple);
        if inserted {
            self.clear_indexes();
        }
        Ok(inserted)
    }

    /// Insert a tuple already validated to match `self.schema`.
    pub fn insert_unchecked(&mut self, tuple: Tuple) -> bool {
        let inserted = self.rows.insert(tuple);
        if inserted {
            self.clear_indexes();
        }
        inserted
    }

    /// Remove `tuple` if present, returning `true` when removed.
    pub fn remove_tuple(&mut self, tuple: &Tuple) -> bool {
        let removed = self.rows.remove(tuple);
        if removed {
            self.clear_indexes();
        }
        removed
    }

    /// Clear all rows and cached indexes.
    pub fn clear(&mut self) {
        if !self.rows.is_empty() {
            self.rows.clear();
            self.clear_indexes();
        }
    }

    fn clear_indexes(&mut self) {
        self.key_indexes
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    /// Validate that `tuple` matches the relation's arity and column types.
    pub fn validate_tuple(&self, tuple: &[ScalarValue]) -> Result<()> {
        if tuple.len() != self.schema.arity() {
            return Err(XlogError::Type(format!(
                "Tuple arity mismatch: expected {}, got {}",
                self.schema.arity(),
                tuple.len()
            )));
        }
        for (idx, val) in tuple.iter().enumerate() {
            let expected = self.schema.column_type(idx).ok_or_else(|| {
                XlogError::Type(format!("Schema missing column type at index {idx}"))
            })?;
            if val.scalar_type() != expected {
                return Err(XlogError::Type(format!(
                    "Tuple column {idx} type mismatch: expected {expected:?}, got {:?}",
                    val.scalar_type()
                )));
            }
        }
        Ok(())
    }

    /// Conservative host-memory footprint estimate for quota enforcement.
    pub fn estimated_bytes(&self) -> u64 {
        let arity = self.schema.arity() as u64;
        let per_row = (std::mem::size_of::<Tuple>() as u64)
            .saturating_add(arity.saturating_mul(std::mem::size_of::<ScalarValue>() as u64))
            .saturating_add(16);
        let row_bytes = (self.rows.len() as u64).saturating_mul(per_row);
        let index_bytes: u64 = self
            .key_indexes
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|idx| {
                idx.values()
                    .map(|bucket| (bucket.len() as u64).saturating_mul(per_row))
                    .sum::<u64>()
            })
            .sum();
        row_bytes.saturating_add(index_bytes)
    }

    /// Return a cached hash index on `keys`, lazily populating it under shared read access.
    pub fn get_or_build_index(&self, keys: &[usize]) -> JoinIndex {
        {
            let guard = self.key_indexes.read().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = guard.get(keys) {
                return Arc::clone(existing);
            }
        }
        let mut map: HashMap<JoinKey, Vec<Tuple>> = HashMap::with_capacity(self.rows.len());
        for row in &self.rows {
            let key = extract_join_key(row, keys);
            map.entry(key).or_default().push(row.clone());
        }
        let built = Arc::new(map);
        let mut guard = self.key_indexes.write().unwrap_or_else(|e| e.into_inner());
        Arc::clone(
            guard
                .entry(keys.to_vec().into_boxed_slice())
                .or_insert(built),
        )
    }

    /// Return a reference to the backing row set.
    pub fn rows_set(&self) -> &HashSet<Tuple> {
        &self.rows
    }

    /// Clone the relation's schema and rows without copying lazy join index caches.
    ///
    /// Used for copy-on-write mutation isolation and DRed `R_old` set comparisons
    /// where cached join indexes are unnecessary.
    pub fn clone_rows_only(&self) -> Self {
        Self {
            schema: self.schema.clone(),
            rows: self.rows.clone(),
            key_indexes: RwLock::new(HashMap::new()),
        }
    }

    /// Compare two relations for exact tuple-set equality.
    pub fn set_eq(&self, other: &Self) -> bool {
        self.rows == other.rows
    }
}

/// Extract a join key slice from `row` according to `key_cols`.
pub fn extract_join_key(row: &[ScalarValue], key_cols: &[usize]) -> JoinKey {
    key_cols
        .iter()
        .map(|&col| row[col])
        .collect::<Vec<_>>()
        .into_boxed_slice()
}
