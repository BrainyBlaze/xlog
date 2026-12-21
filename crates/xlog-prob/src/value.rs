//! Canonical ground value type shared across `xlog-prob` provenance, WFS, and aggregates.

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
/// Canonical ground value used by probabilistic provenance.
pub enum Value {
    /// Signed 64-bit integer.
    I64(i64),
    /// IEEE-754 `f64` stored by its canonical bit representation.
    F64(u64),
    /// Interned symbol identifier.
    Symbol(u32),
    /// Source string value.
    String(String),
}

impl From<i64> for Value {
    fn from(v: i64) -> Self {
        Self::I64(v)
    }
}

impl From<u32> for Value {
    fn from(v: u32) -> Self {
        Self::Symbol(v)
    }
}

impl From<String> for Value {
    fn from(v: String) -> Self {
        Self::String(v)
    }
}
