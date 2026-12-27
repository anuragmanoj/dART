use std::fmt;

/// Convenience result alias using [`ArtError`].
pub type Result<T> = std::result::Result<T, ArtError>;

/// Errors returned by ART configuration, validation, training, and codec routines.
#[derive(Debug, Clone, PartialEq)]
pub enum ArtError {
    /// A configuration or domain invariant failed validation.
    Validation(String),
    /// An input vector contained no elements.
    EmptyInput,
    /// An element was non-finite or outside the allowed value range.
    InvalidValue { index: usize, value: f64 },
    /// An input vector or weight vector length did not match the model dimension.
    DimensionMismatch { expected: usize, actual: usize },
    /// All categories reset and the configured category ceiling was reached.
    CapacityExceeded { max_categories: usize },
    /// A JSON document could not be parsed or serialized.
    Json(String),
    /// An I/O operation failed.
    Io(String),
}

impl fmt::Display for ArtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Validation(msg) => write!(f, "validation error: {msg}"),
            Self::EmptyInput => f.write_str("input vector must not be empty"),
            Self::InvalidValue { index, value } => {
                write!(f, "invalid value {value} at index {index}")
            }
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Self::CapacityExceeded { max_categories } => {
                write!(f, "category capacity exceeded (max {max_categories})")
            }
            Self::Json(msg) => write!(f, "json error: {msg}"),
            Self::Io(msg) => write!(f, "io error: {msg}"),
        }
    }
}

impl std::error::Error for ArtError {}
