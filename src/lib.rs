//! Zero-dependency Adaptive Resonance Theory (ART-1 and Fuzzy ART) library.

pub mod error;
pub mod types;

pub use error::{ArtError, Result};
pub use types::{
    ArtConfig, Category, InputVector, ResonanceResult, SplitMix64, COMPLEMENT_TOLERANCE,
};
