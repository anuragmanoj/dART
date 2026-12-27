//! Zero-dependency Adaptive Resonance Theory (ART-1 and Fuzzy ART) library.

pub mod art1;
pub mod error;
pub mod fuzzy_art;
pub mod types;

pub use art1::Art1;
pub use error::{ArtError, Result};
pub use fuzzy_art::FuzzyArt;
pub use types::{
    ArtConfig, Category, InputVector, ResonanceResult, SplitMix64, COMPLEMENT_TOLERANCE,
};
