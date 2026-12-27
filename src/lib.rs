//! Zero-dependency Adaptive Resonance Theory (ART-1 and Fuzzy ART) library.

pub mod art1;
pub mod async_f2;
pub mod error;
pub mod fuzzy_art;
pub mod json_io;
pub mod types;

pub use art1::Art1;
pub use async_f2::{
    predict_art1_batch_sharded, predict_fuzzy_batch_sharded, seeded_order, select_winner_sharded,
    train_art1_sharded, train_fuzzy_sharded, F2Candidate, ShardedConfig,
};
pub use error::{ArtError, Result};
pub use fuzzy_art::FuzzyArt;
pub use json_io::{parse_json, to_json, JsonValue};
pub use types::{
    ArtConfig, Category, InputVector, ResonanceResult, SplitMix64, COMPLEMENT_TOLERANCE,
};
