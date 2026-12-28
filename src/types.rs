use crate::error::{ArtError, Result};

/// Maximum allowed deviation from `a_i + (1 - a_i) == 1.0` for complement-coded vectors.
pub const COMPLEMENT_TOLERANCE: f64 = 1e-9;

/// Hyperparameters and safety limits shared by ART-1 and Fuzzy ART engines.
#[derive(Debug, Clone, PartialEq)]
pub struct ArtConfig {
    /// Vigilance threshold `rho` in `[0.0, 1.0]`.
    pub vigilance: f64,
    /// Choice regularization constant `alpha > 0.0`.
    pub choice_alpha: f64,
    /// Learning rate `beta` in `(0.0, 1.0]`.
    pub learning_rate: f64,
    /// Hard upper bound on allocated categories.
    pub max_categories: usize,
    /// Deterministic seed used for ordering and synthetic fixtures.
    pub seed: u64,
}

impl Default for ArtConfig {
    fn default() -> Self {
        Self {
            vigilance: 0.75,
            choice_alpha: 0.001,
            learning_rate: 1.0,
            max_categories: 512,
            seed: 42,
        }
    }
}

impl ArtConfig {
    /// Constructs and validates an [`ArtConfig`].
    pub fn new(
        vigilance: f64,
        choice_alpha: f64,
        learning_rate: f64,
        max_categories: usize,
        seed: u64,
    ) -> Result<Self> {
        let cfg = Self {
            vigilance,
            choice_alpha,
            learning_rate,
            max_categories,
            seed,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates all numeric ranges and bounded-memory constraints.
    pub fn validate(&self) -> Result<()> {
        if !self.vigilance.is_finite() || !(0.0..=1.0).contains(&self.vigilance) {
            return Err(ArtError::Validation(format!(
                "vigilance must be finite and in [0, 1], got {}",
                self.vigilance
            )));
        }
        if !self.choice_alpha.is_finite() || self.choice_alpha <= 0.0 {
            return Err(ArtError::Validation(format!(
                "choice_alpha must be finite and > 0, got {}",
                self.choice_alpha
            )));
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 || self.learning_rate > 1.0
        {
            return Err(ArtError::Validation(format!(
                "learning_rate must be finite and in (0, 1], got {}",
                self.learning_rate
            )));
        }
        if self.max_categories == 0 {
            return Err(ArtError::Validation(
                "max_categories must be greater than zero".to_string(),
            ));
        }
        Ok(())
    }
}

/// Validated input representation for ART-1 and Fuzzy ART.
#[derive(Debug, Clone, PartialEq)]
pub enum InputVector {
    /// Binary vector with entries strictly in `{0, 1}`.
    Binary(Vec<u8>),
    /// Complement-coded vector `(a, 1 - a)` of length `2 * d` with entries in `[0.0, 1.0]`.
    ComplementCoded(Vec<f64>),
}

impl InputVector {
    /// Builds a validated binary input vector for ART-1.
    pub fn from_binary(values: Vec<u8>) -> Result<Self> {
        let vec = Self::Binary(values);
        vec.validate()?;
        Ok(vec)
    }

    /// Complement-encodes continuous values in `[0.0, 1.0]` into `(a, 1 - a)`.
    pub fn complement_encode(values: &[f64]) -> Result<Self> {
        if values.is_empty() {
            return Err(ArtError::EmptyInput);
        }
        let encoded_len = values.len().checked_mul(2).ok_or_else(|| {
            ArtError::Validation("input dimension overflow during complement encoding".to_string())
        })?;
        let mut encoded = Vec::new();
        encoded.try_reserve_exact(encoded_len).map_err(|_| {
            ArtError::Validation("input dimension exceeds allocation capacity".to_string())
        })?;
        for (index, &value) in values.iter().enumerate() {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(ArtError::InvalidValue { index, value });
            }
            encoded.push(value);
        }
        for &value in values {
            encoded.push(1.0 - value);
        }
        Ok(Self::ComplementCoded(encoded))
    }

    /// Wraps an already complement-coded vector after validating its invariants.
    pub fn from_complement_coded(values: Vec<f64>) -> Result<Self> {
        let vec = Self::ComplementCoded(values);
        vec.validate()?;
        Ok(vec)
    }

    /// Verifies non-emptiness, finiteness, bounds, and complement-coding invariants.
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Binary(values) => {
                if values.is_empty() {
                    return Err(ArtError::EmptyInput);
                }
                for (index, &value) in values.iter().enumerate() {
                    if value > 1 {
                        return Err(ArtError::InvalidValue {
                            index,
                            value: f64::from(value),
                        });
                    }
                }
                Ok(())
            }
            Self::ComplementCoded(values) => {
                if values.is_empty() {
                    return Err(ArtError::EmptyInput);
                }
                if values.len() % 2 != 0 {
                    return Err(ArtError::Validation(format!(
                        "complement-coded vector length must be even, got {}",
                        values.len()
                    )));
                }
                for (index, &value) in values.iter().enumerate() {
                    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                        return Err(ArtError::InvalidValue { index, value });
                    }
                }
                let half = values.len() / 2;
                for i in 0..half {
                    let sum = values[i] + values[half + i];
                    if (sum - 1.0).abs() > COMPLEMENT_TOLERANCE {
                        return Err(ArtError::Validation(format!(
                            "complement invariant violated at index {i}: {} + {} = {sum}",
                            values[i],
                            values[half + i]
                        )));
                    }
                }
                Ok(())
            }
        }
    }

    /// Returns the encoded dimensionality (`d` for binary, `2 * d` for complement-coded).
    pub fn dim(&self) -> usize {
        match self {
            Self::Binary(values) => values.len(),
            Self::ComplementCoded(values) => values.len(),
        }
    }

    /// Returns the L1 norm `sum_i x_i`.
    pub fn l1_norm(&self) -> f64 {
        match self {
            Self::Binary(values) => values.iter().map(|&v| f64::from(v)).sum(),
            Self::ComplementCoded(values) => values.iter().sum(),
        }
    }

    /// Converts the encoded vector to a dense `Vec<f64>`.
    pub fn to_f64_vec(&self) -> Vec<f64> {
        match self {
            Self::Binary(values) => values.iter().map(|&v| f64::from(v)).collect(),
            Self::ComplementCoded(values) => values.clone(),
        }
    }
}

/// Learned F2 category prototype stored by an ART network.
#[derive(Debug, Clone, PartialEq)]
pub struct Category {
    /// Stable monotonic identifier used for deterministic tie-breaking.
    pub id: usize,
    /// Prototype weight vector in `[0.0, 1.0]^dim`.
    pub weight: Vec<f64>,
    /// Whether this node has been committed to at least one pattern.
    pub committed: bool,
    /// Total number of training patterns matched to this category.
    pub match_count: u64,
}

impl Category {
    /// Allocates a validated newly committed category initialized to `weight`.
    pub fn new_committed(id: usize, weight: Vec<f64>) -> Result<Self> {
        let cat = Self {
            id,
            weight,
            committed: true,
            match_count: 1,
        };
        cat.validate()?;
        Ok(cat)
    }

    /// Validates that category weights are non-empty, finite, and in `[0.0, 1.0]`.
    pub fn validate(&self) -> Result<()> {
        if self.weight.is_empty() {
            return Err(ArtError::EmptyInput);
        }
        for (index, &value) in self.weight.iter().enumerate() {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(ArtError::InvalidValue { index, value });
            }
        }
        Ok(())
    }
}

/// Outcome of presenting a pattern to an ART engine.
#[derive(Debug, Clone, PartialEq)]
pub struct ResonanceResult {
    /// Winning category identifier.
    pub category_id: usize,
    /// True if a new category was allocated for this pattern.
    pub is_new: bool,
    /// Vigilance match ratio `|I ^ w_j| / |I|` (or `1.0` for new/zero-norm matches).
    pub match_score: f64,
    /// Number of candidate categories reset before resonance or allocation.
    pub reset_count: usize,
}

/// Deterministic `SplitMix64` pseudorandom number generator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Initializes the generator with a 64-bit seed.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generates the next pseudorandom `u64`.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Generates a uniformly distributed `f64` in `[0.0, 1.0)`.
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        (self.next_u64() >> 11) as f64 * SCALE
    }

    /// Generates an unbiased index in `0..bound` using rejection sampling.
    pub fn next_index(&mut self, bound: usize) -> usize {
        assert!(bound > 0, "bound must be greater than zero");
        let b = bound as u64;
        let threshold = b.wrapping_neg() % b;
        loop {
            let x = self.next_u64();
            if x >= threshold {
                return (x % b) as usize;
            }
        }
    }

    /// Shuffles `slice` in place using unbiased Fisher-Yates sampling.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        if slice.len() <= 1 {
            return;
        }
        for i in (1..slice.len()).rev() {
            let j = self.next_index(i + 1);
            slice.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_is_valid() {
        assert!(ArtConfig::default().validate().is_ok());
    }

    #[test]
    fn config_rejects_invalid_parameters() {
        assert!(ArtConfig::new(-0.01, 0.1, 1.0, 8, 1).is_err());
        assert!(ArtConfig::new(1.01, 0.1, 1.0, 8, 1).is_err());
        assert!(ArtConfig::new(f64::NAN, 0.1, 1.0, 8, 1).is_err());
        assert!(ArtConfig::new(0.5, 0.0, 1.0, 8, 1).is_err());
        assert!(ArtConfig::new(0.5, f64::INFINITY, 1.0, 8, 1).is_err());
        assert!(ArtConfig::new(0.5, 0.1, 0.0, 8, 1).is_err());
        assert!(ArtConfig::new(0.5, 0.1, 1.1, 8, 1).is_err());
        assert!(ArtConfig::new(0.5, 0.1, 1.0, 0, 1).is_err());
    }

    #[test]
    fn binary_input_validation() {
        let valid = InputVector::from_binary(vec![0, 1, 0, 1]).unwrap();
        assert_eq!(valid.dim(), 4);
        assert_eq!(valid.l1_norm(), 2.0);
        assert_eq!(InputVector::from_binary(vec![]), Err(ArtError::EmptyInput));
        assert!(matches!(
            InputVector::from_binary(vec![0, 2, 1]),
            Err(ArtError::InvalidValue { index: 1, .. })
        ));
    }

    #[test]
    fn complement_encoding_preserves_l1_norm() {
        let raw = [0.0, 0.25, 0.6, 1.0];
        let encoded = InputVector::complement_encode(&raw).unwrap();
        assert_eq!(encoded.dim(), raw.len() * 2);
        assert!((encoded.l1_norm() - raw.len() as f64).abs() <= 1e-12);
        assert!(encoded.validate().is_ok());

        assert_eq!(
            InputVector::complement_encode(&[]),
            Err(ArtError::EmptyInput)
        );
        assert!(InputVector::complement_encode(&[f64::NAN]).is_err());
        assert!(InputVector::complement_encode(&[-0.1]).is_err());
        assert!(InputVector::complement_encode(&[1.1]).is_err());
    }

    #[test]
    fn from_complement_coded_enforces_invariants() {
        assert!(InputVector::from_complement_coded(vec![0.3, 0.4, 0.7]).is_err());
        assert!(InputVector::from_complement_coded(vec![0.3, 0.4, 0.6, 0.6]).is_err());
        assert!(InputVector::from_complement_coded(vec![0.3, 0.7]).is_ok());
    }

    #[test]
    fn splitmix64_is_deterministic_and_bounded() {
        let mut a = SplitMix64::new(42);
        let mut b = SplitMix64::new(42);
        for _ in 0..32 {
            assert_eq!(a.next_u64(), b.next_u64());
            let f = a.next_f64();
            let _ = b.next_f64();
            assert!((0.0..1.0).contains(&f));
        }
        let mut items = [0, 1, 2, 3, 4, 5, 6, 7];
        let mut items_copy = items;
        a.shuffle(&mut items);
        b.shuffle(&mut items_copy);
        assert_eq!(items, items_copy);
    }

    #[test]
    fn category_new_committed_validates_weights() {
        assert!(Category::new_committed(0, vec![0.0, 0.5, 1.0]).is_ok());
        assert_eq!(
            Category::new_committed(0, vec![]),
            Err(ArtError::EmptyInput)
        );
        assert!(Category::new_committed(0, vec![f64::NAN]).is_err());
        assert!(Category::new_committed(0, vec![f64::INFINITY]).is_err());
        assert!(Category::new_committed(0, vec![-0.01]).is_err());
        assert!(Category::new_committed(0, vec![1.01]).is_err());
    }

    #[test]
    fn splitmix64_next_index_stays_in_bounds() {
        let mut rng = SplitMix64::new(7);
        for bound in [1usize, 2, 3, 7, 13] {
            for _ in 0..64 {
                assert!(rng.next_index(bound) < bound);
            }
        }
    }
}
