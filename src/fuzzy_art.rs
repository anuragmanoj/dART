use crate::art1::{
    check_dim, check_or_set_dim, l1_norm, select_winner_sequential, update_weight, validate_state,
};
use crate::error::{ArtError, Result};
use crate::types::{ArtConfig, Category, InputVector, ResonanceResult};

/// Complement-coded Fuzzy ART clustering network (Carpenter, Grossberg, & Rosen, 1991).
#[derive(Debug, Clone)]
pub struct FuzzyArt {
    config: ArtConfig,
    dim: Option<usize>,
    categories: Vec<Category>,
    next_id: usize,
}

impl FuzzyArt {
    /// Creates an empty Fuzzy ART network with validated configuration.
    pub fn new(config: ArtConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            dim: None,
            categories: Vec::new(),
            next_id: 0,
        })
    }

    /// Reconstructs a Fuzzy ART network from persisted state after validating invariants.
    pub fn from_state(
        config: ArtConfig,
        dim: Option<usize>,
        categories: Vec<Category>,
    ) -> Result<Self> {
        let next_id = validate_state(&config, dim, &categories, true)?;
        Ok(Self {
            config,
            dim,
            categories,
            next_id,
        })
    }

    /// Returns the network configuration.
    pub fn config(&self) -> &ArtConfig {
        &self.config
    }

    /// Returns the complement-coded input dimensionality (`2 * d`) once established.
    pub fn dim(&self) -> Option<usize> {
        self.dim
    }

    /// Returns the learned category prototypes.
    pub fn categories(&self) -> &[Category] {
        &self.categories
    }

    /// Presents a validated complement-coded [`InputVector`] for training.
    pub fn train(&mut self, input: &InputVector) -> Result<ResonanceResult> {
        input.validate()?;
        match input {
            InputVector::ComplementCoded(values) => self.train_encoded(values),
            InputVector::Binary(_) => Err(ArtError::Validation(
                "Fuzzy ART requires InputVector::ComplementCoded".to_string(),
            )),
        }
    }

    /// Complement-encodes a raw slice in `[0.0, 1.0]^d` and trains the network.
    pub fn train_raw(&mut self, values: &[f64]) -> Result<ResonanceResult> {
        let encoded = InputVector::complement_encode(values)?;
        self.train(&encoded)
    }

    /// Predicts the winning category for a complement-coded [`InputVector`] without mutating weights.
    pub fn predict(&self, input: &InputVector) -> Result<Option<ResonanceResult>> {
        input.validate()?;
        match input {
            InputVector::ComplementCoded(values) => self.predict_encoded(values),
            InputVector::Binary(_) => Err(ArtError::Validation(
                "Fuzzy ART requires InputVector::ComplementCoded".to_string(),
            )),
        }
    }

    /// Complement-encodes a raw slice in `[0.0, 1.0]^d` and predicts without mutating weights.
    pub fn predict_raw(&self, values: &[f64]) -> Result<Option<ResonanceResult>> {
        let encoded = InputVector::complement_encode(values)?;
        self.predict(&encoded)
    }

    fn train_encoded(&mut self, input: &[f64]) -> Result<ResonanceResult> {
        let input_norm = l1_norm(input);
        let alpha = self.config.choice_alpha;
        let vigilance = self.config.vigilance;
        self.train_dense_with(input, |cats| {
            select_winner_sequential(cats, input, input_norm, alpha, vigilance)
        })
    }

    pub(crate) fn train_dense_with<F>(
        &mut self,
        input: &[f64],
        selector: F,
    ) -> Result<ResonanceResult>
    where
        F: FnOnce(&[Category]) -> (Option<(usize, usize, f64)>, usize),
    {
        check_or_set_dim(&mut self.dim, input.len())?;
        let (winner, reset_count) = selector(&self.categories);

        match winner {
            Some((idx, category_id, match_score)) => {
                let cat = &mut self.categories[idx];
                update_weight(&mut cat.weight, input, self.config.learning_rate);
                cat.match_count = cat.match_count.saturating_add(1);
                Ok(ResonanceResult {
                    category_id,
                    is_new: false,
                    match_score,
                    reset_count,
                })
            }
            None => {
                if self.categories.len() >= self.config.max_categories {
                    return Err(ArtError::CapacityExceeded {
                        max_categories: self.config.max_categories,
                    });
                }
                let id = self.next_id;
                let cat = Category::new_committed(id, input.to_vec())?;
                self.next_id = id
                    .checked_add(1)
                    .ok_or_else(|| ArtError::Validation("category id overflow".to_string()))?;
                self.categories.push(cat);
                Ok(ResonanceResult {
                    category_id: id,
                    is_new: true,
                    match_score: 1.0,
                    reset_count,
                })
            }
        }
    }

    fn predict_encoded(&self, input: &[f64]) -> Result<Option<ResonanceResult>> {
        check_dim(self.dim, input.len())?;
        let input_norm = l1_norm(input);
        let (winner, reset_count) = select_winner_sequential(
            &self.categories,
            input,
            input_norm,
            self.config.choice_alpha,
            self.config.vigilance,
        );
        Ok(winner.map(|(_, category_id, match_score)| ResonanceResult {
            category_id,
            is_new: false,
            match_score,
            reset_count,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fuzzy_art_clusters_nearby_points_and_splits_distant_ones() {
        let mut net = FuzzyArt::new(ArtConfig::new(0.8, 0.001, 1.0, 16, 42).unwrap()).unwrap();
        let r0 = net.train_raw(&[0.1, 0.2]).unwrap();
        assert!(r0.is_new);
        assert_eq!(r0.category_id, 0);

        let r1 = net.train_raw(&[0.12, 0.22]).unwrap();
        assert!(!r1.is_new);
        assert_eq!(r1.category_id, 0);

        let r2 = net.train_raw(&[0.9, 0.85]).unwrap();
        assert!(r2.is_new);
        assert_eq!(r2.category_id, 1);
        assert_eq!(r2.reset_count, 1);
    }

    #[test]
    fn fuzzy_art_slow_learning_interpolates_weights() {
        let mut net = FuzzyArt::new(ArtConfig::new(0.5, 0.001, 0.5, 8, 1).unwrap()).unwrap();
        net.train_raw(&[0.8]).unwrap();
        let r1 = net.train_raw(&[0.4]).unwrap();
        assert_eq!(r1.category_id, 0);
        // w = 0.5 * min(0.4, 0.8) + 0.5 * 0.8 = 0.6; complement = 0.5 * min(0.6, 0.2) + 0.5 * 0.2 = 0.2
        let w = &net.categories()[0].weight;
        assert!((w[0] - 0.6).abs() <= 1e-12);
        assert!((w[1] - 0.2).abs() <= 1e-12);
    }

    #[test]
    fn fuzzy_art_predict_does_not_mutate_and_validates_variant() {
        let mut net = FuzzyArt::new(ArtConfig::new(0.95, 0.001, 1.0, 4, 1).unwrap()).unwrap();
        net.train_raw(&[0.2, 0.3]).unwrap();
        let before = net.categories().to_vec();
        assert!(net.predict_raw(&[0.9, 0.9]).unwrap().is_none());
        assert_eq!(net.categories(), before.as_slice());

        let bin = InputVector::from_binary(vec![1, 0]).unwrap();
        assert!(net.train(&bin).is_err());
    }
}
