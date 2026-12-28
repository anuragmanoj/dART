use std::collections::HashSet;

use crate::error::{ArtError, Result};
use crate::types::{ArtConfig, Category, InputVector, ResonanceResult};

#[inline]
pub(crate) fn l1_norm(values: &[f64]) -> f64 {
    values.iter().sum()
}

#[inline]
pub(crate) fn fuzzy_and_norm(input: &[f64], weight: &[f64]) -> f64 {
    input
        .iter()
        .zip(weight.iter())
        .map(|(&a, &b)| a.min(b))
        .sum()
}

#[inline]
pub(crate) fn choice_score(and_norm: f64, weight_norm: f64, alpha: f64) -> f64 {
    let denom = alpha + weight_norm;
    if !and_norm.is_finite() || !denom.is_finite() || denom <= 0.0 {
        return 0.0;
    }
    let score = and_norm / denom;
    if score.is_finite() {
        score
    } else {
        0.0
    }
}

#[inline]
pub(crate) fn match_ratio(and_norm: f64, input_norm: f64, weight_norm: f64) -> f64 {
    if !and_norm.is_finite() || !input_norm.is_finite() || !weight_norm.is_finite() {
        return 0.0;
    }
    if input_norm == 0.0 {
        if weight_norm == 0.0 {
            1.0
        } else {
            0.0
        }
    } else {
        let ratio = and_norm / input_norm;
        if ratio.is_finite() {
            ratio
        } else {
            0.0
        }
    }
}

#[inline]
pub(crate) fn update_weight(weight: &mut [f64], input: &[f64], learning_rate: f64) {
    if (learning_rate - 1.0).abs() == 0.0 {
        for (w, &x) in weight.iter_mut().zip(input.iter()) {
            *w = w.min(x);
        }
    } else {
        let retain = 1.0 - learning_rate;
        for (w, &x) in weight.iter_mut().zip(input.iter()) {
            *w = learning_rate * w.min(x) + retain * *w;
        }
    }
}

#[inline]
pub(crate) fn ranks_higher(score_a: f64, id_a: usize, score_b: f64, id_b: usize) -> bool {
    match (score_a.is_finite(), score_b.is_finite()) {
        (true, true) => score_a > score_b || (score_a == score_b && id_a < id_b),
        (true, false) => true,
        (false, true) => false,
        (false, false) => id_a < id_b,
    }
}

/// Evaluates all categories sequentially and returns `(winner, reset_count)`.
///
/// The winner tuple is `(slice_index, category_id, match_score)`.
pub(crate) fn select_winner_sequential(
    categories: &[Category],
    input: &[f64],
    input_norm: f64,
    alpha: f64,
    vigilance: f64,
) -> (Option<(usize, usize, f64)>, usize) {
    if categories.is_empty() {
        return (None, 0);
    }

    let mut scores = Vec::with_capacity(categories.len());
    let mut best: Option<(usize, usize, f64, f64)> = None; // (slice_idx, id, choice, match_score)

    for (idx, cat) in categories.iter().enumerate() {
        let and_norm = fuzzy_and_norm(input, &cat.weight);
        let weight_norm = l1_norm(&cat.weight);
        let choice = choice_score(and_norm, weight_norm, alpha);
        let m_score = match_ratio(and_norm, input_norm, weight_norm);
        scores.push((choice, cat.id));

        if m_score >= vigilance {
            let replace = match best {
                None => true,
                Some((_, best_id, best_choice, _)) => {
                    ranks_higher(choice, cat.id, best_choice, best_id)
                }
            };
            if replace {
                best = Some((idx, cat.id, choice, m_score));
            }
        }
    }

    match best {
        None => (None, categories.len()),
        Some((idx, id, best_choice, m_score)) => {
            let reset_count = scores
                .iter()
                .filter(|&&(s, cid)| ranks_higher(s, cid, best_choice, id))
                .count();
            (Some((idx, id, m_score)), reset_count)
        }
    }
}

pub(crate) fn validate_state(
    config: &ArtConfig,
    dim: Option<usize>,
    categories: &[Category],
    require_even_dim: bool,
) -> Result<usize> {
    config.validate()?;
    if categories.len() > config.max_categories {
        return Err(ArtError::CapacityExceeded {
            max_categories: config.max_categories,
        });
    }
    match dim {
        None if !categories.is_empty() => {
            return Err(ArtError::Validation(
                "dim must be specified when loading non-empty categories".to_string(),
            ));
        }
        Some(0) => {
            return Err(ArtError::Validation(
                "dim must be greater than zero".to_string(),
            ));
        }
        Some(d) if require_even_dim && d % 2 != 0 => {
            return Err(ArtError::Validation(format!(
                "complement-coded dim must be even, got {d}"
            )));
        }
        _ => {}
    }

    let mut seen_ids = HashSet::with_capacity(categories.len());
    let mut next_id = 0usize;
    for cat in categories {
        cat.validate()?;
        if let Some(expected) = dim {
            if cat.weight.len() != expected {
                return Err(ArtError::DimensionMismatch {
                    expected,
                    actual: cat.weight.len(),
                });
            }
        }
        if !seen_ids.insert(cat.id) {
            return Err(ArtError::Validation(format!(
                "duplicate category id {}",
                cat.id
            )));
        }
        next_id = next_id.max(
            cat.id
                .checked_add(1)
                .ok_or_else(|| ArtError::Validation("category id overflow".to_string()))?,
        );
    }
    Ok(next_id)
}

pub(crate) fn check_or_set_dim(dim: &mut Option<usize>, actual: usize) -> Result<()> {
    match *dim {
        None => {
            *dim = Some(actual);
            Ok(())
        }
        Some(expected) if expected == actual => Ok(()),
        Some(expected) => Err(ArtError::DimensionMismatch { expected, actual }),
    }
}

pub(crate) fn check_dim(dim: Option<usize>, actual: usize) -> Result<()> {
    if let Some(expected) = dim {
        if expected != actual {
            return Err(ArtError::DimensionMismatch { expected, actual });
        }
    }
    Ok(())
}

/// Binary ART-1 clustering network (Carpenter & Grossberg, 1987).
#[derive(Debug, Clone)]
pub struct Art1 {
    config: ArtConfig,
    dim: Option<usize>,
    categories: Vec<Category>,
    next_id: usize,
}

impl Art1 {
    /// Creates an empty ART-1 network with validated configuration.
    pub fn new(config: ArtConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            dim: None,
            categories: Vec::new(),
            next_id: 0,
        })
    }

    /// Reconstructs an ART-1 network from persisted state after validating invariants.
    pub fn from_state(
        config: ArtConfig,
        dim: Option<usize>,
        categories: Vec<Category>,
    ) -> Result<Self> {
        let next_id = validate_state(&config, dim, &categories, false)?;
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

    /// Returns the input dimensionality once established.
    pub fn dim(&self) -> Option<usize> {
        self.dim
    }

    /// Returns the learned category prototypes.
    pub fn categories(&self) -> &[Category] {
        &self.categories
    }

    /// Presents a validated binary [`InputVector`] for training.
    pub fn train(&mut self, input: &InputVector) -> Result<ResonanceResult> {
        input.validate()?;
        match input {
            InputVector::Binary(_) => self.train_f64(&input.to_f64_vec()),
            InputVector::ComplementCoded(_) => Err(ArtError::Validation(
                "ART-1 requires InputVector::Binary".to_string(),
            )),
        }
    }

    /// Validates and trains on a raw binary slice of `{0, 1}` values.
    pub fn train_binary(&mut self, values: &[u8]) -> Result<ResonanceResult> {
        let input = InputVector::from_binary(values.to_vec())?;
        self.train_f64(&input.to_f64_vec())
    }

    /// Predicts the winning category for a binary [`InputVector`] without mutating weights.
    pub fn predict(&self, input: &InputVector) -> Result<Option<ResonanceResult>> {
        input.validate()?;
        match input {
            InputVector::Binary(_) => self.predict_f64(&input.to_f64_vec()),
            InputVector::ComplementCoded(_) => Err(ArtError::Validation(
                "ART-1 requires InputVector::Binary".to_string(),
            )),
        }
    }

    /// Predicts the winning category for a raw binary slice without mutating weights.
    pub fn predict_binary(&self, values: &[u8]) -> Result<Option<ResonanceResult>> {
        let input = InputVector::from_binary(values.to_vec())?;
        self.predict_f64(&input.to_f64_vec())
    }

    fn train_f64(&mut self, input: &[f64]) -> Result<ResonanceResult> {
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

    fn predict_f64(&self, input: &[f64]) -> Result<Option<ResonanceResult>> {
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
    fn art1_clusters_matching_and_resets_dissimilar_patterns() {
        let mut net = Art1::new(ArtConfig::new(0.75, 0.001, 1.0, 8, 1).unwrap()).unwrap();
        let r0 = net.train_binary(&[1, 1, 1, 0]).unwrap();
        assert_eq!(r0.category_id, 0);
        assert!(r0.is_new);

        let r1 = net.train_binary(&[1, 1, 1, 1]).unwrap();
        assert_eq!(r1.category_id, 0);
        assert!(!r1.is_new);
        assert_eq!(r1.match_score, 0.75);

        let r2 = net.train_binary(&[0, 0, 0, 1]).unwrap();
        assert_eq!(r2.category_id, 1);
        assert!(r2.is_new);
        assert_eq!(r2.reset_count, 1);

        let pred = net.predict_binary(&[1, 1, 1, 0]).unwrap().unwrap();
        assert_eq!(pred.category_id, 0);
        assert_eq!(net.categories()[0].match_count, 2);
    }

    #[test]
    fn art1_handles_zero_norm_and_capacity_limit() {
        let mut net = Art1::new(ArtConfig::new(0.9, 0.001, 1.0, 1, 1).unwrap()).unwrap();
        let first = net.train_binary(&[0, 0, 0]).unwrap();
        assert!(first.is_new);
        assert_eq!(first.match_score, 1.0);

        let second = net.train_binary(&[0, 0, 0]).unwrap();
        assert_eq!(second.category_id, 0);
        assert!(!second.is_new);

        let err = net.train_binary(&[1, 1, 1]).unwrap_err();
        assert_eq!(err, ArtError::CapacityExceeded { max_categories: 1 });
        assert_eq!(net.categories().len(), 1);
    }

    #[test]
    fn art1_rejects_wrong_variant_and_dimension_mismatch() {
        let mut net = Art1::new(ArtConfig::default()).unwrap();
        let cc = InputVector::complement_encode(&[0.2, 0.8]).unwrap();
        assert!(net.train(&cc).is_err());
        net.train_binary(&[1, 0, 1]).unwrap();
        assert_eq!(
            net.train_binary(&[1, 0]),
            Err(ArtError::DimensionMismatch {
                expected: 3,
                actual: 2
            })
        );
    }

    #[test]
    fn art1_zero_input_does_not_overwrite_nonzero_prototype() {
        let mut net = Art1::new(ArtConfig::new(0.9, 0.001, 1.0, 4, 1).unwrap()).unwrap();
        let r0 = net.train_binary(&[1, 1]).unwrap();
        assert_eq!(r0.category_id, 0);

        let r1 = net.train_binary(&[0, 0]).unwrap();
        assert_eq!(r1.category_id, 1);
        assert!(r1.is_new);
        assert_eq!(r1.reset_count, 1);
        assert_eq!(net.categories()[0].weight, vec![1.0, 1.0]);
        assert_eq!(net.categories()[1].weight, vec![0.0, 0.0]);

        let r2 = net.train_binary(&[0, 0]).unwrap();
        assert_eq!(r2.category_id, 1);
        assert!(!r2.is_new);
        assert_eq!(r2.match_score, 1.0);
    }
}
