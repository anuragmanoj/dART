use std::thread;

use crate::art1::{choice_score, fuzzy_and_norm, l1_norm, match_ratio, ranks_higher, Art1};
use crate::error::{ArtError, Result};
use crate::fuzzy_art::FuzzyArt;
use crate::types::{Category, InputVector, ResonanceResult, SplitMix64};

/// Upper bound on concurrent scoped workers to prevent thread exhaustion.
pub const MAX_SHARD_THREADS: usize = 64;

/// Splits `0..len` into `shards` contiguous ranges distributing remainders evenly.
pub(crate) fn shard_ranges(len: usize, shards: usize) -> Vec<(usize, usize)> {
    let count = shards.max(1).min(len.max(1));
    let base = len / count;
    let rem = len % count;
    let mut ranges = Vec::with_capacity(count);
    let mut start = 0usize;
    for i in 0..count {
        let size = base + usize::from(i < rem);
        let end = start + size;
        ranges.push((start, end));
        start = end;
    }
    ranges
}

/// Candidate evaluation produced by an F2 category shard.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct F2Candidate {
    /// Global slice index inside the network's category vector.
    pub slice_index: usize,
    /// Stable category identifier used for deterministic tie-breaking.
    pub category_id: usize,
    /// Choice function value `T_j(I)`.
    pub choice_score: f64,
    /// Vigilance match ratio `|I ^ w_j| / |I|`.
    pub match_score: f64,
}

/// Configuration controlling scoped F2 sharding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardedConfig {
    /// Maximum worker threads spawned inside `std::thread::scope`.
    pub threads: usize,
    /// Minimum categories assigned to each shard before spawning extra threads.
    pub min_categories_per_shard: usize,
}

impl Default for ShardedConfig {
    fn default() -> Self {
        Self {
            threads: 4,
            min_categories_per_shard: 16,
        }
    }
}

impl ShardedConfig {
    /// Constructs and validates a [`ShardedConfig`].
    pub fn new(threads: usize, min_categories_per_shard: usize) -> Result<Self> {
        let cfg = Self {
            threads,
            min_categories_per_shard,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates thread and shard-threshold constraints.
    pub fn validate(&self) -> Result<()> {
        if self.threads == 0 {
            return Err(ArtError::Validation(
                "threads must be greater than zero".to_string(),
            ));
        }
        if self.threads > MAX_SHARD_THREADS {
            return Err(ArtError::Validation(format!(
                "threads must be at most {MAX_SHARD_THREADS}, got {}",
                self.threads
            )));
        }
        if self.min_categories_per_shard == 0 {
            return Err(ArtError::Validation(
                "min_categories_per_shard must be greater than zero".to_string(),
            ));
        }
        Ok(())
    }
}

struct ShardOutcome {
    best_passing: Option<F2Candidate>,
    scores: Vec<(f64, usize)>,
}

/// Returns a deterministic permutation of `0..len` produced by `SplitMix64`.
pub fn seeded_order(len: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..len).collect();
    let mut rng = SplitMix64::new(seed);
    rng.shuffle(&mut order);
    order
}

/// Returns true if candidate `a` outranks `b` under `(choice_score desc, category_id asc)`.
#[inline]
pub fn is_better_candidate(a: &F2Candidate, b: &F2Candidate) -> bool {
    ranks_higher(a.choice_score, a.category_id, b.choice_score, b.category_id)
}

fn evaluate_shard(
    slice: &[Category],
    offset: usize,
    input: &[f64],
    input_norm: f64,
    alpha: f64,
    vigilance: f64,
) -> ShardOutcome {
    let mut scores = Vec::with_capacity(slice.len());
    let mut best_passing: Option<F2Candidate> = None;

    for (local_idx, cat) in slice.iter().enumerate() {
        let and_norm = fuzzy_and_norm(input, &cat.weight);
        let weight_norm = l1_norm(&cat.weight);
        let choice = choice_score(and_norm, weight_norm, alpha);
        let m_score = match_ratio(and_norm, input_norm, weight_norm);
        scores.push((choice, cat.id));

        if m_score >= vigilance {
            let cand = F2Candidate {
                slice_index: offset + local_idx,
                category_id: cat.id,
                choice_score: choice,
                match_score: m_score,
            };
            let replace = match best_passing {
                None => true,
                Some(ref current) => is_better_candidate(&cand, current),
            };
            if replace {
                best_passing = Some(cand);
            }
        }
    }

    ShardOutcome {
        best_passing,
        scores,
    }
}

fn reduce_outcomes(
    outcomes: &[ShardOutcome],
    total_categories: usize,
) -> (Option<F2Candidate>, usize) {
    let mut winner: Option<F2Candidate> = None;
    for outcome in outcomes {
        if let Some(cand) = outcome.best_passing {
            let replace = match winner {
                None => true,
                Some(ref current) => is_better_candidate(&cand, current),
            };
            if replace {
                winner = Some(cand);
            }
        }
    }

    match winner {
        None => (None, total_categories),
        Some(win) => {
            let reset_count = outcomes
                .iter()
                .flat_map(|o| o.scores.iter())
                .filter(|&&(s, cid)| ranks_higher(s, cid, win.choice_score, win.category_id))
                .count();
            (Some(win), reset_count)
        }
    }
}

/// Evaluates F2 categories across `std::thread::scope` shards with deterministic reduction.
///
/// The returned `(winner, reset_count)` matches sequential evaluation bit-for-bit
/// regardless of thread count, shard boundaries, or category storage order.
pub fn select_winner_sharded(
    categories: &[Category],
    input: &[f64],
    input_norm: f64,
    alpha: f64,
    vigilance: f64,
    cfg: ShardedConfig,
) -> (Option<F2Candidate>, usize) {
    if categories.is_empty() {
        return (None, 0);
    }

    let max_useful_threads = (categories.len() / cfg.min_categories_per_shard.max(1)).max(1);
    let effective_threads = cfg
        .threads
        .clamp(1, MAX_SHARD_THREADS)
        .min(max_useful_threads);

    if effective_threads <= 1 {
        let outcome = evaluate_shard(categories, 0, input, input_norm, alpha, vigilance);
        return reduce_outcomes(&[outcome], categories.len());
    }

    let ranges = shard_ranges(categories.len(), effective_threads);
    let outcomes: Vec<ShardOutcome> = thread::scope(|scope| {
        let mut pending = Vec::with_capacity(ranges.len());
        for (start, end) in ranges {
            let chunk = &categories[start..end];
            match thread::Builder::new().spawn_scoped(scope, move || {
                evaluate_shard(chunk, start, input, input_norm, alpha, vigilance)
            }) {
                Ok(handle) => pending.push(Ok(handle)),
                Err(_) => pending.push(Err(evaluate_shard(
                    chunk, start, input, input_norm, alpha, vigilance,
                ))),
            }
        }
        pending
            .into_iter()
            .map(|item| match item {
                Ok(h) => h.join().expect("F2 shard worker panicked"),
                Err(outcome) => outcome,
            })
            .collect()
    });

    reduce_outcomes(&outcomes, categories.len())
}

/// Evaluates a batch of validated dense `f64` patterns across scoped threads.
fn predict_dense_batch_sharded(
    categories: &[Category],
    expected_dim: Option<usize>,
    patterns: &[Vec<f64>],
    alpha: f64,
    vigilance: f64,
    threads: usize,
) -> Result<Vec<Option<ResonanceResult>>> {
    if let Some(expected) = expected_dim {
        for p in patterns {
            if p.len() != expected {
                return Err(ArtError::DimensionMismatch {
                    expected,
                    actual: p.len(),
                });
            }
        }
    }
    if patterns.is_empty() {
        return Ok(Vec::new());
    }
    let effective_threads = threads.clamp(1, MAX_SHARD_THREADS).min(patterns.len());
    let eval_chunk = |chunk: &[Vec<f64>]| -> Vec<Option<ResonanceResult>> {
        chunk
            .iter()
            .map(|p| {
                let norm = l1_norm(p);
                let out = evaluate_shard(categories, 0, p, norm, alpha, vigilance);
                let (win, reset_count) = reduce_outcomes(&[out], categories.len());
                win.map(|w| ResonanceResult {
                    category_id: w.category_id,
                    is_new: false,
                    match_score: w.match_score,
                    reset_count,
                })
            })
            .collect()
    };
    if effective_threads <= 1 || patterns.len() < 4 {
        return Ok(eval_chunk(patterns));
    }

    let ranges = shard_ranges(patterns.len(), effective_threads);
    let mut results = Vec::with_capacity(patterns.len());
    let chunk_results: Vec<Vec<Option<ResonanceResult>>> = thread::scope(|scope| {
        let mut pending = Vec::with_capacity(ranges.len());
        for (start, end) in ranges {
            let chunk = &patterns[start..end];
            match thread::Builder::new().spawn_scoped(scope, move || eval_chunk(chunk)) {
                Ok(handle) => pending.push(Ok(handle)),
                Err(_) => pending.push(Err(eval_chunk(chunk))),
            }
        }
        pending
            .into_iter()
            .map(|item| match item {
                Ok(h) => h.join().expect("batch prediction worker panicked"),
                Err(part) => part,
            })
            .collect()
    });
    for part in chunk_results {
        results.extend(part);
    }
    Ok(results)
}

/// Trains an [`Art1`] network using sharded F2 evaluation.
pub fn train_art1_sharded(
    net: &mut Art1,
    input: &InputVector,
    cfg: ShardedConfig,
) -> Result<ResonanceResult> {
    cfg.validate()?;
    input.validate()?;
    match input {
        InputVector::Binary(_) => {
            let dense = input.to_f64_vec();
            let norm = l1_norm(&dense);
            let alpha = net.config().choice_alpha;
            let vigilance = net.config().vigilance;
            net.train_dense_with(&dense, |cats| {
                let (win, resets) =
                    select_winner_sharded(cats, &dense, norm, alpha, vigilance, cfg);
                (
                    win.map(|w| (w.slice_index, w.category_id, w.match_score)),
                    resets,
                )
            })
        }
        InputVector::ComplementCoded(_) => Err(ArtError::Validation(
            "ART-1 requires InputVector::Binary".to_string(),
        )),
    }
}

/// Trains a [`FuzzyArt`] network using sharded F2 evaluation.
pub fn train_fuzzy_sharded(
    net: &mut FuzzyArt,
    input: &InputVector,
    cfg: ShardedConfig,
) -> Result<ResonanceResult> {
    cfg.validate()?;
    input.validate()?;
    match input {
        InputVector::ComplementCoded(dense) => {
            let norm = l1_norm(dense);
            let alpha = net.config().choice_alpha;
            let vigilance = net.config().vigilance;
            net.train_dense_with(dense, |cats| {
                let (win, resets) = select_winner_sharded(cats, dense, norm, alpha, vigilance, cfg);
                (
                    win.map(|w| (w.slice_index, w.category_id, w.match_score)),
                    resets,
                )
            })
        }
        InputVector::Binary(_) => Err(ArtError::Validation(
            "Fuzzy ART requires InputVector::ComplementCoded".to_string(),
        )),
    }
}

/// Predicts categories for a batch of raw binary ART-1 patterns across scoped threads.
pub fn predict_art1_batch_sharded(
    net: &Art1,
    patterns: &[Vec<u8>],
    cfg: ShardedConfig,
) -> Result<Vec<Option<ResonanceResult>>> {
    cfg.validate()?;
    let mut dense = Vec::with_capacity(patterns.len());
    for p in patterns {
        let vec = InputVector::from_binary(p.clone())?;
        dense.push(vec.to_f64_vec());
    }
    predict_dense_batch_sharded(
        net.categories(),
        net.dim(),
        &dense,
        net.config().choice_alpha,
        net.config().vigilance,
        cfg.threads,
    )
}

/// Predicts categories for a batch of raw continuous Fuzzy ART patterns across scoped threads.
pub fn predict_fuzzy_batch_sharded(
    net: &FuzzyArt,
    patterns: &[Vec<f64>],
    cfg: ShardedConfig,
) -> Result<Vec<Option<ResonanceResult>>> {
    cfg.validate()?;
    let mut dense = Vec::with_capacity(patterns.len());
    for p in patterns {
        let vec = InputVector::complement_encode(p)?;
        dense.push(vec.to_f64_vec());
    }
    predict_dense_batch_sharded(
        net.categories(),
        net.dim(),
        &dense,
        net.config().choice_alpha,
        net.config().vigilance,
        cfg.threads,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ArtConfig;

    #[test]
    fn sharded_config_validates_positive_bounds() {
        assert!(ShardedConfig::new(0, 1).is_err());
        assert!(ShardedConfig::new(2, 0).is_err());
        assert!(ShardedConfig::new(MAX_SHARD_THREADS + 1, 1).is_err());
        assert!(ShardedConfig::new(MAX_SHARD_THREADS, 1).is_ok());
        assert!(ShardedConfig::new(2, 1).is_ok());
    }

    #[test]
    fn sharded_matches_sequential_across_threads_and_shuffled_order() {
        let mut rng = SplitMix64::new(123);
        let cfg = ArtConfig::new(0.75, 0.001, 1.0, 64, 123).unwrap();
        let mut seq = Art1::new(cfg.clone()).unwrap();
        let mut sharded = Art1::new(cfg).unwrap();
        let sharded_cfg = ShardedConfig::new(4, 1).unwrap();

        for _ in 0..80 {
            let pat: Vec<u8> = (0..16).map(|_| (rng.next_u64() & 1) as u8).collect();
            let input = InputVector::from_binary(pat).unwrap();
            let r_seq = seq.train(&input).unwrap();
            let r_sharded = train_art1_sharded(&mut sharded, &input, sharded_cfg).unwrap();
            assert_eq!(r_seq, r_sharded);
        }
        assert_eq!(seq.categories(), sharded.categories());

        // Permute storage order and confirm lowest category_id still wins ties identically.
        let mut shuffled = seq.categories().to_vec();
        let order = seeded_order(shuffled.len(), 99);
        shuffled = order.into_iter().map(|i| shuffled[i].clone()).collect();
        let probe: Vec<f64> = vec![
            1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0,
        ];
        let norm = l1_norm(&probe);
        let (w1, r1) = select_winner_sharded(
            &shuffled,
            &probe,
            norm,
            0.001,
            0.75,
            ShardedConfig::new(1, 1).unwrap(),
        );
        let (w4, r4) = select_winner_sharded(
            &shuffled,
            &probe,
            norm,
            0.001,
            0.75,
            ShardedConfig::new(4, 1).unwrap(),
        );
        let (w_seq, r_seq) =
            crate::art1::select_winner_sequential(seq.categories(), &probe, norm, 0.001, 0.75);
        assert_eq!(
            w1.map(|w| (w.category_id, w.match_score)),
            w4.map(|w| (w.category_id, w.match_score))
        );
        assert_eq!(
            w4.map(|w| (w.category_id, w.match_score)),
            w_seq.map(|(_, id, s)| (id, s))
        );
        assert_eq!(r1, r4);
        assert_eq!(r4, r_seq);
    }

    #[test]
    fn sharded_fuzzy_batch_predict_matches_single_thread() {
        let mut rng = SplitMix64::new(77);
        let cfg = ArtConfig::new(0.75, 0.001, 1.0, 64, 77).unwrap();
        let mut net = FuzzyArt::new(cfg).unwrap();
        let mut raw_patterns = Vec::new();
        for _ in 0..40 {
            let pat: Vec<f64> = (0..8).map(|_| rng.next_f64()).collect();
            net.train_raw(&pat).unwrap();
            raw_patterns.push(pat);
        }
        let seq: Vec<_> = raw_patterns
            .iter()
            .map(|p| net.predict_raw(p).unwrap())
            .collect();
        let par =
            predict_fuzzy_batch_sharded(&net, &raw_patterns, ShardedConfig::new(4, 1).unwrap())
                .unwrap();
        assert_eq!(seq, par);
    }

    #[test]
    fn shard_ranges_distribute_remainder_evenly() {
        assert_eq!(shard_ranges(10, 3), vec![(0, 4), (4, 7), (7, 10)]);
        for &(start, end) in &shard_ranges(10, 3) {
            assert!(end - start >= 3);
        }
        assert_eq!(
            shard_ranges(5, 8),
            vec![(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
        );
    }
}
