use dart::async_f2::{
    predict_art1_batch_sharded, predict_fuzzy_batch_sharded, seeded_order, select_winner_sharded,
    train_art1_sharded, train_fuzzy_sharded, ShardedConfig,
};
use dart::{Art1, ArtConfig, Category, FuzzyArt, InputVector, SplitMix64};

#[test]
fn art1_training_and_batch_predict_are_bit_exact_across_thread_counts() {
    let mut rng = SplitMix64::new(2026);
    let patterns: Vec<Vec<u8>> = (0..120)
        .map(|_| (0..24).map(|_| (rng.next_u64() & 1) as u8).collect())
        .collect();
    let cfg = ArtConfig::new(0.7, 0.001, 1.0, 128, 2026).unwrap();

    let mut base = Art1::new(cfg.clone()).unwrap();
    let base_results: Vec<_> = patterns
        .iter()
        .map(|p| base.train_binary(p).unwrap())
        .collect();
    let base_pred: Vec<_> = patterns
        .iter()
        .map(|p| base.predict_binary(p).unwrap())
        .collect();

    for threads in [1usize, 2, 4, 8] {
        for min_shard in [1usize, 4, 16] {
            let scfg = ShardedConfig::new(threads, min_shard).unwrap();
            let mut net = Art1::new(cfg.clone()).unwrap();
            let results: Vec<_> = patterns
                .iter()
                .map(|p| {
                    let v = InputVector::from_binary(p.clone()).unwrap();
                    train_art1_sharded(&mut net, &v, scfg).unwrap()
                })
                .collect();
            assert_eq!(results, base_results);
            assert_eq!(net.categories(), base.categories());
            assert_eq!(
                predict_art1_batch_sharded(&net, &patterns, scfg).unwrap(),
                base_pred
            );
        }
    }
}

#[test]
fn fuzzy_art_training_and_batch_predict_are_bit_exact_across_thread_counts() {
    let mut rng = SplitMix64::new(9001);
    let patterns: Vec<Vec<f64>> = (0..120)
        .map(|_| (0..12).map(|_| rng.next_f64()).collect())
        .collect();
    let cfg = ArtConfig::new(0.75, 0.001, 0.8, 128, 9001).unwrap();

    let mut base = FuzzyArt::new(cfg.clone()).unwrap();
    let base_results: Vec<_> = patterns
        .iter()
        .map(|p| base.train_raw(p).unwrap())
        .collect();
    let base_pred: Vec<_> = patterns
        .iter()
        .map(|p| base.predict_raw(p).unwrap())
        .collect();

    for threads in [1usize, 2, 4, 8] {
        for min_shard in [1usize, 4, 16] {
            let scfg = ShardedConfig::new(threads, min_shard).unwrap();
            let mut net = FuzzyArt::new(cfg.clone()).unwrap();
            let results: Vec<_> = patterns
                .iter()
                .map(|p| {
                    let v = InputVector::complement_encode(p).unwrap();
                    train_fuzzy_sharded(&mut net, &v, scfg).unwrap()
                })
                .collect();
            assert_eq!(results, base_results);
            assert_eq!(net.categories(), base.categories());
            assert_eq!(
                predict_fuzzy_batch_sharded(&net, &patterns, scfg).unwrap(),
                base_pred
            );
        }
    }
}

#[test]
fn tie_breaking_prefers_lowest_category_id_under_any_storage_order() {
    let cats: Vec<Category> = (0..12)
        .map(|id| Category::new_committed(id, vec![1.0, 1.0, 0.0, 0.0]).unwrap())
        .collect();
    let probe = [1.0, 1.0, 1.0, 0.0];
    let norm: f64 = probe.iter().sum();

    for seed in [1u64, 7, 42, 99, 1234] {
        let order = seeded_order(cats.len(), seed);
        let shuffled: Vec<Category> = order.into_iter().map(|i| cats[i].clone()).collect();
        for threads in [1usize, 2, 4, 8] {
            let (win, resets) = select_winner_sharded(
                &shuffled,
                &probe,
                norm,
                0.001,
                0.5,
                ShardedConfig::new(threads, 1).unwrap(),
            );
            let win = win.expect("expected tie-break winner");
            assert_eq!(win.category_id, 0);
            assert_eq!(resets, 0);
        }
    }
}
