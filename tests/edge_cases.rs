use dart::{Art1, ArtConfig, ArtError, Category, FuzzyArt, InputVector, SplitMix64};

#[test]
fn vigilance_zero_merges_all_patterns_into_single_category() {
    let mut art1 = Art1::new(ArtConfig::new(0.0, 0.001, 1.0, 16, 1).unwrap()).unwrap();
    for pat in [[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 1, 1], [0, 0, 0, 0]] {
        let res = art1.train_binary(&pat).unwrap();
        assert_eq!(res.category_id, 0);
        assert_eq!(res.reset_count, 0);
    }
    assert_eq!(art1.categories().len(), 1);

    let mut fuzzy = FuzzyArt::new(ArtConfig::new(0.0, 0.001, 1.0, 16, 1).unwrap()).unwrap();
    for pat in [[0.0, 0.0], [1.0, 1.0], [0.2, 0.8], [0.9, 0.1]] {
        let res = fuzzy.train_raw(&pat).unwrap();
        assert_eq!(res.category_id, 0);
        assert_eq!(res.reset_count, 0);
    }
    assert_eq!(fuzzy.categories().len(), 1);
}

#[test]
fn vigilance_one_matches_subsets_in_art1_and_exact_points_in_fuzzy() {
    let mut art1 = Art1::new(ArtConfig::new(1.0, 0.001, 1.0, 16, 1).unwrap()).unwrap();
    assert!(art1.train_binary(&[1, 0, 1, 0]).unwrap().is_new);
    let repeat = art1.train_binary(&[1, 0, 1, 0]).unwrap();
    assert!(!repeat.is_new);
    assert_eq!(repeat.category_id, 0);
    assert_eq!(repeat.match_score, 1.0);
    let diff = art1.train_binary(&[1, 0, 1, 1]).unwrap();
    assert!(diff.is_new);
    assert_eq!(diff.category_id, 1);

    let mut subset_art1 = Art1::new(ArtConfig::new(1.0, 0.001, 1.0, 16, 1).unwrap()).unwrap();
    assert!(subset_art1.train_binary(&[1, 0, 1, 0]).unwrap().is_new);
    let subset = subset_art1.train_binary(&[1, 0, 0, 0]).unwrap();
    assert!(!subset.is_new);
    assert_eq!(subset.category_id, 0);
    assert_eq!(subset.match_score, 1.0);

    let mut fuzzy = FuzzyArt::new(ArtConfig::new(1.0, 0.001, 1.0, 16, 1).unwrap()).unwrap();
    assert!(fuzzy.train_raw(&[0.0, 1.0, 0.5]).unwrap().is_new);
    let same = fuzzy.train_raw(&[0.0, 1.0, 0.5]).unwrap();
    assert!(!same.is_new);
    assert_eq!(same.category_id, 0);
    assert_eq!(same.match_score, 1.0);
    assert!(fuzzy.train_raw(&[0.0, 1.0, 0.501]).unwrap().is_new);
}

#[test]
fn extreme_constant_vectors_and_zero_norm_patterns() {
    let mut fuzzy = FuzzyArt::new(ArtConfig::new(0.85, 0.001, 1.0, 8, 7).unwrap()).unwrap();
    let z = fuzzy.train_raw(&[0.0; 6]).unwrap();
    let o = fuzzy.train_raw(&[1.0; 6]).unwrap();
    assert_eq!(z.category_id, 0);
    assert_eq!(o.category_id, 1);
    assert!(o.is_new);
    assert_eq!(
        fuzzy.predict_raw(&[0.0; 6]).unwrap().unwrap().category_id,
        0
    );
    assert_eq!(
        fuzzy.predict_raw(&[1.0; 6]).unwrap().unwrap().category_id,
        1
    );

    let mut art1 = Art1::new(ArtConfig::new(0.5, 0.001, 1.0, 8, 7).unwrap()).unwrap();
    assert_eq!(art1.train_binary(&[1; 8]).unwrap().category_id, 0);
    let zero_res = art1.train_binary(&[0; 8]).unwrap();
    assert_eq!(zero_res.category_id, 1);
    assert!(zero_res.is_new);
    assert_eq!(art1.categories()[0].weight, vec![1.0; 8]);
}

#[test]
fn weight_l1_norm_never_increases_during_learning() {
    for learning_rate in [0.35, 1.0] {
        let mut rng = SplitMix64::new(314);
        let cfg = ArtConfig::new(0.6, 0.001, learning_rate, 64, 314).unwrap();
        let mut net = FuzzyArt::new(cfg).unwrap();
        let mut prev_norms = Vec::new();
        for _ in 0..60 {
            let pat: Vec<f64> = (0..10).map(|_| rng.next_f64()).collect();
            let res = net.train_raw(&pat).unwrap();
            let norm: f64 = net.categories()[res.category_id].weight.iter().sum();
            if res.is_new {
                prev_norms.push(norm);
            } else {
                assert!(norm <= prev_norms[res.category_id] + 1e-12);
                prev_norms[res.category_id] = norm;
            }
        }
    }
}

#[test]
fn capacity_overflow_leaves_existing_state_intact() {
    let cfg = ArtConfig::new(0.95, 0.001, 1.0, 3, 1).unwrap();
    let mut net = Art1::new(cfg).unwrap();
    net.train_binary(&[1, 0, 0, 0]).unwrap();
    net.train_binary(&[0, 1, 0, 0]).unwrap();
    net.train_binary(&[0, 0, 1, 0]).unwrap();
    let snapshot = net.categories().to_vec();
    let err = net.train_binary(&[0, 0, 0, 1]).unwrap_err();
    assert_eq!(err, ArtError::CapacityExceeded { max_categories: 3 });
    assert_eq!(net.categories(), snapshot.as_slice());
}

#[test]
fn from_state_enforces_all_structural_invariants() {
    let cfg = ArtConfig::new(0.75, 0.001, 1.0, 2, 1).unwrap();
    let c0 = Category::new_committed(0, vec![1.0, 0.0]).unwrap();
    let c_dup = Category::new_committed(0, vec![0.0, 1.0]).unwrap();
    let c_bad_dim = Category::new_committed(1, vec![1.0, 0.0, 1.0]).unwrap();
    let c1 = Category::new_committed(1, vec![0.0, 1.0]).unwrap();
    let c2 = Category::new_committed(2, vec![1.0, 1.0]).unwrap();

    assert!(Art1::from_state(cfg.clone(), None, vec![c0.clone()]).is_err());
    assert!(Art1::from_state(cfg.clone(), Some(0), vec![]).is_err());
    assert!(Art1::from_state(cfg.clone(), Some(2), vec![c0.clone(), c_dup]).is_err());
    assert!(Art1::from_state(cfg.clone(), Some(2), vec![c0.clone(), c_bad_dim]).is_err());
    assert!(Art1::from_state(cfg.clone(), Some(2), vec![c0, c1, c2]).is_err());

    let fuzzy_odd = FuzzyArt::from_state(cfg, Some(3), vec![]);
    assert!(fuzzy_odd.is_err());

    let valid = InputVector::from_binary(vec![1, 0]).unwrap();
    assert_eq!(valid.dim(), 2);
}
