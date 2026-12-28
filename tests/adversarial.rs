use dart::async_f2::{
    is_better_candidate, predict_art1_batch_sharded, predict_fuzzy_batch_sharded, seeded_order,
    select_winner_sharded, train_art1_sharded, train_fuzzy_sharded, F2Candidate, ShardedConfig,
    MAX_SHARD_THREADS,
};
use dart::json_io::{
    category_from_json, config_from_json, parse_json, MAX_EXACT_F64_INT, MAX_JSON_DEPTH,
};
use dart::{Art1, ArtConfig, Category, FuzzyArt, InputVector, SplitMix64};

#[test]
fn non_finite_and_zero_norm_resonance_never_leaks_nan() {
    let mut fuzzy = FuzzyArt::new(ArtConfig::new(0.75, 0.001, 1.0, 8, 7).unwrap()).unwrap();
    fuzzy.train_raw(&[0.25, 0.75]).unwrap();
    let snapshot = fuzzy.categories().to_vec();

    for bad in [
        vec![f64::NAN, 0.5],
        vec![f64::INFINITY, 0.5],
        vec![f64::NEG_INFINITY, 0.5],
        vec![-1e-12, 0.5],
        vec![1.0 + 1e-12, 0.5],
    ] {
        assert!(fuzzy.train_raw(&bad).is_err());
        assert!(fuzzy.predict_raw(&bad).is_err());
    }
    assert_eq!(fuzzy.categories(), snapshot.as_slice());

    // Direct F2 evaluation under hostile zero-alpha and non-finite inputs must remain finite and deterministic.
    let zero_cats = vec![
        Category::new_committed(2, vec![0.0, 0.0, 0.0, 0.0]).unwrap(),
        Category::new_committed(0, vec![0.0, 0.0, 0.0, 0.0]).unwrap(),
        Category::new_committed(1, vec![0.0, 0.0, 0.0, 0.0]).unwrap(),
    ];
    let probe_zero = [0.0, 0.0, 0.0, 0.0];
    let (win, resets) = select_winner_sharded(
        &zero_cats,
        &probe_zero,
        0.0,
        0.0,
        0.5,
        ShardedConfig::new(2, 1).unwrap(),
    );
    let win = win.expect("all-zero input should match all-zero prototype");
    assert_eq!(win.category_id, 0);
    assert_eq!(resets, 0);
    assert!(win.choice_score.is_finite());
    assert!(win.match_score.is_finite());

    for (input_norm, alpha) in [
        (f64::NAN, 0.001),
        (f64::INFINITY, 0.001),
        (1.0, 0.0),
        (1.0, -1.0),
        (1.0, f64::NAN),
        (1.0, f64::INFINITY),
    ] {
        let (w1, r1) = select_winner_sharded(
            &zero_cats,
            &probe_zero,
            input_norm,
            alpha,
            0.0,
            ShardedConfig::new(1, 1).unwrap(),
        );
        let (w2, r2) = select_winner_sharded(
            &zero_cats,
            &probe_zero,
            input_norm,
            alpha,
            0.0,
            ShardedConfig::new(4, 1).unwrap(),
        );
        assert_eq!(w1, w2);
        assert_eq!(r1, r2);
        if let Some(cand) = w1 {
            assert!(cand.choice_score.is_finite());
            assert!(cand.match_score.is_finite());
        }
    }
}

#[test]
fn candidate_ordering_is_strict_total_order_even_with_non_finite_scores() {
    let candidates = [
        F2Candidate {
            slice_index: 0,
            category_id: 0,
            choice_score: f64::NAN,
            match_score: 1.0,
        },
        F2Candidate {
            slice_index: 1,
            category_id: 1,
            choice_score: f64::INFINITY,
            match_score: 1.0,
        },
        F2Candidate {
            slice_index: 2,
            category_id: 2,
            choice_score: 0.0,
            match_score: 1.0,
        },
        F2Candidate {
            slice_index: 3,
            category_id: 3,
            choice_score: -0.0,
            match_score: 1.0,
        },
        F2Candidate {
            slice_index: 4,
            category_id: 4,
            choice_score: 0.5,
            match_score: 1.0,
        },
    ];

    for (i, a) in candidates.iter().enumerate() {
        assert!(!is_better_candidate(a, a));
        for (j, b) in candidates.iter().enumerate() {
            if i != j {
                let ab = is_better_candidate(a, b);
                let ba = is_better_candidate(b, a);
                assert_ne!(ab, ba, "strict ordering violated for ids {i} and {j}");
            }
        }
    }
    // Finite score always outranks non-finite score, regardless of category_id.
    assert!(is_better_candidate(&candidates[2], &candidates[0]));
    assert!(is_better_candidate(&candidates[2], &candidates[1]));
    // Equal finite scores (-0.0 and 0.0) break ties by lower category_id.
    assert!(is_better_candidate(&candidates[2], &candidates[3]));
}

#[test]
fn thread_exhaustion_config_is_rejected_and_clamped_safely() {
    assert!(ShardedConfig::new(usize::MAX, 1).is_err());
    assert!(ShardedConfig::new(MAX_SHARD_THREADS + 1, 1).is_err());
    assert!(ShardedConfig::new(MAX_SHARD_THREADS, 1).is_ok());

    let hostile = ShardedConfig {
        threads: usize::MAX,
        min_categories_per_shard: 1,
    };
    assert!(hostile.validate().is_err());

    let cfg = ArtConfig::new(0.75, 0.001, 1.0, 16, 42).unwrap();
    let mut fuzzy = FuzzyArt::new(cfg.clone()).unwrap();
    let cc = InputVector::complement_encode(&[0.2, 0.8]).unwrap();
    assert!(train_fuzzy_sharded(&mut fuzzy, &cc, hostile).is_err());
    fuzzy.train(&cc).unwrap();
    assert!(predict_fuzzy_batch_sharded(&fuzzy, &[vec![0.2, 0.8]], hostile).is_err());

    let mut art1 = Art1::new(cfg).unwrap();
    let bin = InputVector::from_binary(vec![1, 0, 1, 0]).unwrap();
    assert!(train_art1_sharded(&mut art1, &bin, hostile).is_err());
    art1.train(&bin).unwrap();
    assert!(predict_art1_batch_sharded(&art1, &[vec![1, 0, 1, 0]], hostile).is_err());

    // Even if passed directly to select_winner_sharded, thread count is clamped to MAX_SHARD_THREADS.
    let cats: Vec<Category> = (0..128)
        .map(|id| Category::new_committed(id, vec![0.2, 0.8, 0.8, 0.2]).unwrap())
        .collect();
    let order = seeded_order(cats.len(), 55);
    let shuffled: Vec<Category> = order.into_iter().map(|i| cats[i].clone()).collect();
    let probe = [0.2, 0.8, 0.8, 0.2];
    let norm: f64 = probe.iter().sum();
    let (w_safe, r_safe) = select_winner_sharded(
        &shuffled,
        &probe,
        norm,
        0.001,
        0.75,
        ShardedConfig::new(1, 1).unwrap(),
    );
    let (w_hostile, r_hostile) =
        select_winner_sharded(&shuffled, &probe, norm, 0.001, 0.75, hostile);
    assert_eq!(w_safe, w_hostile);
    assert_eq!(r_safe, r_hostile);
}

#[test]
fn deep_oversized_and_malformed_json_inputs_are_bounded() {
    let deep_arr = "[".repeat(MAX_JSON_DEPTH + 1) + &"]".repeat(MAX_JSON_DEPTH + 1);
    assert!(parse_json(&deep_arr).is_err());

    let mut deep_obj = String::new();
    for _ in 0..=MAX_JSON_DEPTH {
        deep_obj.push_str(r#"{"a":"#);
    }
    deep_obj.push('1');
    for _ in 0..=MAX_JSON_DEPTH {
        deep_obj.push('}');
    }
    assert!(parse_json(&deep_obj).is_err());

    // Exact boundary at +/- MAX_EXACT_F64_INT succeeds; one past fails while preserving positive as_u64.
    let exact = parse_json(&MAX_EXACT_F64_INT.to_string()).unwrap();
    assert_eq!(exact.as_f64().unwrap(), MAX_EXACT_F64_INT as f64);
    assert_eq!(exact.as_u64().unwrap(), MAX_EXACT_F64_INT);

    let exact_neg = parse_json(&format!("-{MAX_EXACT_F64_INT}")).unwrap();
    assert_eq!(exact_neg.as_f64().unwrap(), -(MAX_EXACT_F64_INT as f64));
    assert!(parse_json(&format!("-{}", MAX_EXACT_F64_INT + 1)).is_err());

    let lossy = parse_json(&(MAX_EXACT_F64_INT + 1).to_string()).unwrap();
    assert!(lossy.as_f64().is_err());
    assert_eq!(lossy.as_u64().unwrap(), MAX_EXACT_F64_INT + 1);

    let max_u64 = parse_json(&u64::MAX.to_string()).unwrap();
    assert!(max_u64.as_f64().is_err());
    assert_eq!(max_u64.as_u64().unwrap(), u64::MAX);
    assert!(parse_json("18446744073709551616").is_err());

    // Non-binary and malformed binary arrays.
    for payload in [
        format!("[0, 1, {}]", u64::MAX),
        "[0, 2]".to_string(),
        "[0, -1]".to_string(),
        "[0, 1.0]".to_string(),
        r#"[0, "1"]"#.to_string(),
    ] {
        let parsed = parse_json(&payload).unwrap();
        assert!(parsed.as_binary_vec().is_err());
    }

    // Trailing tokens, malformed escapes, and invalid domain JSON.
    for bad in [
        "{} trailing",
        "[1, 2] 3",
        r#""\uD800\u0041""#,
        r#""\uDC00""#,
        r#""\u123""#,
        "1e9999",
        "-1e9999",
        r#"{"a": 1,}"#,
    ] {
        assert!(parse_json(bad).is_err(), "expected error for {bad}");
    }

    let bad_cfg = parse_json(r#"{"choice_alpha": 0.0}"#).unwrap();
    assert!(config_from_json(&bad_cfg).is_err());
    let bad_cat = parse_json(r#"{"id": 0, "weight": []}"#).unwrap();
    assert!(category_from_json(&bad_cat).is_err());
}

#[test]
fn deterministic_malformed_json_fuzz_never_panics() {
    let alphabet = b"[]{}\":,0123456789-+.eE\\uD800truefalsenull \t\r\n";
    let mut rng = SplitMix64::new(0xDEAD_BEEF_CAFE_BABEu64);
    for _ in 0..500 {
        let len = rng.next_index(96);
        let mut s = String::with_capacity(len);
        for _ in 0..len {
            let b = alphabet[rng.next_index(alphabet.len())];
            s.push(b as char);
        }
        let _ = parse_json(&s);
    }
}
