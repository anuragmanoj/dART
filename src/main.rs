use std::env;
use std::fs;
use std::io::{self, Read};
use std::process;
use std::time::Instant;

use dart::async_f2::{
    predict_art1_batch_sharded, predict_fuzzy_batch_sharded, train_art1_sharded,
    train_fuzzy_sharded, ShardedConfig,
};
use dart::json_io::{
    category_from_json, category_to_json, config_from_json, config_to_json,
    optional_resonance_to_json, parse_json, resonance_to_json, to_json, JsonValue,
};
use dart::{Art1, ArtConfig, ArtError, FuzzyArt, InputVector, ResonanceResult, Result, SplitMix64};

fn main() {
    if let Err(err) = run() {
        eprintln!("dart error: {err}");
        process::exit(1);
    }
}

fn run() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help") {
        print_usage();
        return Ok(());
    }
    match args[0].as_str() {
        "train" => cmd_train(&args[1..]),
        "predict" => cmd_predict(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        other => Err(ArtError::Validation(format!(
            "unknown subcommand '{other}'"
        ))),
    }
}

fn print_usage() {
    eprintln!(
        "usage:\n  \
         dart train --json [--input <path>] [--output <path>]\n  \
         dart predict --json [--input <path>] [--output <path>]\n  \
         dart bench --json --mode <art1|fuzzy> --patterns <N> --dim <D> --vigilance <R> \
         [--alpha <A>] [--learning-rate <B>] [--max-categories <K>] [--seed <S>] \
         [--threads <T>] [--min-shard <M>]"
    );
}

fn read_input(path: Option<&str>) -> Result<String> {
    match path {
        Some(p) => fs::read_to_string(p).map_err(|e| ArtError::Io(e.to_string())),
        None => {
            let mut buf = String::new();
            io::stdin()
                .read_to_string(&mut buf)
                .map_err(|e| ArtError::Io(e.to_string()))?;
            Ok(buf)
        }
    }
}

fn write_output(path: Option<&str>, content: &str) -> Result<()> {
    match path {
        Some(p) => fs::write(p, format!("{content}\n")).map_err(|e| ArtError::Io(e.to_string())),
        None => {
            println!("{content}");
            Ok(())
        }
    }
}

fn parse_io_flags(args: &[String]) -> Result<(Option<String>, Option<String>)> {
    let mut json_flag = false;
    let mut input = None;
    let mut output = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                json_flag = true;
                i += 1;
            }
            "--input" => {
                i += 1;
                input = Some(next_value(args, i, "--input")?.to_string());
                i += 1;
            }
            "--output" => {
                i += 1;
                output = Some(next_value(args, i, "--output")?.to_string());
                i += 1;
            }
            other => return Err(ArtError::Validation(format!("unexpected flag '{other}'"))),
        }
    }
    if !json_flag {
        return Err(ArtError::Validation(
            "missing required --json flag".to_string(),
        ));
    }
    Ok((input, output))
}

fn next_value<'a>(args: &'a [String], idx: usize, flag: &str) -> Result<&'a str> {
    args.get(idx)
        .map(String::as_str)
        .ok_or_else(|| ArtError::Validation(format!("missing value for {flag}")))
}

fn percentile_us(sorted: &[f64], pct: usize) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) * pct) / 100;
    sorted[idx]
}

fn timing_json(elapsed_us: f64, count: usize, latencies_us: Option<&mut Vec<f64>>) -> JsonValue {
    let throughput = if elapsed_us > 0.0 {
        (count as f64) * 1_000_000.0 / elapsed_us
    } else {
        0.0
    };
    let mut fields = vec![
        ("elapsed_us".to_string(), JsonValue::Number(elapsed_us)),
        (
            "patterns_per_sec".to_string(),
            JsonValue::Number(throughput),
        ),
    ];
    if let Some(lats) = latencies_us {
        lats.sort_by(|a, b| a.total_cmp(b));
        fields.push((
            "p50_us".to_string(),
            JsonValue::Number(percentile_us(lats, 50)),
        ));
        fields.push((
            "p99_us".to_string(),
            JsonValue::Number(percentile_us(lats, 99)),
        ));
    }
    JsonValue::Object(fields)
}

fn cmd_train(args: &[String]) -> Result<()> {
    let (input_path, output_path) = parse_io_flags(args)?;
    let raw = read_input(input_path.as_deref())?;
    let root = parse_json(&raw)?;
    let mode = root
        .get("mode")
        .ok_or_else(|| ArtError::Json("missing field 'mode'".to_string()))?
        .as_str()?;
    let cfg = root
        .get("config")
        .map(config_from_json)
        .transpose()?
        .unwrap_or_default();
    let threads = root
        .get("threads")
        .map(JsonValue::as_usize)
        .transpose()?
        .unwrap_or(1);
    let min_shard = root
        .get("min_categories_per_shard")
        .map(JsonValue::as_usize)
        .transpose()?
        .unwrap_or(16);
    let sharded = ShardedConfig::new(threads, min_shard)?;
    let patterns = root
        .get("patterns")
        .ok_or_else(|| ArtError::Json("missing field 'patterns'".to_string()))?
        .as_array()?;

    let mut results: Vec<ResonanceResult> = Vec::with_capacity(patterns.len());
    let mut latencies_us: Vec<f64> = Vec::with_capacity(patterns.len());

    let (dim_json, cats_json, elapsed_us) = match mode {
        "art1" => {
            let mut decoded = Vec::with_capacity(patterns.len());
            for p in patterns {
                decoded.push(InputVector::from_binary(p.as_binary_vec()?)?);
            }
            let mut net = Art1::new(cfg.clone())?;
            let start = Instant::now();
            for pat in &decoded {
                let t0 = Instant::now();
                let res = if threads == 1 {
                    net.train(pat)?
                } else {
                    train_art1_sharded(&mut net, pat, sharded)?
                };
                latencies_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
                results.push(res);
            }
            let total_us = start.elapsed().as_secs_f64() * 1_000_000.0;
            let dim_v = net
                .dim()
                .map(|d| JsonValue::Integer(d as u64))
                .unwrap_or(JsonValue::Null);
            let cats_v = JsonValue::Array(net.categories().iter().map(category_to_json).collect());
            (dim_v, cats_v, total_us)
        }
        "fuzzy" => {
            let mut decoded = Vec::with_capacity(patterns.len());
            for p in patterns {
                decoded.push(InputVector::complement_encode(&p.as_f64_vec()?)?);
            }
            let mut net = FuzzyArt::new(cfg.clone())?;
            let start = Instant::now();
            for pat in &decoded {
                let t0 = Instant::now();
                let res = if threads == 1 {
                    net.train(pat)?
                } else {
                    train_fuzzy_sharded(&mut net, pat, sharded)?
                };
                latencies_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
                results.push(res);
            }
            let total_us = start.elapsed().as_secs_f64() * 1_000_000.0;
            let dim_v = net
                .dim()
                .map(|d| JsonValue::Integer(d as u64))
                .unwrap_or(JsonValue::Null);
            let cats_v = JsonValue::Array(net.categories().iter().map(category_to_json).collect());
            (dim_v, cats_v, total_us)
        }
        other => return Err(ArtError::Validation(format!("unsupported mode '{other}'"))),
    };

    let cat_count = cats_json.as_array()?.len();
    let assignments = JsonValue::Array(
        results
            .iter()
            .map(|r| JsonValue::Integer(r.category_id as u64))
            .collect(),
    );
    let out = JsonValue::Object(vec![
        ("mode".to_string(), JsonValue::String(mode.to_string())),
        ("config".to_string(), config_to_json(&cfg)),
        ("dim".to_string(), dim_json),
        ("threads".to_string(), JsonValue::Integer(threads as u64)),
        (
            "category_count".to_string(),
            JsonValue::Integer(cat_count as u64),
        ),
        ("assignments".to_string(), assignments),
        (
            "results".to_string(),
            JsonValue::Array(results.iter().map(resonance_to_json).collect()),
        ),
        ("categories".to_string(), cats_json),
        (
            "timing".to_string(),
            timing_json(elapsed_us, patterns.len(), Some(&mut latencies_us)),
        ),
    ]);
    write_output(output_path.as_deref(), &to_json(&out)?)
}

fn cmd_predict(args: &[String]) -> Result<()> {
    let (input_path, output_path) = parse_io_flags(args)?;
    let raw = read_input(input_path.as_deref())?;
    let root = parse_json(&raw)?;
    let mode = root
        .get("mode")
        .ok_or_else(|| ArtError::Json("missing field 'mode'".to_string()))?
        .as_str()?;
    let cfg = root
        .get("config")
        .map(config_from_json)
        .transpose()?
        .unwrap_or_default();
    let dim = match root.get("dim") {
        Some(JsonValue::Null) | None => None,
        Some(v) => Some(v.as_usize()?),
    };
    let categories = root
        .get("categories")
        .ok_or_else(|| ArtError::Json("missing field 'categories'".to_string()))?
        .as_array()?
        .iter()
        .map(category_from_json)
        .collect::<Result<Vec<_>>>()?;
    let threads = root
        .get("threads")
        .map(JsonValue::as_usize)
        .transpose()?
        .unwrap_or(1);
    let sharded = ShardedConfig::new(threads, 16)?;
    let patterns = root
        .get("patterns")
        .ok_or_else(|| ArtError::Json("missing field 'patterns'".to_string()))?
        .as_array()?;

    let cat_count = categories.len();
    let (results, elapsed_us) = match mode {
        "art1" => {
            let decoded: Vec<Vec<u8>> = patterns
                .iter()
                .map(JsonValue::as_binary_vec)
                .collect::<Result<Vec<_>>>()?;
            let net = Art1::from_state(cfg, dim, categories)?;
            let start = Instant::now();
            let res = if threads == 1 {
                decoded
                    .iter()
                    .map(|p| net.predict_binary(p))
                    .collect::<Result<Vec<_>>>()?
            } else {
                predict_art1_batch_sharded(&net, &decoded, sharded)?
            };
            (res, start.elapsed().as_secs_f64() * 1_000_000.0)
        }
        "fuzzy" => {
            let decoded: Vec<Vec<f64>> = patterns
                .iter()
                .map(JsonValue::as_f64_vec)
                .collect::<Result<Vec<_>>>()?;
            let net = FuzzyArt::from_state(cfg, dim, categories)?;
            let start = Instant::now();
            let res = if threads == 1 {
                decoded
                    .iter()
                    .map(|p| net.predict_raw(p))
                    .collect::<Result<Vec<_>>>()?
            } else {
                predict_fuzzy_batch_sharded(&net, &decoded, sharded)?
            };
            (res, start.elapsed().as_secs_f64() * 1_000_000.0)
        }
        other => return Err(ArtError::Validation(format!("unsupported mode '{other}'"))),
    };

    let assignments = JsonValue::Array(
        results
            .iter()
            .map(|item| {
                item.as_ref()
                    .map(|r| JsonValue::Integer(r.category_id as u64))
                    .unwrap_or(JsonValue::Null)
            })
            .collect(),
    );
    let out = JsonValue::Object(vec![
        ("mode".to_string(), JsonValue::String(mode.to_string())),
        ("threads".to_string(), JsonValue::Integer(threads as u64)),
        (
            "category_count".to_string(),
            JsonValue::Integer(cat_count as u64),
        ),
        ("assignments".to_string(), assignments),
        (
            "results".to_string(),
            JsonValue::Array(results.iter().map(optional_resonance_to_json).collect()),
        ),
        (
            "timing".to_string(),
            timing_json(elapsed_us, patterns.len(), None),
        ),
    ]);
    write_output(output_path.as_deref(), &to_json(&out)?)
}

fn parse_usize_flag(args: &[String], idx: usize, flag: &str) -> Result<usize> {
    next_value(args, idx, flag)?
        .parse()
        .map_err(|_| ArtError::Validation(format!("invalid integer for {flag}")))
}

fn parse_u64_flag(args: &[String], idx: usize, flag: &str) -> Result<u64> {
    next_value(args, idx, flag)?
        .parse()
        .map_err(|_| ArtError::Validation(format!("invalid integer for {flag}")))
}

fn parse_f64_flag(args: &[String], idx: usize, flag: &str) -> Result<f64> {
    next_value(args, idx, flag)?
        .parse()
        .map_err(|_| ArtError::Validation(format!("invalid float for {flag}")))
}

fn cmd_bench(args: &[String]) -> Result<()> {
    let mut json_flag = false;
    let mut mode = "fuzzy".to_string();
    let mut count = 2000usize;
    let mut dim = 64usize;
    let mut vigilance = 0.75f64;
    let mut alpha = 0.001f64;
    let mut learning_rate = 1.0f64;
    let mut max_categories = 2048usize;
    let mut seed = 42u64;
    let mut threads = 1usize;
    let mut min_shard = 16usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                json_flag = true;
                i += 1;
            }
            "--mode" => {
                i += 1;
                mode = next_value(args, i, "--mode")?.to_string();
                i += 1;
            }
            "--patterns" => {
                i += 1;
                count = parse_usize_flag(args, i, "--patterns")?;
                i += 1;
            }
            "--dim" => {
                i += 1;
                dim = parse_usize_flag(args, i, "--dim")?;
                i += 1;
            }
            "--vigilance" => {
                i += 1;
                vigilance = parse_f64_flag(args, i, "--vigilance")?;
                i += 1;
            }
            "--alpha" => {
                i += 1;
                alpha = parse_f64_flag(args, i, "--alpha")?;
                i += 1;
            }
            "--learning-rate" => {
                i += 1;
                learning_rate = parse_f64_flag(args, i, "--learning-rate")?;
                i += 1;
            }
            "--max-categories" => {
                i += 1;
                max_categories = parse_usize_flag(args, i, "--max-categories")?;
                i += 1;
            }
            "--seed" => {
                i += 1;
                seed = parse_u64_flag(args, i, "--seed")?;
                i += 1;
            }
            "--threads" => {
                i += 1;
                threads = parse_usize_flag(args, i, "--threads")?;
                i += 1;
            }
            "--min-shard" => {
                i += 1;
                min_shard = parse_usize_flag(args, i, "--min-shard")?;
                i += 1;
            }
            other => return Err(ArtError::Validation(format!("unexpected flag '{other}'"))),
        }
    }
    if !json_flag {
        return Err(ArtError::Validation(
            "missing required --json flag".to_string(),
        ));
    }
    let cfg = ArtConfig::new(vigilance, alpha, learning_rate, max_categories, seed)?;
    let sharded = ShardedConfig::new(threads, min_shard)?;
    let mut rng = SplitMix64::new(seed);
    let mut latencies_us = Vec::with_capacity(count);

    let (cat_count, train_us, predict_us) = match mode.as_str() {
        "art1" => {
            let patterns: Vec<Vec<u8>> = (0..count)
                .map(|_| (0..dim).map(|_| (rng.next_u64() & 1) as u8).collect())
                .collect();
            let encoded: Vec<InputVector> = patterns
                .iter()
                .map(|p| InputVector::from_binary(p.clone()))
                .collect::<Result<Vec<_>>>()?;
            let mut net = Art1::new(cfg.clone())?;
            let t_start = Instant::now();
            for pat in &encoded {
                let t0 = Instant::now();
                if threads == 1 {
                    let _ = net.train(pat)?;
                } else {
                    let _ = train_art1_sharded(&mut net, pat, sharded)?;
                }
                latencies_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
            }
            let train_us = t_start.elapsed().as_secs_f64() * 1_000_000.0;
            let p_start = Instant::now();
            let _ = predict_art1_batch_sharded(&net, &patterns, sharded)?;
            let pred_us = p_start.elapsed().as_secs_f64() * 1_000_000.0;
            (net.categories().len(), train_us, pred_us)
        }
        "fuzzy" => {
            let patterns: Vec<Vec<f64>> = (0..count)
                .map(|_| (0..dim).map(|_| rng.next_f64()).collect())
                .collect();
            let encoded: Vec<InputVector> = patterns
                .iter()
                .map(|p| InputVector::complement_encode(p))
                .collect::<Result<Vec<_>>>()?;
            let mut net = FuzzyArt::new(cfg.clone())?;
            let t_start = Instant::now();
            for pat in &encoded {
                let t0 = Instant::now();
                if threads == 1 {
                    let _ = net.train(pat)?;
                } else {
                    let _ = train_fuzzy_sharded(&mut net, pat, sharded)?;
                }
                latencies_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
            }
            let train_us = t_start.elapsed().as_secs_f64() * 1_000_000.0;
            let p_start = Instant::now();
            let _ = predict_fuzzy_batch_sharded(&net, &patterns, sharded)?;
            let pred_us = p_start.elapsed().as_secs_f64() * 1_000_000.0;
            (net.categories().len(), train_us, pred_us)
        }
        other => return Err(ArtError::Validation(format!("unsupported mode '{other}'"))),
    };

    let out = JsonValue::Object(vec![
        ("mode".to_string(), JsonValue::String(mode)),
        ("patterns".to_string(), JsonValue::Integer(count as u64)),
        ("dim".to_string(), JsonValue::Integer(dim as u64)),
        ("threads".to_string(), JsonValue::Integer(threads as u64)),
        (
            "category_count".to_string(),
            JsonValue::Integer(cat_count as u64),
        ),
        ("config".to_string(), config_to_json(&cfg)),
        (
            "train_timing".to_string(),
            timing_json(train_us, count, Some(&mut latencies_us)),
        ),
        (
            "predict_timing".to_string(),
            timing_json(predict_us, count, None),
        ),
    ]);
    write_output(None, &to_json(&out)?)
}
