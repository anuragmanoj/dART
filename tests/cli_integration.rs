use std::io::Write;
use std::process::{Command, Stdio};

use dart::json_io::parse_json;

fn run_cli(args: &[&str], stdin_data: Option<&str>) -> std::process::Output {
    let bin = env!("CARGO_BIN_EXE_dart");
    let mut cmd = Command::new(bin);
    cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
    if stdin_data.is_some() {
        cmd.stdin(Stdio::piped());
    }
    let mut child = cmd.spawn().expect("failed to spawn dart binary");
    if let Some(payload) = stdin_data {
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(payload.as_bytes())
            .expect("failed to write stdin");
    }
    child
        .wait_with_output()
        .expect("failed to wait for dart binary")
}

#[test]
fn cli_train_and_predict_round_trip_matches_across_threads() {
    let req1 = r#"{
        "mode": "art1",
        "config": {"vigilance": 0.75, "choice_alpha": 0.001, "learning_rate": 1.0, "max_categories": 32, "seed": 42},
        "threads": 1,
        "min_categories_per_shard": 1,
        "patterns": [[1,1,1,0], [1,1,1,1], [0,0,0,1], [0,0,1,1], [1,1,0,0]]
    }"#;
    let req4 = req1.replace("\"threads\": 1", "\"threads\": 4");

    let out1 = run_cli(&["train", "--json"], Some(req1));
    let out4 = run_cli(&["train", "--json"], Some(&req4));
    assert!(
        out1.status.success(),
        "{}",
        String::from_utf8_lossy(&out1.stderr)
    );
    assert!(
        out4.status.success(),
        "{}",
        String::from_utf8_lossy(&out4.stderr)
    );

    let j1 = parse_json(std::str::from_utf8(&out1.stdout).unwrap()).unwrap();
    let j4 = parse_json(std::str::from_utf8(&out4.stdout).unwrap()).unwrap();
    let a1 = j1.get("assignments").unwrap();
    let a4 = j4.get("assignments").unwrap();
    assert_eq!(a1, a4);
    assert_eq!(j1.get("categories").unwrap(), j4.get("categories").unwrap());

    let cats_raw = dart::json_io::to_json(j1.get("categories").unwrap()).unwrap();
    let pred_req = format!(
        r#"{{"mode":"art1","config":{{"vigilance":0.75,"choice_alpha":0.001,"learning_rate":1.0,"max_categories":32,"seed":42}},"dim":4,"categories":{cats_raw},"threads":2,"patterns":[[1,1,0,0],[0,0,0,1],[1,1,1,0]]}}"#
    );
    let pred_out = run_cli(&["predict", "--json"], Some(&pred_req));
    assert!(
        pred_out.status.success(),
        "{}",
        String::from_utf8_lossy(&pred_out.stderr)
    );
    let pj = parse_json(std::str::from_utf8(&pred_out.stdout).unwrap()).unwrap();
    let pred_ids: Vec<Option<usize>> = pj
        .get("assignments")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|v| match v {
            dart::JsonValue::Null => None,
            other => Some(other.as_usize().unwrap()),
        })
        .collect();
    assert_eq!(pred_ids, vec![Some(0), Some(1), None]);
}

#[test]
fn cli_bench_and_error_paths() {
    let bench = run_cli(
        &[
            "bench",
            "--json",
            "--mode",
            "fuzzy",
            "--patterns",
            "64",
            "--dim",
            "8",
            "--vigilance",
            "0.75",
            "--threads",
            "2",
            "--min-shard",
            "1",
        ],
        None,
    );
    assert!(
        bench.status.success(),
        "{}",
        String::from_utf8_lossy(&bench.stderr)
    );
    let parsed = parse_json(std::str::from_utf8(&bench.stdout).unwrap()).unwrap();
    assert_eq!(parsed.get("patterns").unwrap().as_usize().unwrap(), 64);
    assert!(parsed.get("category_count").unwrap().as_usize().unwrap() >= 1);

    let bad_flag = run_cli(&["train", "--unknown"], None);
    assert!(!bad_flag.status.success());

    let bad_json = run_cli(&["train", "--json"], Some("{invalid"));
    assert!(!bad_json.status.success());
}
