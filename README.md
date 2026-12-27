# dART

Zero-dependency Rust 2021 implementation of Adaptive Resonance Theory clustering with deterministic scoped parallelism and a pure-Python parity benchmark harness.

## Features

- **ART-1 (`src/art1.rs`)** — binary vectors in `{0, 1}^d` with L1 fuzzy-AND choice, vigilance reset loop, fast/slow learning (`beta in (0, 1]`), and guarded zero-norm matching.
- **Fuzzy ART (`src/fuzzy_art.rs`)** — complement-coded continuous vectors `(a, 1 - a)` in `[0, 1]^(2d)` ensuring `|I|_1 = d`.
- **Sharded F2 Evaluator (`src/async_f2.rs`)** — lock-free `std::thread::scope` sharding with balanced shard ranges, `MAX_SHARD_THREADS = 64`, synchronous fallback, and deterministic tie-breaking by lowest `category_id`.
- **Minimal JSON CLI (`src/json_io.rs`, `src/main.rs`)** — `dart train|predict|bench --json` with zero external crates.
- **Reproducible Benchmark Harness (`benchmarks/bench.py`)** — verifies 100% parity across pure Python, Rust single-thread, and Rust multi-thread.

## Layout

```text
Cargo.toml                  # edition = "2021", [dependencies] empty
src/
  lib.rs                    # Public crate exports
  error.rs                  # Typed ArtError and Result alias
  types.rs                  # ArtConfig, InputVector, Category, ResonanceResult, SplitMix64
  art1.rs                   # Binary ART-1 engine + shared fuzzy math
  fuzzy_art.rs              # Complement-coded Fuzzy ART engine
  async_f2.rs               # Scoped sharded F2 evaluation and batch prediction
  json_io.rs                # Minimal RFC 8259 JSON codec
  main.rs                   # CLI: train | predict | bench --json
tests/
  edge_cases.rs             # Vigilance bounds, stability, capacity, state validation
  determinism_parity.rs     # Bit-exact parity across threads and shard orders
  cli_integration.rs        # End-to-end JSON CLI tests
benchmarks/
  bench.py                  # Python baseline + subprocess adapter + verifier
  results/latest.json       # Exact measured benchmark report
  results/latest.md         # Formatted benchmark summary
docs/
  ADR-001-std-only.md       # Architecture rationale for zero dependencies
```

## Quick Start

```bash
cargo test --release
cargo build --release
python3 benchmarks/bench.py --patterns 2000 --dim 64 --vigilance 0.75 --verify
```

### Benchmark Summary (`N = 2000`, `d = 64`, `rho = 0.75`, `seed = 42`)

| Mode | Python (pat/s) | Rust 1T (pat/s) | Rust 4T (pat/s) | Rust 1T p50/p99 (µs) | Categories |
| --- | ---: | ---: | ---: | ---: | ---: |
| art1 | 569 | 46,889 | 17,194 | 21.21 / 41.12 | 1481 |
| fuzzy | 282 | 19,803 | 17,286 | 52.29 / 94.67 | 1350 |

Exact parity verified (`1.0000` match rate for `category_id`, `is_new`, and `reset_count` across Python, Rust 1T, and Rust 4T). See [benchmarks/results/latest.md](benchmarks/results/latest.md) for train and predict breakdowns.

## Verification

```bash
cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test --release
```

## Documentation

- [DECISIONS.md](DECISIONS.md)
- [docs/ADR-001-std-only.md](docs/ADR-001-std-only.md)
- [contracts/CONTRACT.json](contracts/CONTRACT.json)

## License

MIT — see [LICENSE](LICENSE).
