# dART

Zero-dependency Rust 2021 implementation of Adaptive Resonance Theory clustering:

- **ART-1** for binary input vectors in `{0, 1}^d`
- **Fuzzy ART** for complement-coded continuous vectors in `[0, 1]^(2d)`
- **Sharded F2 evaluation** using `std::thread::scope` with deterministic tie-breaking
- **JSON CLI** (`dart train|predict|bench --json`) backed by a minimal `std`-only codec

## Status

Bootstrapped repository; tracking implementation across issues #1–#6.

## Verification

```bash
cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test
```

## License

MIT — see [LICENSE](LICENSE).
