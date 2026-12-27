# ADR-001: Zero External Dependencies (`std`-Only Rust 2021)

- **Status:** Accepted
- **Date:** 2026-12-27

## Context

Adaptive Resonance Theory (ART-1 and Fuzzy ART) engines are compact numerical algorithms whose core loop depends only on slice iteration, IEEE-754 floating-point arithmetic, deterministic PRNG state, and optional bounded thread parallelism.

## Decision

Keep `[dependencies]` empty in `Cargo.toml`:

1. **Custom RFC 8259 JSON codec (`src/json_io.rs`):** Preserves exact unsigned integer lexemes (`JsonValue::Integer(u64)`), validates UTF-16 surrogate pairs and hex digits, enforces `MAX_JSON_DEPTH = 64`, and rejects non-finite numbers.
2. **Actor-free scoped concurrency (`src/async_f2.rs`):** Uses `std::thread::scope` with `thread::Builder::spawn_scoped`, remainder-balanced shard ranges, a `MAX_SHARD_THREADS = 64` ceiling, and synchronous fallback if thread spawning fails.
3. **Strict local simulation boundary:** Zero network I/O and zero external crates in the build graph.

## Consequences

- Clean builds finish in seconds without fetching external crates.
- Supply-chain risk and transitive audit surface remain zero.
- Floating-point evaluation order stays explicit and reproducible across thread counts and Python parity checks.
