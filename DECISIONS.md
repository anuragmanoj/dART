# Architectural Decisions

## ADR-001: Zero External Dependencies (`std`-Only Rust 2021)

- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Build `dart` strictly on the Rust standard library with an empty `[dependencies]` table and a minimal custom JSON codec in `src/json_io.rs`.
- **Rationale:** Keeps clean compilation under two seconds, eliminates third-party supply-chain surface, guarantees deterministic numeric behavior, and enforces a pure local computation boundary with zero network I/O.
- **Alternatives Considered:** Using `serde`/`serde_json` and `rayon` or an actor runtime. Rejected to avoid dependency bloat and keep the core engine small, auditable, and portable.

## ADR-002: Scoped Sharded F2 Evaluation (`std::thread::scope`)

- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Replace heavyweight actor frameworks with borrowed-slice sharding across `std::thread::scope` and deterministic reduction by highest choice score `T_j`, breaking ties by lowest `category_id`.
- **Rationale:** Achieves bit-exact agreement with single-threaded execution across any thread count and shard layout without message-passing overhead or lock contention.
- **Alternatives Considered:** Global work-stealing queues or shared-mutex actor state. Rejected due to nondeterministic ordering risk and unnecessary synchronization complexity.

## ADR-003: Complement Coding and Bounded Category Capacity

- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Enforce complement coding `I = (a, 1 - a)` for Fuzzy ART inputs so `|I|_1 = d`, and enforce a hard `max_categories` ceiling across both engines.
- **Rationale:** Prevents category proliferation on continuous streams and bounds memory usage deterministically even as vigilance approaches `1.0`.
- **Alternatives Considered:** Unbounded category growth or unnormalized continuous inputs. Rejected because they violate memory bounds and allow degenerate shrinkage of weights.
