# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `0.2.x` | Yes |
| `< 0.2.0` | No |

## Threat Model & Safety Invariants

`dART` is a zero-dependency Rust library and JSON CLI for ART-1 and Fuzzy ART clustering. Hardening invariants enforced in `0.2`:

- **Bounded concurrency:** `ShardedConfig::validate` rejects `threads == 0` and `threads > MAX_SHARD_THREADS` (`64`), and `select_winner_sharded` / batch prediction clamp worker counts defensively.
- **Deterministic finite scoring:** `choice_score`, `match_ratio`, and `ranks_higher` reject or neutralize `NaN`, `±Inf`, and `0.0 / 0.0` division so winner selection and reset counts remain deterministic across thread counts and storage orders.
- **Bounded JSON parsing:** `parse_json` enforces `MAX_JSON_DEPTH` (`64` nested containers), `MAX_JSON_BYTES` (`64 MiB`), strict RFC 8259 syntax without trailing tokens, and exact IEEE-754 integer precision (`<= 2^53`) in `JsonValue::as_f64`.
- **Input validation:** All public training and prediction entry points validate finite bounds (`[0.0, 1.0]` for Fuzzy ART, `{0, 1}` for ART-1), complement-coding invariants, and category capacity limits without mutating state on error.

## Reporting a Vulnerability

Please report security issues privately through GitHub Security Advisories on `anuragmanoj/dART` rather than opening a public issue. Include a minimal reproduction payload or test case and expected vs. actual behavior. Confirmed issues are acknowledged within 72 hours and patched with regression tests in `tests/adversarial.rs`.
