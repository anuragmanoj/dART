# dART Benchmark Results

- Patterns: `2000`, Dimension: `64`, Vigilance: `0.75`, Alpha: `0.001`, Learning rate: `1.0`, Seed: `42`, Threads: `4`
- Platform: `macOS-27.2.1-arm64-arm-64bit` | Python: `3.12.7`

| Mode | Stage | Impl | Patterns/s | p50 (µs) | p99 (µs) | Cats |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| art1 | train | Python | 628.6 | 1581.75 | 3160.87 | 1481 |
| art1 | train | Rust 1T | 46,841.8 | 21.38 | 41.42 | 1481 |
| art1 | train | Rust 4T | 22,014.5 | 45.71 | 78.62 | 1481 |
| art1 | predict | Python | 319.5 | — | — | 1481 |
| art1 | predict | Rust 1T | 24,373.0 | — | — | 1481 |
| art1 | predict | Rust 4T | 94,483.7 | — | — | 1481 |
| fuzzy | train | Python | 312.3 | 3173.21 | 6368.29 | 1350 |
| fuzzy | train | Rust 1T | 19,677.9 | 52.29 | 96.12 | 1350 |
| fuzzy | train | Rust 4T | 17,468.0 | 56.08 | 94.25 | 1350 |
| fuzzy | predict | Python | 161.6 | — | — | 1350 |
| fuzzy | predict | Rust 1T | 10,664.8 | — | — | 1350 |
| fuzzy | predict | Rust 4T | 33,613.6 | — | — | 1350 |

## Parity Verification

- **art1**: train py/1T=`1.0000`, train 1T/4T=`1.0000`, predict py/1T=`1.0000`, predict 1T/4T=`1.0000`
- **fuzzy**: train py/1T=`1.0000`, train 1T/4T=`1.0000`, predict py/1T=`1.0000`, predict 1T/4T=`1.0000`
