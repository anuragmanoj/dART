# dART Benchmark Results

- Patterns: `2000`, Dimension: `64`, Vigilance: `0.75`, Alpha: `0.001`, Learning rate: `1.0`, Seed: `42`, Threads: `4`
- Platform: `macOS-27.2.1-arm64-arm-64bit` | Python: `3.12.7`

| Mode | Stage | Impl | Patterns/s | p50 (µs) | p99 (µs) | Cats |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| art1 | train | Python | 568.6 | 1741.92 | 3554.38 | 1481 |
| art1 | train | Rust 1T | 46,889.3 | 21.21 | 41.12 | 1481 |
| art1 | train | Rust 4T | 17,194.3 | 52.58 | 148.08 | 1481 |
| art1 | predict | Python | 230.6 | — | — | 1481 |
| art1 | predict | Rust 1T | 23,721.6 | — | — | 1481 |
| art1 | predict | Rust 4T | 95,097.1 | — | — | 1481 |
| fuzzy | train | Python | 281.6 | 3616.83 | 6926.08 | 1350 |
| fuzzy | train | Rust 1T | 19,802.8 | 52.29 | 94.67 | 1350 |
| fuzzy | train | Rust 4T | 17,286.4 | 55.42 | 131.04 | 1350 |
| fuzzy | predict | Python | 142.0 | — | — | 1350 |
| fuzzy | predict | Rust 1T | 10,614.1 | — | — | 1350 |
| fuzzy | predict | Rust 4T | 40,935.2 | — | — | 1350 |

## Parity Verification

- **art1**: train py/1T=`1.0000`, train 1T/4T=`1.0000`, predict py/1T=`1.0000`, predict 1T/4T=`1.0000`
- **fuzzy**: train py/1T=`1.0000`, train 1T/4T=`1.0000`, predict py/1T=`1.0000`, predict 1T/4T=`1.0000`
