# Benchmarks & Coverage

Measured on **Apple M3 Pro** (`arm64`, 11 cores, 18 GiB RAM, macOS) with `rustc 1.100.0` (`--release`) vs. `Python 3.15.2` (same host) and upstream `eth-sri/lmql`.

## 1. Code Coverage (`cargo llvm-cov --workspace --summary-only`)

| File | Region Coverage | Function Coverage | Line Coverage |
| :--- | ---: | ---: | ---: |
| `lmql-core/src/decoder.rs` | 87.10% | 87.50% | 86.32% |
| `lmql-core/src/constraints.rs` | 74.34% | 100.00% | 79.63% |
| `lmql-core/src/parser.rs` | 72.78% | 58.33% | 74.07% |
| **Workspace Total** *(incl. CLI)* | **70.35%** | **73.33%** | **73.85%** |

## 2. Footprint, Startup & Microbenchmarks

| Metric / Operation | `lmql-rs` (Rust) | Upstream `eth-sri/lmql` (Python) | Comparison |
| :--- | ---: | ---: | :--- |
| **Standalone Binary Size** | **2.72 MiB** | Python + `lmql` + `ast` + `aiohttp` | Single native binary |
| **Cold Startup (5-run median)** | **5.08 ms** | **23.61 ms** (`python3 -c ""` bare stdlib) | **4.65× faster** cold start |
| `parse_query(100x)` | **114.67 ms** | Python AST transform compiler | ~1.15 ms per query |
| `compute_token_mask(1000-vocab, 100x)` | **12.57 ms** | Python `follow_map` interpreter | ~125 µs per 1k-vocab mask |
| `execute_query(100x)` | **11.15 ms** | Python async `dclib` loop | ~111 µs per constrained run |

Reproduce locally:
```bash
cargo run --release -p lmql-core --example bench
cargo llvm-cov --workspace --summary-only
```
