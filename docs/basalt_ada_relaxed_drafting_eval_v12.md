# Basalt-Ada `relaxed-drafting` Accuracy vs. Throughput Evaluation (`iter/v12`)

- **Generated At**: `2026-12-08T02:12:56+0800`
- **Preset / Build**: `mode=gsq` · `build=v12` · `temperature=0.6`
- **Seeds**: `[42, 43, 44, 45, 46]` · **C++20 Compiler**: `/usr/bin/g++-15` · **Max Tokens**: `6144` · **Ledger Context**: `~32768 tokens`

## 1. Pareto Summary Across `relaxed-drafting` Thresholds

> Polarity reminder: `cv->draft_prob(a) >= P` accepts a draft token only when the target model assigns it probability `>= P` (outside `<tool_call>` and non-special tokens `< 248044`). **`P = 0.0` is 100% strictly lossless**; larger `P` (`0.40`) is stricter, smaller `P` (`0.20`) is looser.

| `rd` (`P`) | C++20 Compile % | C++20 `Pass@1` | C++20 `Pass@k` | Multi-Hop Ledger EM | `<tool_call>` Valid % | Mean Decode `tok/s` | Mean `server_dl` | `relaxed_kept` % | Speedup vs `rd=0.0` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.00`** | 62.5% | **50.0%** | **100.0%** (`k=5`) | **100.0%** | **100.0%** | **345.0** | 4.15 | 0.0% | 1.000x |
| **`0.40`** | 62.5% | **45.0%** | **87.5%** (`k=5`) | **100.0%** | **100.0%** | **356.6** | 4.37 | 3.2% | 1.034x |
| **`0.35`** | 62.5% | **42.5%** | **75.0%** (`k=5`) | **100.0%** | **100.0%** | **367.5** | 4.56 | 3.4% | 1.065x |
| **`0.30`** | 75.0% | **55.0%** | **100.0%** (`k=5`) | **100.0%** | **100.0%** | **370.2** | 4.59 | 3.9% | 1.073x |
| **`0.20`** | 67.5% | **52.5%** | **87.5%** (`k=5`) | **100.0%** | **100.0%** | **372.4** | 4.66 | 5.0% | 1.079x |

## 2. Per-Problem C++20 Unit-Test Breakdown

| Problem ID | Title | `rd=0.00` | `rd=0.40` | `rd=0.35` | `rd=0.30` | `rd=0.20` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `cpp01_constexpr_crc32` | Compile-time & runtime IEEE 802.3 CRC-32 | `1/5` | `1/5` | `0/5` | `3/5` | `0/5` |
| `cpp02_move_ring_queue` | Bounded move-aware RingQueue<T, Cap> | `1/5` | `2/5` | `1/5` | `2/5` | `2/5` |
| `cpp03_interval_set` | Half-open disjoint IntervalSet with coalescing & removal | `2/5` | `0/5` | `0/5` | `1/5` | `2/5` |
| `cpp04_lru_ttl_cache` | O(1) LruTtlCache<K, V> with expiration & capacity eviction | `2/5` | `2/5` | `2/5` | `3/5` | `1/5` |
| `cpp05_lex_topo_sort` | Lexicographically smallest topological sort with cycle & duplicate-edge handling | `5/5` | `5/5` | `4/5` | `4/5` | `5/5` |
| `cpp06_strict_utf8` | RFC 3629 strict UTF-8 decoder rejecting overlongs & surrogates | `3/5` | `2/5` | `5/5` | `3/5` | `4/5` |
| `cpp07_dijkstra_path` | 64-bit Dijkstra shortest path with exact route reconstruction | `4/5` | `2/5` | `4/5` | `5/5` | `5/5` |
| `cpp08_arith_parser` | Recursive-descent 64-bit arithmetic evaluator with unary +/- & error safety | `2/5` | `4/5` | `1/5` | `1/5` | `2/5` |
