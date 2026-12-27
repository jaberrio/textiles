# BetterBench compare (offline, per-category decode t/s)

| category | A med | B med | Δ% | 95% CI | verdict |
|---|--:|--:|--:|---|---|
| chat | 98.6 | 98.7 | -0.23% | [-0.4%,-0.0%] | SIG |
| code | 120.7 | 120.7 | +0.04% | [-0.0%,+0.1%] | noise |
| file_edit | 128.3 | 128.4 | -0.01% | [-0.1%,+0.1%] | noise |
| json | 134.0 | 134.1 | -0.04% | [-0.1%,+0.0%] | noise |
| math | 138.8 | 138.6 | -0.06% | [-0.1%,+0.0%] | noise |
| prose | 91.0 | 91.0 | +0.12% | [+0.0%,+0.2%] | SIG |
| reasoning | 100.5 | 100.4 | -0.00% | [-0.1%,+0.1%] | noise |
| summarization | 126.5 | 126.3 | -0.00% | [-0.1%,+0.1%] | noise |

*Cross-file compares are unpaired in time; prefer `betterbench ab` for interleaved, drift-cancelled comparisons.*
