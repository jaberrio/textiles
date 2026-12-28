# BetterBench compare (offline, per-category decode t/s)

| category | A med | B med | Δ% | 95% CI | verdict |
|---|--:|--:|--:|---|---|
| chat | 98.6 | 97.9 | -0.98% | [-1.1%,-0.9%] | SIG |
| code | 120.7 | 119.7 | -0.72% | [-0.8%,-0.7%] | SIG |
| file_edit | 128.3 | 127.6 | -0.76% | [-0.9%,-0.6%] | SIG |
| json | 134.0 | 133.2 | -0.76% | [-0.9%,-0.7%] | SIG |
| math | 138.8 | 137.7 | -0.76% | [-0.8%,-0.7%] | SIG |
| prose | 91.0 | 90.1 | -0.67% | [-0.8%,-0.5%] | SIG |
| reasoning | 100.5 | 99.6 | -0.81% | [-0.9%,-0.7%] | SIG |
| summarization | 126.5 | 125.4 | -0.77% | [-0.9%,-0.7%] | SIG |

*Cross-file compares are unpaired in time; prefer `betterbench ab` for interleaved, drift-cancelled comparisons.*
