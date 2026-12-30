# BetterBench compare (offline, per-category decode t/s)

| category | A med | B med | Δ% | 95% CI | verdict |
|---|--:|--:|--:|---|---|
| chat | 99.3 | 100.3 | +1.63% | [+1.2%,+2.1%] | SIG |
| code | 123.3 | 121.8 | +0.05% | [-0.5%,+0.6%] | noise |
| file_edit | 132.8 | 133.6 | -0.02% | [-0.6%,+0.6%] | noise |
| json | 137.6 | 136.4 | -0.55% | [-1.2%,+0.1%] | noise |
| math | 134.6 | 133.4 | +0.57% | [-0.4%,+1.6%] | noise |
| prose | 98.7 | 100.2 | +0.98% | [+0.4%,+1.6%] | SIG |
| reasoning | 101.8 | 102.6 | +0.42% | [-0.2%,+1.0%] | noise |
| summarization | 108.0 | 111.4 | +2.08% | [+1.1%,+3.0%] | SIG |

*Cross-file compares are unpaired in time; prefer `betterbench ab` for interleaved, drift-cancelled comparisons.*
