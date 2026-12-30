# BetterBench compare (offline, per-category decode t/s)

| category | A med | B med | Δ% | 95% CI | verdict |
|---|--:|--:|--:|---|---|
| chat | 102.6 | 110.8 | +10.03% | [+8.0%,+12.1%] | SIG |
| code | 126.4 | 131.7 | +4.32% | [+2.4%,+6.3%] | SIG |
| file_edit | 136.2 | 144.2 | +3.53% | [+2.1%,+5.0%] | SIG |
| json | 140.2 | 139.8 | +2.05% | [-0.2%,+4.3%] | noise |
| math | 137.4 | 143.0 | +5.70% | [+2.0%,+9.4%] | SIG |
| prose | 104.2 | 111.3 | +6.30% | [+4.2%,+8.4%] | SIG |
| reasoning | 104.9 | 110.3 | +4.49% | [+1.5%,+7.5%] | SIG |
| summarization | 113.7 | 123.2 | +9.87% | [+5.7%,+14.0%] | SIG |

*Cross-file compares are unpaired in time; prefer `betterbench ab` for interleaved, drift-cancelled comparisons.*
