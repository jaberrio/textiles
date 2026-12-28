## End-to-end

| Metric | Main | PR | Delta | Verdict |
|---|---:|---:|---:|---|
| Decode, 1 stream, weighted (t/s) | 115.18 | 115.19 | +0.01% | Faster |
| Decode, 16 streams, total (t/s) | 266.12 | 267.02 | +0.34% | Noise |
| Prefill 32K, cold (t/s) | 3,088.87 | 3,158.31 | +2.25% | Noise |
| Decode at 128K (t/s) | 90.54 | 90.19 | -0.39% | Noise |
| Peak GPU memory (GiB) | 70.641 | 70.638 | -0.003 GiB | Observed peak |

<details><summary>Full matrix</summary>

### Single-stream decode

| Category | Weight | Main median t/s | PR median t/s | Paired mean delta | 95% CI | Verdict |
|---|---:|---:|---:|---:|---:|---|
| Code | 30% | 120.35 | 120.31 | +0.043% | -0.014% to +0.100% | Noise |
| Reasoning | 20% | 100.11 | 100.12 | +0.035% | -0.062% to +0.133% | Noise |
| Prose | 15% | 90.70 | 90.63 | -0.017% | -0.105% to +0.070% | Noise |
| JSON | 15% | 133.82 | 133.78 | +0.041% | -0.091% to +0.172% | Noise |
| File edit | 10% | 127.86 | 128.06 | +0.083% | +0.013% to +0.153% | Faster |
| Summarization | 10% | 125.89 | 126.01 | +0.044% | -0.007% to +0.095% | Noise |
| Chat | 0% | 98.42 | 98.34 | -0.131% | -0.204% to -0.057% | Slower |
| Math | 0% | 138.31 | 138.31 | +0.067% | -0.031% to +0.164% | Noise |

BetterBench weights the category medians. Its category verdicts use paired means. Applying its paired test to 20 weighted pass scores gives +0.038% (95% CI +0.002% to +0.075%).

### Fresh prompt processing

| Prompt | Main t/s (range) | PR t/s (range) | Delta | Median TTFT, main → PR | Verdict |
|---|---:|---:|---:|---:|---|
| 2K | 2,383.44 (2,376.8–2,408.3) | 2,385.93 (2,336.4–2,397.8) | +0.10% | 0.859 → 0.858 s | Noise |
| 4K | 2,693.62 (2,670.6–2,706.1) | 2,737.47 (2,729.3–2,737.6) | +1.63% | 1.521 → 1.496 s | Faster |
| 8K | 2,884.30 (2,881.2–2,917.9) | 2,939.28 (2,922.4–3,005.4) | +1.91% | 2.840 → 2.787 s | Faster |
| 16K | 3,027.07 (3,021.6–3,032.9) | 3,078.38 (3,070.3–3,085.6) | +1.70% | 5.412 → 5.322 s | Faster |
| 32K | 3,088.87 (3,087.490–3,134.278) | 3,158.31 (3,134.250–3,224.887) | +2.25% | 10.608 → 10.375 s | Noise |
| 64K | 3,113.14 (3,112.7–3,113.2) | 3,163.05 (3,162.3–3,167.2) | +1.60% | 21.051 → 20.719 s | Faster |
| 128K | 3,062.13 (3,061.9–3,068.5) | 3,115.97 (3,114.7–3,116.8) | +1.76% | 42.804 → 42.065 s | Faster |

Each row shows the median and range of three runs per build. Overlapping ranges count as noise. The server counted exactly 32,768 fresh tokens for all six 32K requests. At 2K, 4K, 16K and 128K, the third request was one token short on both builds. Rates use actual counts.

### Decode at depth and concurrency

| Workload | Main t/s (range) | PR t/s (range) | Delta | Verdict |
|---|---:|---:|---:|---|
| Decode at 32K | 97.95 (93.0–98.3) | 98.08 (92.8–98.3) | +0.14% | Noise |
| Decode at 128K | 90.54 (89.6–98.1) | 90.19 (89.5–97.9) | -0.39% | Noise |
| C1 aggregate | 96.79 (96.1–97.6) | 96.45 (95.8–97.3) | -0.35% | Noise |
| C2 aggregate | 126.95 (123.6–127.4) | 126.13 (123.5–126.9) | -0.65% | Noise |
| C4 aggregate | 160.86 (159.7–161.9) | 161.52 (161.0–164.6) | +0.41% | Noise |
| C8 aggregate | 209.14 (202.8–210.8) | 206.35 (202.2–207.4) | -1.34% | Noise |
| C16 aggregate | 266.12 (265.6–267.8) | 267.02 (264.9–267.7) | +0.34% | Noise |

Depth uses greedy completions of up to 192 tokens. It counts tokens after the first and divides by elapsed time from the first streamed token to the last. C1–C16 divide all generated tokens by batch wall time, including prefill and queueing. Each batch contains 16 requests, two per category, capped at 128 tokens each.

### Peak memory

| Counter | Main (GiB) | PR (GiB) | Difference |
|---|---:|---:|---:|
| Device GTT + VRAM during 32K requests | 67.078 | 67.081 | +0.004 |
| Device GTT + VRAM across the matrix | 70.641 | 70.638 | -0.003 |
| Container memory.peak | 41.881 | 43.530 | +1.648 |
| Engine RSS high-water mark | 1.121 | 1.069 | -0.052 |
| Host in use | 84.386 | 84.388 | +0.002 |

GPU memory is the highest simultaneous GTT + VRAM sample, polled every 0.5 seconds. The counters overlap on this unified-memory system. Do not add them.

</details>
