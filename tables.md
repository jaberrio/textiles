## End-to-end

| Metric | Main | PR | Delta | Verdict |
|---|---:|---:|---:|---|
| Decode, 1 stream, weighted (t/s) | 115.23 | 115.19 | -0.04% | Noise |
| Decode, 16 streams, total (t/s) | 267.07 | 267.93 | +0.32% | Noise |
| Prefill 32K, cold (t/s) | 2,764.67 | 3,126.58 | +13.09% | Faster |
| Decode at 128K (t/s) | 90.39 | 90.34 | -0.06% | Noise |
| Peak GPU memory (GiB) | 71.59 | 70.65 | -0.94 GiB | Observed peak |

<details><summary>Full matrix</summary>

### Single-stream decode

| Category | Weight | Main median t/s | PR median t/s | Paired mean delta | 95% CI | Verdict |
|---|---:|---:|---:|---:|---:|---|
| Code | 30% | 120.29 | 120.33 | -0.054% | -0.111% to +0.004% | Noise |
| Reasoning | 20% | 100.20 | 100.14 | +0.002% | -0.051% to +0.055% | Noise |
| Prose | 15% | 90.74 | 90.64 | -0.019% | -0.088% to +0.050% | Noise |
| JSON | 15% | 133.79 | 133.68 | -0.054% | -0.099% to -0.009% | Slower |
| File edit | 10% | 128.19 | 128.11 | -0.026% | -0.062% to +0.010% | Noise |
| Summarization | 10% | 126.09 | 126.02 | +0.011% | -0.062% to +0.084% | Noise |
| Chat | 0% | 98.38 | 98.47 | +0.145% | +0.036% to +0.254% | Faster |
| Math | 0% | 138.49 | 138.51 | -0.004% | -0.066% to +0.058% | Noise |

BetterBench weights the category medians. Its category verdicts use paired means. Applying its paired test to 20 weighted pass scores gives -0.030% (95% CI -0.060% to +0.00011%).

### Fresh prompt processing

| Prompt | Main t/s (range) | PR t/s (range) | Delta | Median TTFT, main → PR | Verdict |
|---|---:|---:|---:|---:|---|
| 2K | 2,330.95 (2,324.4–2,369.7) | 2,322.53 (2,300.6–2,329.9) | -0.36% | 0.878 → 0.882 s | Noise |
| 4K | 2,663.16 (2,609.9–2,668.0) | 2,701.13 (2,699.2–2,701.3) | +1.43% | 1.538 → 1.516 s | Faster |
| 8K | 2,578.35 (2,498.0–2,587.9) | 2,896.14 (2,890.4–2,917.9) | +12.33% | 3.177 → 2.829 s | Faster |
| 16K | 2,706.30 (2,705.7–2,710.8) | 3,028.81 (3,027.0–3,033.7) | +11.92% | 6.054 → 5.409 s | Faster |
| 32K | 2,764.67 (2,763.9–2,809.3) | 3,126.58 (3,076.1–3,173.8) | +13.09% | 11.852 → 10.480 s | Faster |
| 64K | 2,767.53 (2,764.5–2,768.8) | 3,116.42 (3,110.8–3,117.0) | +12.61% | 23.680 → 21.029 s | Faster |
| 128K | 2,727.48 (2,726.2–2,727.9) | 3,064.72 (3,062.1–3,067.7) | +12.36% | 48.056 → 42.768 s | Faster |

Prefill, depth and aggregate throughput show the median and range of three runs per build. Overlapping ranges count as noise.

### Decode at depth and concurrency

| Workload | Main t/s (range) | PR t/s (range) | Delta | Verdict |
|---|---:|---:|---:|---|
| Decode at 32K | 97.51 (92.9–98.5) | 98.20 (93.1–98.6) | +0.71% | Noise |
| Decode at 128K | 90.39 (89.5–98.1) | 90.34 (89.5–97.7) | -0.06% | Noise |
| C1 aggregate | 96.65 (95.9–97.3) | 96.76 (96.0–97.4) | +0.11% | Noise |
| C2 aggregate | 126.95 (123.5–127.2) | 127.18 (123.5–127.2) | +0.19% | Noise |
| C4 aggregate | 161.72 (161.4–164.9) | 161.38 (160.4–161.7) | -0.21% | Noise |
| C8 aggregate | 206.63 (205.0–210.8) | 203.86 (202.7–210.8) | -1.34% | Noise |
| C16 aggregate | 267.07 (265.3–267.4) | 267.93 (263.5–269.0) | +0.32% | Noise |

Depth uses greedy completions of up to 192 tokens. It counts tokens after the first and divides by elapsed time from the first streamed token to the last. C1–C16 divide all generated tokens by batch wall time, including prefill and queueing. Each batch contains 16 requests, two per category, capped at 128 tokens each.

### Peak memory

| Counter | Main (GiB) | PR (GiB) | Difference |
|---|---:|---:|---:|
| Device GTT + VRAM during 32K requests | 67.954 | 67.077 | -0.876 |
| Device GTT + VRAM across the matrix | 71.587 | 70.648 | -0.939 |
| Container memory.peak | 27.834 | 25.920 | -1.914 |
| Engine RSS high-water mark | 1.093 | 1.069 | -0.024 |
| Host in use | 85.433 | 84.295 | -1.139 |

GPU memory is the highest simultaneous GTT + VRAM sample, polled every 0.5 seconds. The counters overlap on this unified-memory system. Do not add them.

</details>
