# Agnes 3.1 Pro · Dyluhn with seven proposals

Complete BetterBench run on `d6979a0`, a local extension of [draft #73](https://github.com/peonist-ai/textiles/pull/73) at `fd56bfc`. Main was excluded.

**39.41 t/s weighted single-stream decode** with 274.6 ms weighted time to first token. Four streams delivered **42.49 t/s aggregate**. Peak device allocation across the recorded benchmark was **90.72 GiB**.

ZFlow, Ryzen AI Max+ 395, Radeon 8060S, 128 GB unified memory. Halogen 0.27.1 in native chat mode, four slots and 131,072 context. [BetterBench 26.12.2.2](https://github.com/GGZ14/BetterBench/tree/fee1c8078f8c6ce1a90ad02a68e666a219a40a2f) ran with `--passes 20` in separate phases on the same server. Decode used high reasoning by default, temperature 0.7, top-p 0.95 and top-k 20. The prefill phase used temperature zero.

[Cold prefill, output checks, 32K and near-128K decode and disk cache replay](PROBES.md)

[Code review and fix](REVIEW.md) · [Complete local patch](agnes-73-final.patch) · [Offline audit](audit.py)

## Single-stream decode

Each category has three warmups followed by 20 measured requests. BetterBench weights the **category medians**. Chat and math still run with zero weight. Rates count reasoning and answer tokens after the first token.

| Category | Weight | Median t/s | IQR t/s | Median TTFT (ms) | Answer started | Hit token cap |
|---|---:|---:|---:|---:|---:|---:|
| chat | 0% | 34.25 | 7.68 | 289.0 | 0/20 | 20/20 |
| code | 30% | 38.57 | 6.84 | 267.4 | 7/20 | 17/20 |
| file_edit | 10% | 46.65 | 4.04 | 296.2 | 15/20 | 10/20 |
| json | 15% | 48.67 | 9.67 | 271.8 | 15/20 | 10/20 |
| math | 0% | 48.88 | 6.43 | 242.6 | 9/20 | 16/20 |
| prose | 15% | 31.85 | 9.30 | 258.6 | 3/20 | 17/20 |
| reasoning | 20% | 34.90 | 7.72 | 274.5 | 0/20 | 20/20 |
| summarization | 10% | 41.20 | 5.69 | 303.0 | 7/20 | 19/20 |
| **Weighted** | **100%** | **39.41** | | **274.6** | | |

BetterBench recorded 63,285 completion tokens. The weighted p99 gap between streamed updates was 94.8 ms. One update can contain several tokens.

**Time to answer.** 56/160 requests reached answer text, with a median of 5.74 s among those that did. 129/160 reached BetterBench’s per-prompt output limit. 104 ran out of tokens during reasoning and 25 more hit the cap after starting an answer. A successful server response does not imply a complete or correct answer.

**Cache.** 160/160 requests reported prefix reuse. The server reported 277 cached tokens per request despite fresh nonces.

### Why the earlier quick score is a reference only

The earlier [five-pass Dyluhn run](48b132f-quick-decode.json) on `48b132f` scored **41.52 t/s**. The new run used the same corpus, model and draft revision. The first five prompt IDs match within each category. The builds, nonces, number of warmups and unseeded samples differ. No paired speedup or regression can be inferred.

| Category | Quick `48b132f` t/s | 20 passes `d6979a0` t/s | Contribution to gap (t/s) |
|---|---:|---:|---:|
| code | 42.81 | 38.57 | -1.27 |
| file_edit | 42.81 | 46.65 | +0.38 |
| json | 48.38 | 48.67 | +0.04 |
| prose | 33.36 | 31.85 | -0.23 |
| reasoning | 39.07 | 34.90 | -0.83 |
| summarization | 43.24 | 41.20 | -0.20 |
| **Weighted** | **41.52** | **39.41** | **-2.11** |

**Prompt mix sensitivity.** The quick test repeats the first code and reasoning prompts twice in five trials. In the 20-pass test, each appears five times in 20. Using only the new data, I enumerated every five-request subset with the old per-category prompt counts, without replacement. The weighted average of those subset medians is **40.28 t/s**. That indicates how the shorter test can move the score on the same build. This calculation cannot isolate the effect of the code changes.

For scale, cutting this one 20-pass run into four consecutive five-pass groups produces 40.61, 38.29, 39.37, 40.80 t/s. These are slices of the same measurements with different prompt mixes, not new benchmarks or confidence intervals.

[Native decode report](decode-native.md) · [Category data](decode.csv) · [Raw results](ag20dyl/d6979a0-decode.json)

## Prompt processing

Two warmups and eight measured prompts per depth. The target is an approximate prompt size. The model tokenizer determines the actual length. BetterBench divides all prompt tokens by time to first token (TTFT). The last column subtracts cached tokens first, then takes the median of the eight rates. Both include request overhead.

| Target | Median prompt tokens | Median cached | TTFT (s) | BetterBench t/s | Fresh tokens / TTFT (t/s) |
|---|---:|---:|---:|---:|---:|
| 2K | 1,803.5 | 277 | 1.367 | 1,317.7 | 1,115.7 |
| 8K | 6,191.5 | 277 | 3.983 | 1,556.3 | 1,486.7 |
| 16K | 12,071.5 | 277 | 7.488 | 1,611.7 | 1,574.8 |
| 32K | 23,852.5 | 277 | 14.541 | 1,639.2 | 1,620.1 |
| 64K | 47,364 | 277 | 28.374 | 1,670.1 | 1,660.3 |

These lengths and timing boundaries differ from the fixed, cold engine probes. A 32K target should not be read as an exact 32,768-token measurement.

[Native prefill report](prefill-native.md) · [Prefill data](prefill.csv) · [Raw results](ag20dyl/d6979a0-prefill.json)

## Aggregate throughput

Each level runs a separate group of 48 requests. Aggregate counts all generated tokens divided by group wall time, including prefill. The per-stream column is the median decode rate. The aggregate C1 row and the weighted single-stream score use different prompt mixes and different timing boundaries.

| Streams | Successes | Aggregate t/s | Per-stream t/s | Median TTFT (ms) | Elapsed (s) |
|---|---:|---:|---:|---:|---:|
| 1 | 48/48 | 36.97 | 40.38 | 273.1 | 538.2 |
| 2 | 48/48 | 37.03 | 21.05 | 466.5 | 536.0 |
| 4 | 48/48 | 42.49 | 12.59 | 607.1 | 463.5 |

Four streams increased aggregate throughput by 14.9% over C1. The median per-stream rate fell from 40.38 to 12.59 t/s. All 144 requests reported some prefix reuse. These totals include the entire group wall time. The short, synchronized decode-only probes in the older draft used a different timing window.

[Native concurrency report](concurrency-native.md) · [Concurrency data](concurrency.csv) · [Raw results](ag20dyl/d6979a0-concurrency.json)

## GPU usage

| Phase | Minutes | Peak VRAM + GTT (GiB) | Mean GPU clock (MHz) | Peak GPU sensor (°C) |
|---|---:|---:|---:|---:|
| decode | 32.8 | 65.76 | 2646 | 79 |
| prefill | 10.2 | 90.72 | 2216 | 81 |
| concurrency | 25.6 | 90.72 | 2741 | 81 |

Samples are device-wide VRAM plus GTT every 250 ms while the client was running. A phase can retain allocations from a previous phase. These counters include other device allocations and can miss short spikes. Halogen’s own allocation pool uses different accounting.

[Device samples](ag20dyl/1-ast20dyl-hw.csv) · [Phase times and fingerprints](ag20dyl/1-ast20dyl.jsonl) · [Runtime file hashes](runtime.sha256)

![Device allocation over time and by workload](gpu-allocation.png)

[Allocation by workload](gpu-windows.csv) · [Access times used for group boundaries](request-timestamps.txt)

## Verification

All 160 decode requests, 40 prefill measurements and 144 concurrency requests returned results. The test runner verified the 34 runtime files, tokenizer and Dyluhn weights before the run. The phase SHA-256 digests match the captured files. The weighted score agrees with an independent reconstruction from stream gaps. The normal four-slot, three-proposal service returned healthy after the run.
