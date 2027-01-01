# Agnes 3.1 Pro · ZFlow results

## End-to-end

| Metric | Stock `869f4f8` | Head `25c7cc6` | Delta | Verdict |
|---|---:|---:|---:|---|
| Decode, 1 stream, weighted (t/s) | 31.43 | 37.45 | +19.1% | faster (quick) |
| Decode, 4 streams, aggregate (t/s) | 57.24 | 61.11 | +6.8% | faster |
| Cold 32K engine prefill (t/s) | 1,019.1 | 1,807.1 | +77.3% | faster |
| Decode at 130,944 tokens (t/s) | 6.63 | 6.75 | +1.8% | noise |
| Peak GPU allocation, matched sequence (GiB) | 70.18 | 98.54 | +28.36 | higher |

<details><summary>Full matrix</summary>

**BetterBench `--quick`, single-stream decode**

| Metric | Stock `869f4f8` | Head `25c7cc6` | Delta | Verdict |
|---|---:|---:|---:|---|
| Weighted C1 (t/s) | 31.43 | 37.45 | +19.1% | faster (quick) |
| Decode, code | 31.89 | 40.26 | +26.3% | faster |
| Decode, reasoning | 27.94 | 32.44 | +16.1% | faster |
| Decode, prose | 25.29 | 29.72 | +17.5% | faster |
| Decode, json | 37.27 | 42.64 | +14.4% | faster |
| Decode, file_edit | 34.92 | 39.85 | +14.1% | faster |
| Decode, summarization | 34.05 | 40.45 | +18.8% | faster |
| Decode, chat | 27.36 | 30.32 | +10.8% | faster |
| Decode, math | 35.16 | 42.86 | +21.9% | faster |
| C1 weighted median first token (ms) | 315.4 | 273.5 | −13.3% | descriptive |
| Peak, C1 decode only (GiB) | 64.44 | 65.76 | +1.31 | higher |

Five measured requests per category. Category rates and deltas use medians. Verdicts use BetterBench’s offline comparison of paired means. Chat and math have zero weight. The original `70b2fb2` JSON median fell 5.2%. At `25c7cc6` its median changed by +14.4%, with a mean change of +13.3% and a 95% interval of +5.9% to +20.7%.

BetterBench reports the weighted sum of category medians and gives verdicts per category only. For the weighted verdict I applied its paired test to five scores, weighting the category rates at each matching pass index. The mean changed by +16.6% (95% interval +12.0% to +21.1%).

The runs share prompt IDs and settings. They ran at different times with fresh nonces and no fixed sampling seed. The head decoded faster on 29/30 pairs with the same number of completion tokens (median +16.5%) and 12/12 pairs where both produced answer text (median +14.5%). Both subsets were selected after the run. All 40 requests on each side count toward the category results.

The first token can be part of reasoning. Across the 12 pairs with answer text on both sides, median time to first answer went from 5.54 to 5.34 seconds. The head started answering sooner on 6/12 pairs.

**Matched cold prefill**

| Actual prompt tokens | Pairs | Stock t/s | Head t/s | Delta | Mean TTFT (s) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| 2,308–2,337 | 3 | 662.8 | 1,006.4 | +51.8% | 3.52 → 2.32 | faster |
| 8,332–8,444 | 3 | 999.7 | 1,022.5 | +2.3% | 8.42 → 8.23 | faster |
| 16,519–16,588 | 3 | 1,012.1 | 1,015.8 | +0.4% | 16.38 → 16.33 | noise |
| 32,945–33,009 | 3 | 1,019.1 | 1,807.1 | +77.3% | 32.41 → 18.30 | faster |
| 65,330 | 1 | 1,021.1 | 1,783.9 | +74.7% | 64.02 → 36.75 | one pair |

These are identical uncached prompts. Throughput uses total fresh tokens divided by total engine prefill time. TTFT measures time to first visible text. [Earlier BetterBench prefill results](https://github.com/jaberrio/textiles/tree/90ed8416a39437938fd2179e2a779527456c745a) cover `70b2fb2` only. The nominal 32K bucket in that run was about 24K tokens.

**Concurrency, deep context and memory**

| Metric | Stock `869f4f8` | Head `25c7cc6` | Delta | Verdict |
|---|---:|---:|---:|---|
| Aggregate decode, C1 (t/s) | 38.07 | 41.26 | +8.4% | noise |
| Aggregate decode, C2 (t/s) | 43.71 | 50.86 | +16.4% | noise |
| Aggregate decode, C4 (t/s) | 57.24 | 61.11 | +6.8% | faster |
| Decode at 32,768 tokens (t/s) | 17.91 | 18.87 | +5.3% | noise |
| Decode at 130,944 tokens (t/s) | 6.63 | 6.75 | +1.8% | noise |
| Peak, concurrency and functional checks (GiB) | 71.01 | 76.44 | +5.42 | higher |
| Peak, deep-context sequence (GiB) | 73.40 | 95.73 | +22.33 | higher |
| Peak through three 32K requests (GiB) | 69.30 | 79.34 | +10.04 | higher |
| Peak during subsequent 16K requests (GiB) | 69.30 | 97.04 | +27.74 | higher |
| Peak GPU allocation, matched sequence (GiB) | 70.18 | 98.54 | +28.36 | higher |

The concurrency probe used three synchronized groups per level, up to 80 generated tokens per request. Each group counts tokens after each stream’s first token, from the earliest first token to the last output. Rates are medians. The separate long-context probe used three greedy requests at each depth with up to 96 generated tokens. Cached token counts were [0, 4096, 4096] → [0, 0, 0] at 32K and [0, 0, 0] → [0, 0, 0] near 128K. At 130,944 tokens the median time to first text changed from 127.6 to 71.7 seconds.

For these probes, “noise” means the observed ranges overlap. All speeds are in tokens per second.

</details>

## Timing by long-context request

The input length includes the chat template. Only the number near the end changed between the three prompts at a given depth. Prefix reuse was left to Halogen. Decode throughput is (completion tokens − 1) divided by the interval between the first and last streamed text. That interval excludes TTFT. These repeated synthetic prompts measure context scaling, not the BetterBench score.

| Prompt tokens | Program | Request | Cached | TTFT (s) | Generated | Decode t/s |
|---:|---|---:|---:|---:|---:|---:|
| 32,768 | `869f4f8` | 1 | 0 | 42.87 | 92 | 17.91 |
| 32,768 | `869f4f8` | 2 | 4,096 | 27.84 | 96 | 18.67 |
| 32,768 | `869f4f8` | 3 | 4,096 | 27.96 | 92 | 17.89 |
| 32,768 | `25c7cc6` | 1 | 0 | 31.02 | 96 | 19.59 |
| 32,768 | `25c7cc6` | 2 | 0 | 18.32 | 96 | 18.87 |
| 32,768 | `25c7cc6` | 3 | 0 | 18.35 | 92 | 18.19 |
| 130,944 | `869f4f8` | 1 | 0 | 127.60 | 94 | 6.26 |
| 130,944 | `869f4f8` | 2 | 0 | 127.63 | 92 | 6.91 |
| 130,944 | `869f4f8` | 3 | 0 | 127.70 | 92 | 6.63 |
| 130,944 | `25c7cc6` | 1 | 0 | 71.67 | 92 | 6.77 |
| 130,944 | `25c7cc6` | 2 | 0 | 71.59 | 96 | 6.53 |
| 130,944 | `25c7cc6` | 3 | 0 | 71.84 | 92 | 6.75 |

## Concurrent requests

Three synchronized groups per level. Steady decode is measured between the earliest first text and the latest final text, counting every completion token except the first token per request. Served throughput includes prefill and request overhead. Medians over the groups are shown along with pooled median TTFT.

| Clients | Program | Generated | Decode t/s | Served t/s | p50 TTFT (ms) |
|---:|---|---:|---:|---:|---:|
| 1 | `869f4f8` | 240 | 38.07 | 28.42 | 751.4 |
| 1 | `25c7cc6` | 240 | 41.26 | 31.27 | 643.0 |
| 2 | `869f4f8` | 480 | 43.71 | 33.23 | 1154.4 |
| 2 | `25c7cc6` | 480 | 50.86 | 40.50 | 843.3 |
| 4 | `869f4f8` | 960 | 57.24 | 42.28 | 2008.2 |
| 4 | `25c7cc6` | 960 | 61.11 | 48.92 | 1369.3 |

## Output checks

| Check | Outcome |
|---|---|
| Ordered router and sparse selection | 13/13 prompts with identical reply and top-20 logprob hashes over 169 output positions |
| Additional 64-token controls, ordered | 6/6 identical text hashes, cases [True, True, True, True, True, True] |
| Additional 64-token controls, ordinary | 3/6 identical text hashes, cases [True, True, False, False, True, False] |
| Scratch transition, ordered | 9/9 identical text hashes. Five generated tokens per prompt at 15, 16, 64, 76, 77, 78, 191, 192 and 193 input tokens. |
| Ordinary first-token log probabilities | 3/3 top tokens agree. Among 12 shared entries in the three pairs of top-five lists, the largest absolute log probability difference is 1.14808. This describes those entries only. |
| Matched cold sequence | 14/16 text hashes match including the seeded request. Differences in ['greedy', 'needle:208'] |
| Exact lengths, ordinary | 32768:10 text True logprobs False, 4097:3 text True logprobs False, 4098:3 text True logprobs False |
| Disk cache | 33,737 prompt tokens. Cold, RAM and post-restart cached counts [0, 33730, 33730]. All three returned SKY-9407 with identical hashes. |
| Google IFEval diagnostic | Two runs of eight single-constraint examples per build. Stock [8, 7], head [7, 8]. See [per-key scores](IFEval-subset.json). |

The single-constraint test uses the first instance of each of eight predetermined instruction classes in the official dataset. It can detect a large functional regression on those examples, but cannot establish equivalence on the full 541-prompt suite. Runs use temperature 0, 512 generated tokens at most and reasoning disabled. The `cutoff` field identifies outputs stopped at that limit. Truncated responses remain in the scores.

The six extra controls use greedy, top-k 1, and four sampled requests including high reasoning and open top-k. A text hash tests the concatenated reasoning and answer text. An ordered diagnostic is a separate graph with both prefill routing and sparse selection held to a consistent order. Its timings never enter performance rows.

## Boundary repeatability

Each column uses a separate server start and the same three uncached prompts. Values are probabilities of the first generated token (an opening brace) derived from the returned log probabilities. The repeat was requested after observing the first comparison. Neither pass estimates the full distribution or separates implementation effects from run-to-run variation.

| Prompt tokens | Stock 1 | Stock 2 | Head 1 | Head 2 | Distinct replies |
|---|---:|---:|---:|---:|---:|
| 32,768 | 95.86% | 79.07% | 90.08% | 98.68% | 1 |
| 4,097 | 90.84% | 93.06% | 94.27% | 89.01% | 1 |
| 4,098 | 86.98% | 87.46% | 95.84% | 91.21% | 1 |
