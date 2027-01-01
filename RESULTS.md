# Agnes prefill and decode results

ZFlow, 70 W sustained, Halogen 0.27.1, four slots. Preliminary BetterBench 26.12.2.2 `--quick` results with the default sampling and reasoning settings for each phase. Rates are in tokens per second.

## BetterBench prefill

| Metric | Stock 869f4f8 | Patch 70b2fb2 | Delta | Stock TTFT | Patch TTFT | Verdict |
|---|---:|---:|---:|---:|---:|---|
| BetterBench prefill, 2K | 866.3 | 1,312.4 | +51.5% | 2.042 s | 1.364 s | faster |
| BetterBench prefill, 8K | 1,006.7 | 1,326.2 | +31.7% | 6.141 s | 4.672 s | faster |
| BetterBench prefill, 16K | 1,022.9 | 1,341.3 | +31.1% | 11.810 s | 9.034 s | faster |
| BetterBench prefill, 32K | 1,008.9 | 1,325.6 | +31.4% | 23.666 s | 17.967 s | faster |
| BetterBench prefill, 64K | 1,027.4 | 1,634.0 | +59.0% | 46.065 s | 28.957 s | faster |

Halogen reported 277 cached tokens on all 40 measured BetterBench prefill requests per build. The prefill rates include those tokens. Only the separate matched prompts had zero reported cache hits.

| BetterBench target | Stock input range | Patch input range | Stock t/s range | Patch t/s range |
|---|---:|---:|---:|---:|
| 2K | 1,755–1,816 | 1,749–1,819 | 832.2–882.8 | 1,268.9–1,334.9 |
| 8K | 6,125–6,220 | 6,166–6,235 | 1,000.2–1,021.7 | 1,314.8–1,333.4 |
| 16K | 11,814–12,190 | 12,054–12,162 | 1,009.1–1,030.7 | 1,333.7–1,344.9 |
| 32K | 23,765–23,996 | 23,690–23,917 | 1,003.9–1,015.3 | 1,317.0–1,334.8 |
| 64K | 47,279–47,486 | 47,139–47,602 | 1,001.8–1,029.4 | 1,627.6–1,639.9 |

## BetterBench decode

| Metric | Stock 869f4f8 | Patch 70b2fb2 | Delta | Stock TTFT | Patch TTFT | Verdict |
|---|---:|---:|---:|---:|---:|---|
| Decode, 1 stream, weighted (t/s) | 31.43 | 31.72 | +0.9% | 0.315 s | 0.275 s | Quick only |
| Decode, chat | 27.36 | 25.14 | -8.1% | 0.343 s | 0.297 s | noise |
| Decode, code | 31.89 | 33.57 | +5.3% | 0.308 s | 0.268 s | noise |
| Decode, file_edit | 34.92 | 34.38 | -1.5% | 0.345 s | 0.296 s | noise |
| Decode, json | 37.27 | 35.34 | -5.2% | 0.321 s | 0.278 s | slower |
| Decode, math | 35.16 | 36.46 | +3.7% | 0.308 s | 0.268 s | noise |
| Decode, prose | 25.29 | 26.12 | +3.3% | 0.270 s | 0.239 s | noise |
| Decode, reasoning | 27.94 | 28.23 | +1.0% | 0.323 s | 0.283 s | noise |
| Decode, summarization | 34.05 | 33.44 | -1.8% | 0.353 s | 0.303 s | noise |

With high reasoning and the benchmark’s output caps, 24/40 stock and 26/40 patched requests ended during reasoning. Decode throughput includes those tokens. Answer completion needs a separate test.

Decode deltas compare medians. Category verdicts use BetterBench’s offline comparison of mean differences over five passes. The builds ran sequentially. BetterBench gives no significance verdict for the weighted score, which excludes chat and math.

| Category | Mean change | 95% interval |
|---|---:|---:|
| chat | -1.42% | -17.5% to +14.6% |
| code | +0.69% | -12.1% to +13.5% |
| file_edit | -1.24% | -16.3% to +13.8% |
| json | -4.94% | -9.8% to -0.1% |
| math | +0.47% | -6.6% to +7.5% |
| prose | +0.29% | -4.7% to +5.2% |
| reasoning | +0.55% | -5.0% to +6.1% |
| summarization | -2.10% | -9.8% to +5.6% |

## Matched cold prefill

| Size | Actual prompt tokens | Stock t/s | Patch t/s | Delta | First text, stock → patch | Pairs |
|---|---:|---:|---:|---:|---:|---:|
| 2K | 2,308–2,337 | 662.8 | 992.7 | +49.8% | 3.52 s → 2.35 s | 3 |
| 8K | 8,332–8,444 | 999.7 | 1,009.5 | +1.0% | 8.42 s → 8.34 s | 3 |
| 16K | 16,519–16,588 | 1,012.1 | 1,017.6 | +0.5% | 16.38 s → 16.29 s | 3 |
| 32K | 32,945–33,009 | 1,019.1 | 1,779.3 | +74.6% | 32.41 s → 18.58 s | 3 |
| 64K | 65,330 | 1,021.1 | 1,757.1 | +72.1% | 64.02 s → 37.22 s | 1 |

Matched prefill divides the combined prompt tokens by engine time. All cached token counts were zero. The 64K pair was a single observation.

BetterBench uses medians of per-request rates for prefill and weighted category medians for single-stream decode. TTFT is the median within each benchmark group. The weighted row uses the weighted category TTFT medians.
