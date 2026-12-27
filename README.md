# PR #38 · ZFlow results

Baseline is merged #33 at `0c9ff735fc54786012539a76a9dda6897590d8c7`. The measured candidate is `d097dde640d6028609f750f7590ea2d6aa4f4bd6`. Both include the upstream MTP owner fix.

| Fixed GPU clock at 2,400 MHz | Merged #33 | #38 | Change |
|---|---:|---:|---:|
| Weighted single-stream decode | 114.04 t/s | 115.27 t/s | +1.08% |
| Median time to first token | 366.93 ms | 371.68 ms | +1.29% |
| Sampled 16-stream aggregate, median | 240.47 t/s | 235.06 t/s | −2.25% |
| Sampled 16-stream range | 236.75–253.56 t/s | 219.89–257.26 t/s | Noise |

The 16-stream ranges overlap. The repository classifies this as **noise**. The six batches per build do not establish equivalence or rule out a slowdown.

[Fixed-clock summary](fixed/summary.json) · [Raw data and scripts](fixed/) · [20-pass base](fixed/base20fixed/) · [20-pass head](fixed/head20fixed/)

## Method

ASUS ROG Flow Z13, Ryzen AI Max+ 395, Radeon 8060S, 128 GB, 70/75/80 W, CPUs 0–7 and 16–23, 16 slots. Halogen 0.24.2 and native Loom 0.3.0. BetterBench 26.12.2.2, corpus 1.0, seed 1085, low reasoning. All 5,556 single-stream and 879 concurrency clock samples recorded a 2,400 MHz GPU and 2,000 MHz fabric.

Single-stream decode weights the per-category medians over 20 requests after three warmups. All 184 output records matched, including warmups. Deltas use unrounded values.

For concurrency, each fresh server ran a sampled warmup, three measured batches at temperature 0.7 and a separate greedy diagnostic. Each batch used the same 16 requests as the earlier review, with zero cached tokens. Aggregate throughput divides total generated tokens by elapsed batch time, including prefill. Only the three middle columns contribute to the medians and ranges. Rates are in t/s.

| Run order | Warmup | Sample 1 | Sample 2 | Sample 3 | Greedy |
|---|---:|---:|---:|---:|---:|
| [1 · #33](fixed/c16abA/c16.json) | 104.81 | 253.56 | 247.68 | 239.51 | 242.16 |
| [2 · #38](fixed/c16abB/c16.json) | 88.11 | 257.26 | 241.70 | 229.37 | 238.02 |
| [3 · #38](fixed/c16baB/c16.json) | 84.50 | 240.74 | 228.07 | 219.89 | 247.02 |
| [4 · #33](fixed/c16baA/c16.json) | 100.82 | 238.50 | 241.43 | 236.75 | 234.15 |

Run `python3 fixed/verify.py` from this checkout with Python 3.10+ to verify the graph hashes, settings, request digests, clocks and rates, and rebuild the summary. No GPU is needed. The [C16 driver](fixed/c16-lock-pr38.py) and [request helper](fixed/matrix38.py) document the original ZFlow lab procedure. They depend on the lab's BetterBench environment, GPU sysfs paths and isolated endpoint. The driver uses the archive location of the earlier request list.

## Earlier measurements and correctness

The 32K prefill numbers come from three uncached prompts per build with [dynamic GPU clocks](setup.txt). The medians were 2,200.57 t/s for #33 and 2,197.64 t/s for #38. The [earlier summary](summary.json), [base](base2/) and [head](head2/) are retained for that comparison and the original request hashes.

The [baseline replay](passControl/report.json) and [candidate replay](passMeasured/report.json) matched 14,942,208 logits and 57 packed target rows on 18 identical verifier inputs from the 16-stream workload. Complete responses still vary under independent scheduling. [Kernel parity](kernel-parity.json) covers the synthetic fixtures.
