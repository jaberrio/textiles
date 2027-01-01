# Agnes with the optional Dyluhn drafter

[Textiles #73](https://github.com/peonist-ai/textiles/pull/73) · [Implementation](https://github.com/jaberrio/textiles/tree/48b132f7333c697fc3ee22871be503e2e8a2b87b/programs/Quat3rnion/agnes-3-1-pro) · [Setup](https://github.com/jaberrio/textiles/blob/622196f4c501fc5818e926e8c2a3aacab72ff479/programs/Quat3rnion/agnes-3-1-pro/packing/README.md#optional-dyluhn-drafter) · [Raw measurement archive](Agnes-Dyluhn-48b132f-evidence.zip) · [Computed metrics](dyluhn-metrics.json)

BetterBench `--quick --decode` measured **41.52 t/s** on the seven-proposal package. This is +10.9% against the PR default and +32.1% against stock. At four streams the default delivered 61.11 t/s versus 55.58 for the optional package. Use the default for that workload.

| Program | Draft head | Maximum proposals | Weighted C1 | First token | p99 update gap | Visible answers |
|---|---|---:|---:|---:|---:|---:|
| Stock 869f4f8 | Qwen | 3 | 31.43 t/s | 315.4 ms | 81.7 ms | 16/40 |
| Default 25c7cc6 | Qwen | 3 | 37.45 t/s | 273.5 ms | 72.1 ms | 13/40 |
| Earlier experiment | Dyluhn | 7 | 42.34 t/s | 273.1 ms | 95.2 ms | 15/40 |
| Packaged 48b132f | Dyluhn | 7 | 41.52 t/s | 272.8 ms | 95.1 ms | 16/40 |

The original Dyluhn run measured 42.34 t/s. The final graph differs only in three launch comments. The recipe adds the source pin to the model card and rebuilds the same draft bytes. The final run is the reported score. No averaging or best-of selection across runs.

## Workload

All runs used an ASUS ROG Flow Z13 with a Ryzen AI Max+ 395, integrated Radeon 8060S, 128 GB UMA, dynamic clocks, 70 W sustained, 75 W slow and 80 W fast. Stock Halogen 0.27.1 ran four slots at 131,072 context. The target and vision weights are [prepared Agnes at 87bc58b](https://huggingface.co/Quat3rnion/Agnes-3.1-Pro-Halogen-Loom/tree/87bc58b379be48aae7072ecf9f6c41ca7cd52a12). Dyluhn uses [192efa0](https://huggingface.co/Dyluhn/Agnes-3.1-Pro-DFlash2/blob/192efa07c2bf435f97929196131a57e446f7c0c6/README.md). No Quark weights or decision rules were used.

[BetterBench 26.12.2.2](https://github.com/GGZ14/BetterBench/tree/fee1c8078f8c6ce1a90ad02a68e666a219a40a2f) used corpus `e332dceff176d033`, high reasoning, temperature 0.7, top-k 20, top-p 0.95, one warmup and five measurements per category. The earlier baseline and default were reused. Prompt IDs agree, but fresh nonces, unseeded sampling, thermal variation and run order can alter results. Reasoning tokens count toward decode.

| C1 decode (t/s) | Weight | Default `25c7cc6` | Dyluhn `48b132f` | Change | Verdict |
|---|---:|---:|---:|---:|---|
| Code | 30% | 40.26 | 42.81 | +6.3% | noise |
| Reasoning | 20% | 32.44 | 39.07 | +20.4% | faster |
| Prose | 15% | 29.72 | 33.36 | +12.3% | faster |
| JSON | 15% | 42.64 | 48.38 | +13.5% | faster |
| File edit | 10% | 39.85 | 42.81 | +7.4% | noise |
| Summarization | 10% | 40.45 | 43.24 | +6.9% | faster |
| Chat | 0% | 30.32 | 35.90 | +18.4% | noise |
| Math | 0% | 42.86 | 46.76 | +9.1% | noise |
| Weighted | 100% | 37.45 | 41.52 | +10.9% | faster |

Category rows show medians with BetterBench's paired-mean verdict. The aggregate is a weighted sum of medians. The auxiliary paired test used matching pass indices and found a mean change of +12.4% (95% CI +10.0% to +14.9%) vs default and +31.0% (95% CI +26.0% to +36.0%) vs stock. BetterBench does not supply an aggregate verdict.

## Latency, load and memory

| Metric | Default | Dyluhn | Delta | Verdict |
|---|---:|---:|---:|---|
| Weighted C1 (t/s) | 37.45 | 41.52 | +10.9% | faster (quick) |
| First token (ms) | 273.5 | 272.8 | -0.3% | descriptive |
| Median update gap (ms) | 65.9 | 67.9 | +3.1% | descriptive |
| p99 update gap (ms) | 72.1 | 95.1 | +31.8% | descriptive |
| Peak C1 decode (GiB) | 65.76 | 65.76 | 0.00 | descriptive |
| Synchronized C1 (t/s) | 41.26 | 42.84 | +3.8% | noise |
| Synchronized C2 (t/s) | 50.86 | 45.64 | -10.3% | noise |
| Synchronized C4 (t/s) | 61.11 | 55.58 | -9.1% | slower |
| Cold 2K prefill (t/s) | 1,006.4 | 1,008.3 | +0.2% | noise |
| Cold 8K prefill (t/s) | 1,022.5 | 1,014.8 | -0.8% | noise |
| Cold 16K prefill (t/s) | 1,015.8 | 1,001.9 | -1.4% | noise |
| Cold 32K prefill (t/s) | 1,807.1 | 1,770.3 | -2.0% | noise |
| Cold 64K prefill (t/s) | 1,783.9 | 1,772.1 | -0.7% | one pair |
| Peak matched sequence (GiB) | 98.54 | 98.63 | +0.09 | descriptive |

The synchronized probe used three groups at each concurrency, up to 80 new tokens per request. It counts all tokens after each first token over the interval from the first stream's first token to the last stream's last token. These are group medians. Observed C4 ranges were 58.85–61.63 and 51.93–56.27 t/s. Cold prompt rates pool fresh tokens over engine prefill time on three prompts per row except the single 64K case. Overlap of min–max ranges is called noise. First-token and streaming gaps are weighted across the single-stream categories. Device-wide VRAM plus GTT sampled every 250 ms can miss brief peaks and differs from the engine's pool accounting.

## What the weights alone changed

| Short screen | Weighted t/s | Accepted | Proposed |
|---|---:|---:|---:|
| Default at depth 3 | 36.13 | 429 | 785 |
| Dyluhn with identical graph at depth 3 | 38.47 | 458 | 752 |
| Dyluhn plus wider verification at depth 7 | 41.18 | 494 | 932 |

This screen used one short request in each of the six weighted categories, with their usual weights. The weight-only delta is +6.5%. A separate greedy code result differed at depth seven. These six requests cannot isolate the individual verifier changes.

## Correctness and limitations

- The new path keeps the same full target vocabulary. Changes to speculative proposals can still change ordinary outputs. Against the default, 14/15 greedy text hashes and the seeded sample matched on the 16 matched cold requests. The difference followed the correct key `OCEAN-4267` at 33,048 tokens. Only 2/6 extra controls matched.
- Under fixed router and sparse-selection order, all ten replies, lengths and finish reasons agreed across stock, default and Dyluhn (728 output tokens per arm, four greedy prompts and six seeded). Dyluhn accepted 492 of 935 proposals and the default accepted 449 of 682. These checks compare text hashes and counts. Numeric token IDs were unavailable. The separate top-five logprob diagnostic matched 702 positions with **zero** draft proposals.
- Dyluhn passed 7/8 and 6/8 on the two IFEval subsets, against 7/8 and 8/8 for the default. Every missed response hit the 512-token limit. The sample does not establish equivalent quality. All four independent slot keys and both image and text checks passed. The image follow-up reused 440 tokens. The short text follow-up reused zero on both arms.
- The packaged generator passed 7 default and 18 Dyluhn GPU selector checks. The dense kernels matched 108/108 comparisons against each of stock and default. The paired expert projections matched 26/26 against default with shuffled active rows, repeated routes and sentinel outputs. The expert fixture uses 16 experts, the full input dimensions and 10 routed pairs per token.
- No 20-pass run, full IFEval, full aggregate sweep or Dyluhn near-128K test was performed. Treat the opt-in as experimental.

**Follow-up at 1,024 tokens.** I retried only the two prompts with misses (IFEval keys 122 and 1307). The default passed 2/2 and Dyluhn passed 2/2. These are fresh requests on a selected subset. They do not change the original eight-prompt scores. Use `probes/dyl_cap.py query 1` for that separate pair. Use `probes/dyl_cap.py score /path/to/google-research DEFAULT.jsonl DYLUHN.jsonl` with the two fresh captures.

## Reproduce

1. Follow the [packing recipe](https://github.com/jaberrio/textiles/blob/622196f4c501fc5818e926e8c2a3aacab72ff479/programs/Quat3rnion/agnes-3-1-pro/packing/README.md#optional-dyluhn-drafter). The 1,206,140,008-byte BF16 input has SHA-256 `498cb60b03ea25aa7a89d9c7dd819e44a13ee4acd661585983fe94995bbae246`. The 535,967,608-byte W4/FP8 result has SHA-256 `8c83febd7314c0f59fcd14e41743dbcb0a0632a8730d5b00214148571ba85bd3` (CPU pack, PyTorch 2.11.0, NumPy 2.3.5 and safetensors 0.8.0).
2. Extract the ZIP. From its root, check `sha256sum -c CONTENTS.sha256` and run `PYTHONPATH=/path/to/BetterBench python3 dyluhn_results.py` with the pinned BetterBench version. The script reports the stored measurements without starting a server. The subset scores are stored with keys and output hashes. Use the Google Research checkers with fresh replies to rescore.
3. Run `python3 packing/test_draft_selector.py` with NumPy and Loom 0.3.0 on gfx1151. From the extracted archive, run `python3 probes/wide_73.py DEFAULT PACKAGE`, `python3 probes/moe_live.py DEFAULT PACKAGE` and `python3 probes/wide_parity.py STOCK PACKAGE` with the three package directories. The dense probe against stock uses its earlier dynamic kernel signature.
4. The service clients in `probes/` assume a fresh instance on loopback port 8080. Use `dyl73_quick.py decode` with BetterBench checked out under `probes/research/BetterBench`, the package at `/models/package`, and a writable `/out`. Use `ship_dyl73.py matched` with `betterbench/prefill.py` copied as `probes/prefill_prompt.py`. For the other group prepare `if8.json` as described in [the default run](https://github.com/jaberrio/textiles/tree/842c4a936a2515af8bad044ace0e60b297d5105a), then run `ship_dyl73.py warm slots control sanity ifeval`. Ordered diagnostics use separate copies with the supplied ordering patches and do not contribute to speeds.

Only benchmark and synthetic requests were used. Hostnames are redacted, health responses are reduced to relevant fields and IFEval completions are omitted. Ordered active responses are represented by their hashes. No weights, model caches or service logs are included.
