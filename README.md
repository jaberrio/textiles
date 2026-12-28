# NemoChonk prefill results

[Download the raw results and verification scripts](BenchmarkMatrix-8a838b7.zip) · [Full matrix](tables.md) · [CSV](matrix.csv) · [Profile by commit](profiles.csv)

ZIP SHA-256 `31e5569c593b482ef18dd4249d77906f548a1a91ab8da881bef7c5b5f54156e4`

The comparison uses [main after #45](https://github.com/peonist-ai/textiles/commit/087ccc770f47b32144b7cd626e416cce5b7bd185) and the [last measured program commit](https://github.com/jaberrio/textiles/commit/8a838b7e74edbb4f69faa4d66df8a937163b6385). Cold 32K prefill went from 2,764.67 to 3,126.58 t/s (+13.09%). Weighted decode went from 115.23 to 115.19 t/s (-0.04%, noise).

## Verify offline

From the extracted directory, use Python 3.10 or later with assertions enabled. The three verification and table commands use only the standard library. No weights or server are needed.

```sh
sha256sum -c SHA256SUMS
python3 -B verify.py
python3 -B edges59.py
python3 -B tables.py
```

The files ending in `B-records.zip` are main. Those ending in `H-records.zip` are the PR. Each includes the active graph and sampler hashes, server settings, timings, and clock and allocation samples. Raw requests and completions are represented by SHA-256 digests. The program, model weights and raw traces are excluded.

| Run | Contents |
|---|---|
| `pair` | Cold 2K and 32K, including decode after 32K. A legacy `cold_mismatch` field compares each arm independently with pre-#45 outputs. Use the direct comparison in `matrix-summary.json` for this PR. |
| `ctx` | Cold 4K, 8K, 16K, 64K, 128K and decode after 128K |
| `dec` | BetterBench 26.12.2.2, 3 warmups + 20 runs per category, T=0.7, seed 1085, low reasoning. The category verdicts in `bb-compare59.json` use its paired test. The weighted verdict applies the same test to weighted pass scores. The published speed weights the category medians. |
| `ext` | 16-slot retrieval and serial checks, then three sweeps at C1/C2/C4/C8/C16. Two repeated greedy C16 controls are excluded from timings. |
| `two` | Two-slot retrieval and serial checks |
| `live`, `mtp` | Extra boundary, token-diversity and retrieval checks, respectively with DFlash2 and built-in MTP. These are outside the matrix. |

The output comparison includes reasoning, visible text, completion length and stop reason. A matching empty answer alone is insufficient. Concurrent scheduling can change outputs, so inspect `controls` and `live` in `matrix-summary.json` separately from fixed-input kernel checks.

## Rerun cold prefill on Strix Halo

Install one revision at a time with the pinned abliterated target and DFlash2 weights. Use Halogen 0.24.2, 16 slots and a fresh idle server per phase. The supplied client needs BetterBench 26.12.2.2 and tokenizers. Supply the matching tokenizer and the server's loopback port. Use a new output directory on each run.

```sh
python3 -B workloads.py results-pair pair --port 8080 --tokenizer /path/to/tokenizer.json
```

The client reconstructs the synthetic prompts using the matching tokenizer and a 15-token chat wrapper. It waits for up to 45 s before each prompt at 32K or longer for the GPU temperature sensor to reach 55°C. This wait is outside timing. Latency is measured up to the first streamed token, including reasoning. No prefix cache hits are allowed. Use `rest` for the other cold lengths, `extended` for the 16-slot checks and sweep, or `checktwo` for the two-slot checks. `requests.json` contains all 21 cold and 240 timed sweep request digests.

## Check the code and traces

From the PR checkout, run `python3 -B /path/to/check-order.py` with NumPy to verify five deliberately broken graphs are rejected. The script works in memory. For the DFlash2 variant, pass the exported `program/llm.loom` as its argument.

From a full checkout containing both measured commits, run `python3 -B /path/to/check-kernels.py` with NumPy and `LOOM_BIN` set to the Loom 0.3.0 tools directory on a gfx1151 machine. This checks dense and residual writes and BF16 activation equivalence. The repository has the remaining prefill tests under `tools/`. `checks.json` summarizes their outputs. `draw59.json` lists eight identical host-side confidence failures on both revisions.

`profiles.csv` summarizes one separate 32K trace per commit. `profiles59.json` contains the chunk spans, dispatch totals, counts and overlaps. Concurrent dispatch durations can sum to more than elapsed time. `blocks59.json` and `capture59.json` compare fixed-schedule state, hidden output and logits. Captured state excludes the extra 65,792 bytes per slot added in #45. `faults59.json` records kernel fault checks without system messages.
