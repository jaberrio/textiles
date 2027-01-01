# Agnes 3.1 Pro prefill and speculative decoding on ZFlow

[Pull request #73](https://github.com/peonist-ai/textiles/pull/73) compares [stock 869f4f8](https://github.com/peonist-ai/textiles/commit/869f4f83573019636a6dc950ebbdf2f649694453) and [25c7cc6](https://github.com/jaberrio/textiles/commit/25c7cc682f2653d759c190edf847d79d85e1ae20). The Agnes subtree was identical at base `0982e71`. The follow-up metadata commit changes no measured code. The published program uses the same quantized Qwen DFlash2 predictor as stock.

[Results and timings](RESULTS.md) · [Unrounded rows](matrix.csv) · [Evidence ZIP](Agnes-25c7cc6-evidence.zip) · [Original prefill experiments](https://github.com/jaberrio/textiles/tree/90ed8416a39437938fd2179e2a779527456c745a)

## Reproduce the analysis

Extract the ZIP to an empty directory. With Python 3.11+ and [BetterBench 26.12.2.2](https://github.com/GGZ14/BetterBench/tree/fee1c8078f8c6ce1a90ad02a68e666a219a40a2f) on PYTHONPATH, run from that directory.

```sh
sha256sum --check CONTENTS.sha256
python3 matrix73.py
```

The script verifies matching prompt IDs, sampling configuration, category counts, corpus hash, cache state on the matched prefill sequence and the disk cache hit. It computes the weighted score and the per-category comparisons using BetterBench. The additional paired test groups results by pass number before weighting. The scores use all 40 measured requests per build. See `programs.json` for both runtime manifests and the SHA-256 digests of the diagnostic graphs.

The evidence includes only test requests. BetterBench hostnames have been replaced with `isolated`. The IFEval prompts and completions are represented by keys, results and hashes. No weights or caches are included. The `dcmatch2` directory contains a development measurement before the last scratch change (`bcb1b79`). The comparison uses `dcmem4` for the final head.

## Reproduce the measurements

I used an ASUS ROG Flow Z13, Ryzen AI MAX+ 395, Radeon 8060S, gfx1151, 128 GB, 70 W sustained, dynamic clocks. The image was `ghcr.io/peonist-ai/halogen-flash-server:0.27.1` at `sha256:123162a2b7fb97091807e8e707214c8c52a514b05952e88b9aa6f7f38526bdc7`. Install the [W4/FP8 package and vision projector](https://huggingface.co/Quat3rnion/Agnes-3.1-Pro-Halogen-Loom/tree/87bc58b379be48aae7072ecf9f6c41ca7cd52a12) and use the program files from each commit. Use native chat with four slots, 131,072 context, draft depth three, the default pool, a fresh cache and no other clients. Keep the package's own prefill capacity.

For weighted single-stream decode, use the installed model name and run this command against each fresh server, once per build. The measured head uses a new run and the stock arm uses the matching saved run. Five measured samples per category are preliminary. No 20-pass or full aggregate BetterBench run is claimed.

```sh
python3 -m betterbench.cli run --no-update-check --endpoint http://127.0.0.1:8080/v1 \
  --model Quat3rnion/agnes-3-1-pro --quick --decode --config probes/quick4.json \
  --no-html --out decode-result.json
```

The other rows use the individual clients in `probes/` against the same server on loopback. Use a fresh server for each group. Copy `betterbench/prefill.py` from the pinned BetterBench tree into `probes/` as `prefill_prompt.py` for the prefill and cache clients. The LF-normalized SHA-256 is `5fc78c6181863401ea828801fd0219c8265625f299385448a7a5a3abdae807d9`. The ordered comparison client writes response JSON to a writable `/out` mount. Run `monitor_pr.py` on the host after the server becomes healthy, redirect its output to CSV and stop it when the last request finishes. VRAM and GTT are device-wide samples taken together every 250 ms. Shorter peaks can be missed. These counters differ from the engine's pool accounting.

| Measurement | Client |
|---|---|
| Matched cold prefill and retrieval | `python3 probes/ship_probe.py matched` |
| Three depth probes per length | `python3 probes/long_probe.py 32768 130944` |
| Four-slot functional, mixed and instruction checks | `python3 probes/ship_probe.py warm slots control sanity ifeval` |
| Two-slot isolation | Set `HALOGEN_KV_SLOTS=2` and run `python3 probes/ship_probe.py two` |
| Boundary replies and top logprobs | Set `HALOGEN_LOOM_LOGPROBS=1` and run `python3 probes/ship_probe.py edge` on two fresh server starts per build. The second measurements are in `dcedge3`. |
| Ordered reference | Apply the respective diagnostic patch from the program directory with `git -c core.autocrlf=false apply`. Enable logprobs and run `python3 probes/ship_ordered.py parity control`. The stock runs used `ship_probe.py parity` and `ship_ordered.py control` separately. The latter client also tests nine short raw prompt lengths on both sides. |
| Restart and cache | With an empty, dedicated 16 GiB disk cache run `python3 probes/dccache.py make`, restart on the same directory and run `python3 probes/dccache.py read`. |

For the eight diagnostic IFEval prompts, check out [Google Research](https://github.com/google-research/google-research/tree/master/instruction_following_eval) and install the scorer dependencies. Run the following in `probes/` to generate the prompt subset before the four-slot checks. Keep the resulting JSONL replies locally for scoring.

```sh
python3 if_smoke.py prepare /path/to/google-research
python3 if_smoke.py score /path/to/google-research base-mixed.jsonl head-mixed.jsonl
```

The input data Git blob was `cbe52f6eecf3986fdac745b4acba4da1408eb146`. The corresponding blob IDs for instructions, registry and utilities were `0007359bd37c7b9c1d9557f8937cb6586d2788a7`, `6b42adcc4c8cc827810ab3efa8a06f02bb48c397` and `d50702400738df4378fe286c0090a416f9a172fa`.

## GPU checks

With the Loom 0.3 tools, NumPy and an idle gfx1151 GPU, set BASE and HEAD to the two package directories and run the following from the archive root.

```sh
python3 "$HEAD/packing/test_prefill_split.py"
python3 "$HEAD/packing/test_draft_selector.py"
python3 probes/unpack_test.py "$HEAD"
python3 probes/kernel_parity.py "$BASE" "$HEAD"
python3 probes/vocab_test.py "$HEAD" --fixed
python3 probes/check_scratch.py "$BASE" "$HEAD"
```

The unpack test covers both zero signs and all 256 byte values. Matrix checks compare 12 shapes with five active-row layouts each. The vocabulary probe verifies 11 cases, including skipped logits prefilled with high scores, full target projection, both boundaries, mixed and multi-request fallback, ring wrap and short or stale history. Standalone `loom-test` cannot lower these buffer-indirect launch grids. The probes substitute the expected grid sizes and make the fixture's span bounds explicit. Real server tests use the generated grids. The development probes in `dcstock1` preceded the final history guard. Only the measured commits contribute to the end-to-end comparison.

The archive includes `probes/development-rounds.csv`. Each row spans draft lookup through recurrent-state commit in one completed round of a development trace. The average of `w4_gemm_t4_dyn_ms` fell from 11.35 to 9.34 ms between those traces. The latter graph includes the FP8 and W4 changes and sampled draft ranking. Different numbers of active tokens and experts can also affect these times. For the single-span memory comparison, run `check_scratch.py` on the packages at `72267cb`, `bcb1b79` and `25c7cc6`. This sums unaligned buffer requests before reuse by the runtime.
