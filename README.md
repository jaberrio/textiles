# Agnes 3.1 Pro · #73 verification

Start with [BetterBench results](RESULTS.md), [code review](REVIEW.md) and [focused checks](PROBES.md). The [complete patch](agnes-73-final.patch) applies to `fd56bfc2f55f122127bf5c64ff3a9ad252ec0850`. It includes two runtime commits followed by a documentation commit.

| Commit | Scope |
|---|---|
| `641738f77c81db427756978f022c9fc02a13e730` | Keep convolution history reads and writes in the same GPU workgroup. Add a reverse-order regression test. |
| `d6979a0233e94fa33d2d2cd33fc80beae5b5afc4` | Reduce padded work on short text prefills. This is the revision measured throughout. |
| `d726eef1c7379511fec9ec2606fe767e337ba446` | Record the results and distinguish the 20-pass score from earlier quick measurements. |

The same changes are also available as a [runtime and test patch](agnes-73-reviewed.patch) and a [metadata patch](agnes-73-metadata.patch), in that order. Use these two only if you are applying the changes separately.

## Verification without a GPU

1. Run `python -B audit.py` to verify the saved run. It checks the runtime manifest, Dyluhn digest, commands, successful sample counts, phase hashes and service restoration. It recomputes per-request decode rates from the gaps between streamed messages and recomputes prefill rates from token counts and first-token times.
2. Run `python -B check_probes.py` to recheck slot routing, the fixed prompts, deep-context decode and disk restart from the captured data. The first two scripts require Python 3.10 or newer and use the standard library.
3. To regenerate the chart, run `python -B allocation.py` with Matplotlib installed. The 378 access timestamps include 344 measured requests and 34 warmups. Server log times identify approximate group boundaries. Memory readings cover the entire benchmark.
4. To regenerate the Markdown and tables, make [BetterBench 26.12.2.2](https://github.com/GGZ14/BetterBench/tree/fee1c8078f8c6ce1a90ad02a68e666a219a40a2f) importable and run `python -B make_report.py`. The independent score must agree with BetterBench.

## What is included

- `ag20dyl` contains unmodified BetterBench JSON, the command used for each phase, console output, server health reports, runtime fingerprints and GPU samples. The console stream in `1-ast20dyl.jsonl` contains plain text. The existing `quick4.json` file only selects the 1, 2 and 4 stream levels. The three commands use `--passes 20` without `--quick`.
- `ag20testtwo` and `ag20testfour` contain preflight results. `ag20reviewdyl` contains fixed prompts, 32K and near-128K decode, cold and RAM replay, then disk replay in a new process.
- `48b132f-quick-decode.json` and `previous-checks.json` contain earlier results and a compact set of archived prompt and output hashes. These provide context only. No mainline benchmark was run for this review.
- `SHA256SUMS` covers the files at capture time. No checkpoints, cached model states or service control scripts are distributed.

The 20-pass setting applies to single-stream decode. The standard prefill and concurrency phases have their own sample counts. These figures apply only to the optional seven-proposal Dyluhn profile. A paired 20-pass comparison and full instruction-following quality evaluation remain open.
