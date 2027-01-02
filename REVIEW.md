# Agnes #73 · pre-benchmark review

I reviewed the [draft PR](https://github.com/peonist-ai/textiles/pull/73) and the local short-prefill changes against the [maintainer’s review](https://github.com/peonist-ai/textiles/pull/73#pullrequestreview-6585715614). The public head was `fd56bfc` during review. The local branch is `perf/agnes-short-prefill`. The history fix is `641738f`, the measured prefill change is `d6979a0`, and the metadata update is `d726eef`. None was pushed.

## Confirmed finding

| Severity | Location (file:line) | Finding |
|---|---|---|
| High | `packing/kernels/agnes_gdn_prefill.loom:1090–1093` | The last GPU workgroup could overwrite a continuation’s convolution history before tile zero read it. This could change the first three outputs on a padded span. Fixed in `641738f`. |

The new boundary kernel copied this pattern from the general kernel at lines 158–161. The fix covers both. For each channel the first tile now owns the read and write. It retains the old rows for very short spans and reads the final three live inputs for longer spans, including a nonzero start within a packed batch. No extra dispatch or persistent buffer is needed.

I forced the later tiles to execute first by splitting the workgroup grid into two serial launches in the test. Both output values and the final state are checked bit for bit. This reproduces a permitted execution order. It does not estimate how often a serving GPU used that order.

| Synthetic GPU case | Earlier #73 | Local fix |
|---|---|---|
| Packed spans of 1, 2, 33 and 68 tokens | Failed | Passed |
| 129-token continuation in 256 rows | Failed | Passed |
| 896 live tokens in 1,024 rows | Failed | Passed |
| Full 1,024-token span | Passed | Passed |

[Earlier kernel test log](ag20test1-negative.log) · [Fixed kernel test log](ag20test1.log) · [Regression test in the patch](agnes-73-reviewed.patch)

## Checks on the reviewed source

| Area | Evidence |
|---|---|
| Layer 55 and scratch lifetime | Both generated graphs use the compact final row count for both routing branches. The per-layer scratch checks and the warm-up bounds checks passed. |
| Short spans | Checked all 32,768 lengths on five shape lists. Unsupported lists keep their fallback. Media, batched spans and draft verification remain outside the new split path. |
| GPU unit tests | 92 split, pipeline, restore and warm-up cases, 4 reversed-order history cases, and 25 draft selection cases passed on gfx1151. [Check log](tests-final.log) |
| Build | The default and Dyluhn graphs regenerated identically on Windows and ZFlow. Both passed Loom compilation. The package isolation test passed on Windows. The installer, kernel sync, packer, index, progression and 14-program repository checks passed on ZFlow. |
| Live Dyluhn | Both simultaneous requests passed at two slots. At four slots, four simultaneous requests, two image prompts, two edited messages and all four turns of a cache test passed. The two continuations reused 33,182 and 41,457 tokens. [Two slots](ag20testtwo/1-ast20dyl.jsonl) · [Four slots](ag20testfour/1-ast20dyl.jsonl) |
| Exact 32K | The four-slot check processed 32,768 uncached tokens and generated 96. The same input after restart produced 92. Both hashes occurred in archived runs. See the [repeated input check](PROBES.md#steady-single-stream-decode-at-depth). |
| Revision identity | Checked the [34 runtime files](runtime.sha256), tokenizer and packed Dyluhn digest inside the test container. The [reviewed patch](agnes-73-reviewed.patch) applies to `fd56bfc`. |
| Final metadata | A fresh Linux checkout at `d726eef` passed `bash tools/check.sh` for 14 programs, 12 index tests, six progression tests and all three chart renders. The strict index marked the measured speeds current. The three changed files were the program README, provenance and progression JSON. |
| Restoration | [Health check](service-restoration.json) confirmed the original graph and four-slot service. The test container, private cache and restore timers were gone. The kernel journal contained no GPU faults or out-of-memory events during the checks. |

## Review limits

The public rights confirmation and the earlier Layer 55 fix are present. The [contribution guide](https://github.com/peonist-ai/textiles/blob/0982e71c78b270641dbbe9fa8c7eca1ef94fd843/CONTRIBUTING.md#performance-changes) also asks for comparative evidence and quality checks. The measurement is head-only by request. It cannot resolve whether JSON decode regressed against main at 20 passes. The earlier five-pass reference used different nonces and unseeded sampling.

The local patch passed the [20-pass workload](RESULTS.md), including 48 requests at each concurrency level. The [separate checks](PROBES.md) cover ordinary greedy and seeded output, 32K and near-128K steady decode, and a disk-cache restart. New measurements apply to the seven-proposal Dyluhn profile only.

**Keep the PR in draft.** The earlier quick comparison does not fill the paired 20-pass gap. Ordinary serving varied even on identical uncached input. Kernel regression tests passed, but that does not establish model-level quality equivalence. Full IFEval, run-to-run variation and an accepted quality classification remain open. The local metadata now reflects the optional Dyluhn profile. The public PR still has its earlier results.
