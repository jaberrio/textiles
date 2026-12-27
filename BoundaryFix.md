# Keeping the 8K gain at the 4K boundary

For one uncached request on ZFlow, **8K prefill held at 2,598 t/s** after the fix. The original 8K build measured 2,589. The +0.37% difference between those medians is too small to claim another speedup. Relative to main the fixed build gains **8.61% at 8K** and **8.61% at 32K**. We reused the same-machine main measurements. These runs took place at different times.

| Fresh input | Main `62f7764` | Fixed `5adfa8d` | First token saved |
|---|---:|---:|---:|
| 8K | 2,392.4 t/s | 2,598.3 t/s | 0.271 s |
| 32K | 2,554.4 t/s | 2,774.4 t/s | 1.017 s |
| 64K | 2,533.7 t/s | 2,769.2 t/s | 2.200 s |
| 128K | 2,497.7 t/s | 2,734.5 t/s | 4.544 s |

## Did the fix change the 8K speed?

These comparisons use the previous 8K build as the reference. The main benchmark above compares with stock. The standard 8K workload processes three 8,192-token requests consecutively. The interleaved test places them among 4,096-, 4,097- and 8,193-token prompts. The second pass through that test reverses the build order.

| 8,192-token test | Previous 8K | Fixed 8K | Median change |
|---|---:|---:|---:|
| Standard sweep | 2,588.8 t/s | 2,598.3 t/s | +0.37% |
| Interleaved, original first | 2,743.7 t/s | 2,588.4 t/s | -5.66% |
| Interleaved, fixed first | 2,746.6 t/s | 2,592.9 t/s | -5.60% |
| All six interleaved timings per build | 2,745.1 t/s | 2,590.7 t/s | -5.63% |

The interleaved median fell in both build orders. Three samples per side make this median sensitive to the first request. The combined row reuses both sets of timings. After the first 8K request, the remaining four paired 8K changes ranged from −1.11% to +0.42%. No prompt reused cached tokens.

### Where the time went

The interleaved test starts with 4,096, 4,097, 8,192 and 8,193 tokens. The original 8K build first needed two panels at 4,097. The fix uses a 4K panel plus the short kernel there. It first needs two panels at 8,192.

| Build and run | End of 4,096 | End of 4,097 | End of 8,192 | End of 8,193 |
|---|---:|---:|---:|---:|
| Original, first run | 63.20 GiB | 67.20 GiB | 67.26 GiB | 67.39 GiB |
| Fixed, first run | 63.19 GiB | 63.25 GiB | 67.26 GiB | 67.39 GiB |
| Fixed, reverse run | 63.19 GiB | 63.25 GiB | 67.26 GiB | 67.38 GiB |
| Original, reverse run | 63.19 GiB | 67.19 GiB | 67.25 GiB | 67.38 GiB |

These are the last sampled device-wide GTT plus VRAM allocations inside each request. The roughly 4 GiB step moved from 4,097 to 8,192 in both comparisons. That timing is consistent with paying an initial allocation or first-use cost later. These counters cannot identify the buffer or separate allocation from the other costs of first use.

| Change in time to first token, fixed minus original | First 4,097 | First 8,192 | Sum of those two | Sum over all 12 |
|---|---:|---:|---:|---:|
| Original first | -172 ms | +249 ms | +77 ms | +0.05% |
| Fixed first | -211 ms | +240 ms | +29 ms | -0.20% |

The first 8K latency increase is repeatable for that prompt order. The standard sweep has no earlier 4,097-token request, so both builds first enter the two-panel path at 8K. The speedup over main remains in both tests. These samples do not prove exact performance equivalence. See the [timings and allocation samples](OrderChecks9.json).

## Why 4,097 and 4,098 changed

The two builds received the same text. At 4,097 tokens, main advances 4,096 tokens and runs token 4,097 through a one-token kernel. At 4,098, main runs the final two tokens through its short batched kernel. The original 8K patch used the wide second panel in both cases. Its first query projection reads BF16 weights. The short path reads separately quantized Q4 weights.

| Path | First 4,096 tokens | Final 1–8 tokens | Result on the original nine requests |
|---|---|---|---:|
| Main | Ordinary 4K stage | Short Q4 path in the next grant | Reference |
| Original 8K `5acca9c` | First panel | Wide BF16 path | 6/9 |
| Original graph with capacity restored to 4,096 | Ordinary 4K stage | Short Q4 path in the next grant | 9/9 |
| Fixed 8K `5adfa8d` | Ordinary 4K stage | Short Q4 path in the same grant | 9/9 |

On a fully known single text span, the fix suppresses sampling on the first 4K, advances and warms that prefix, shifts the remaining token IDs and position on the GPU, and runs the normal short stage. The engine publishes the entire request once. A 1,025-token remainder also keeps main’s 1,024 + 1 split. A full 8,192-token span still shares routed expert work. The override excludes media, speculative credit, continuations and multi-span packets.

## First numerical difference tested

A replay of the closing `[/INST]` token used the actual layer-zero weights and compiled kernels. With 3,072 channels, the normalized FP32 vector differed from the wide input by **0.165% relative L2**. Rounding it to BF16 matched every channel. After the first query projection the relative difference was **5.497%**.

| Controlled comparison | Relative L2 difference |
|---|---:|
| Same short Q4 projection, original vs rounded input | 0.108% |
| Identical rounded input, short Q4 vs wide BF16 projection | 5.497% |
| Same rounded input and FP16 output precision on both sides | 5.497% |
| Four-row vs one-row short query on the same input | 0.000000% |
| Eight-row vs one-row short query on the same input | 0.000000% |

The projection accounts for most of the difference on this vector. The two projection kernels differ in their weights, arithmetic and output precision. The control isolates their combined effect from input rounding.

These measurements describe one internal vector. They do not measure answer quality, predict a token error rate or identify every operation that influenced the original outputs.

## What passed

| Test | Original 8K | Fixed 8K |
|---|---:|---:|
| Exact 4,096 / 4,097 / 8,192 / 8,193, three requests each | 10/12 | 12/12 |
| Original short-tail replay | 6/9 | 9/9 |
| Expanded DFlash2, including three longer replays | 19/27 | 27/27 |
| Built-in MTP | — | 16/16 |
| Cold 2K through 128K | 21/21 | 21/21 |
| Priming, cold lookups and cache reuse | — | 16/16 |

A match requires the same request digest, token counts, cache reuse, finish reason and both reasoning and answer digests. Several rows reuse prompts and must be read separately. The 36 short-tail DFlash2 requests include three longer repeats. Even at the 512-token limit those three ended during reasoning. The longer comparison below tests whether the differences reached visible text.

Both builds returned exactly the requested shipping label on all six cold lookups. In a mixed workload, three of five cached lookups reached the 384-token limit during reasoning on both builds. The other two succeeded. With independent 65,920-token primes and a single lookup instruction, the 4,097- and 4,098-token appends each reused exactly 65,536 tokens and returned the exact label on both builds. Each used 42 generated tokens. A preliminary shared-prefix trial reused only 4K on the second lookup and was excluded from that comparison.

## Did the original differences change the answer?

The three failing prompts ran again on all three builds with an 8,192-token generation limit. Prompt text, seed, sampling parameters and reasoning effort were unchanged. Across nine generations, 17/18 reasoning prefixes matched the archived 48- and 512-token runs. Main matched 6/6 of its earlier prefixes, the original 8K build matched 5/6 and the fix matched 6/6. 9/9 generations reached a natural stop and 9/9 produced visible text.

| Original request | Main tokens | Initial 8K tokens | Fixed 8K tokens |
|---|---:|---:|---:|
| 4,097 · case 2 | 3,002 | 2,718 | 3,002 |
| 4,097 · case 1 | 3,502 | 2,008 | 3,502 |
| 4,098 | 1,999 | 1,989 | 1,999 |

The initial 8K build differed from main in 3/3 visible answers. The fixed build matched 3/3 full records, including reasoning, visible answer, generated token count and stop reason. This checks reproducibility, with no score assigned for answer quality. See the [full-answer comparison](FullAnswers9.json).

## Reproduce

The [raw checks](BoundaryChecks.json) include the separate speed probes. The [single-commit patch](short-tail-5adfa8d.patch) applies on `5acca9c`. The [full matrix](PR.md) uses the scheduled speed runs. See the evidence archive for the recorded request digests, the replay script and verification instructions.
