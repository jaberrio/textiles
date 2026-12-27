# Speed up NemoChonk prefill by sharing expert work across two 4K panels

## Result

Cold 32K prefill rose from **2,554 to 2,774 fresh tokens/s (+8.61%)** on ZFlow, cutting median time to first token by 1.02 s. Weighted single-stream decode went from 115.51 to 115.53 t/s (+0.02%, within noise). At 16 streams, aggregate throughput rose 1.10%. Peak GPU allocations rose by 4.19 GiB.

**Reviewer request** — Please repeat cold 32K for both builds on the same well-cooled machine. ZFlow has limited thermal headroom. The 2K/32K tests peaked at 83°C on main and 81°C on head. The wider sweep reached 95°C. Better cooling may allow higher sustained throughput. These runs do not establish how much.

## Setup

| Setting | Value |
|---|---|
| Program | `Quat3rnion/nemochonk` |
| Base / measured head | `62f7764` / `5adfa8d7e` |
| Machine, power limits | ASUS ROG Flow Z13 GZ302EA, Ryzen AI Max+ 395, Radeon 8060S, 128 GB. Configured SPL/SPPT/FPPT 70/75/80 W. GPU 2,400 MHz, fabric 2,000 MHz. |
| Halogen image | 0.24.2, image `3533fa07c8aa`, native Loom 0.3.0. Same scheduler and sampler on both builds. |
| Weights and revision | Quat3rnion abliterated Nano 95B-A7B Preview `960ca4a` and tlwu DFlash2 `9ab9d4a` |
| Slots, context, variant | 16 slots, 1,048,576 context capacity, DFlash2. One active text request for cold prefill. |
| Benchmark, version, passes | BetterBench 26.12.2.2 with seed 1085 and low reasoning. Single stream uses 3 warmups and 20 measured runs per category at temperature 0.7. Cold prefill uses 3 distinct synthetic requests per size at temperature 0. |

After the short-tail fix I reran the full head matrix and reused the earlier main results on the same machine and settings. The two builds ran at different times. Each phase started a fresh server. Cold prompts had identical inputs and zero cached tokens. Prefill divides fresh tokens by time to the first nonempty reasoning or answer chunk, including HTTP overhead. All 4,902 samples at ≥80% GPU activity showed 2,400 MHz GPU and 2,000 MHz fabric.

## Changes

Attention and recurrent state advance in order through two 4,096-token panels. Both panels feed a single batch of routed experts at each of 28 layers. Smaller requests retain the single-panel path. The verifier still packs at most 4,096 rows and reserves space for every remaining span.

Main runs a short final batch through a different projection kernel. For a single text span with 1–8 tokens left after 4K, the fix advances the first panel, then runs the short batch on the GPU. It also preserves the 1,024 + 1 split for a 1,025-token remainder. The engine samples once. Full 8K panels still share expert work.

Rows 1–7 use earlier 32K profiles, 8–12 use GPU replays, 13 compares optimized 4K and 8K builds, and 14 compares the 8K workload before and after the fix. These timings cannot be added. Class A here covers the sampled kernel outputs and serial greedy hashes on the combined patch. Concurrent output parity remains unverified.

| Commit | Optimization and kernels | Component timing | Output class | Evidence |
|---|---|---:|---|---|
| `d1362ff14` | Unroll short GDP reductions | 683.1 → 652.5 ms | A | Fused history, state and packed output |
| `c8ca1069a` | Group W1 workgroups in bands of eight | 2,091.9 → 2,030.5 ms | A | Routed projections |
| `94b2a3b40` | Issue W2 activation loads earlier | 1,921.2 → 1,894.9 ms | A | Routed projections |
| `b3a2fac0b` | Group dense projection tiles in bands of 16 | 1,548.1 → 1,515.4 ms | A | End-to-end score capture |
| `0e461913f` | Use 128-row router and input tiles | 291.8 → 216.7 ms | A | Dense GPU comparisons |
| `755f7d8ef` | Limit the first WY grid to configured spans | 89.2 → 3.1 ms | A | WY fallback and snapshots |
| `095d01552` | Fuse final residual round, update and read | 23.4 → 8.9 ms | A | End-to-end score capture |
| `3532f5803` | Vectorize exact Q8 unpacking | 1.550 → 1.484 ms | A | 512-query replay, selector IDs |
| `0054e11a0` | Read packed GDP weights into registers | 5.804 → 5.775 ms | A | 37,748,736 projection elements |
| `6324a500f` | Store expert inputs in W1 fragment order | 32.039 → 31.758 ms | A | Layer 50, chunk 4 |
| `712f2830b` | Store routed activations in W2 fragment order | 18.553 → 18.309 ms | A | Layer 50, chunk 6 |
| `49b1f1963` | Defer intermediate residual writes | 4.671 → 3.913 ms | A | Paired residual kernels |
| `5acca9c75` | Share expert work across two panels | 2,685 → 2,769 t/s | A after `5adfa8d7e` | Earlier 4K vs 8K pilot. Initial short batches diverged. |
| `5adfa8d7e` | Preserve short-batch kernels within a grant | 2,589 → 2,598 t/s | A | Original replays improved from 6/9 to 9/9 and expanded tests from 19/27 to 27/27. |

## End-to-end

| Metric | Main | Head | Delta | Verdict |
|---|---:|---:|---:|---|
| Weighted decode, 1 stream (t/s) | 115.51 | 115.53 | +0.02% | Noise |
| Aggregate throughput, 16 streams (t/s) | 264.05 | 266.96 | +1.10% | Faster |
| Cold 32K prefill (t/s) | 2,554.41 | 2,774.37 | +8.61% | Faster |
| Decode at 128K (t/s) | 89.33 | 89.35 | +0.03% | Noise |
| Peak GPU memory (GiB) | 67.38 | 71.57 | +4.19 GiB | Observed peak |

<details><summary>Full matrix</summary>

### Single-stream decode

| Category | Weight | Main median t/s | Head median t/s | Paired mean delta | 95% CI | Verdict |
|---|---:|---:|---:|---:|---:|---|
| Code | 30% | 120.65 | 120.69 | +0.04% | -0.04% to +0.12% | Noise |
| Reasoning | 20% | 100.45 | 100.42 | -0.002% | -0.07% to +0.07% | Noise |
| Prose | 15% | 90.96 | 91.01 | +0.12% | +0.04% to +0.21% | Faster |
| JSON | 15% | 134.01 | 134.12 | -0.04% | -0.11% to +0.04% | Noise |
| File edit | 10% | 128.34 | 128.44 | -0.01% | -0.10% to +0.08% | Noise |
| Summarization | 10% | 126.49 | 126.29 | -0.003% | -0.10% to +0.10% | Noise |
| Chat | 0% | 98.64 | 98.67 | -0.23% | -0.42% to -0.05% | Slower |
| Math | 0% | 138.79 | 138.63 | -0.06% | -0.12% to +0.002% | Noise |

BetterBench weights the category medians. Chat and math have zero weight. Its offline comparison tests the mean of paired differences, which can move differently from medians. Applying the same test separately to 20 weighted pass scores gives +0.02% (95% CI -0.02% to +0.06%). Running main first could affect differences this small.

Across all 160 measured requests, median time to first token was 382.9 ms on main and 348.0 ms on head.

### Fresh prompt processing

| Prompt | Main t/s (range) | Head t/s (range) | Delta | First token, main → head | Verdict |
|---|---:|---:|---:|---:|---|
| 2K | 2,237.54 (2,215.5–2,251.1) | 2,387.72 (2,350.0–2,392.4) | +6.71% | 0.915 → 0.858 s | Faster |
| 4K | 2,504.30 (2,503.6–2,504.9) | 2,656.85 (2,605.1–2,666.7) | +6.09% | 1.636 → 1.541 s | Faster |
| 8K | 2,392.38 (2,389.7–2,529.0) | 2,598.35 (2,591.6–2,613.5) | +8.61% | 3.424 → 3.153 s | Faster |
| 16K | 2,488.81 (2,486.7–2,491.2) | 2,708.08 (2,705.5–2,710.6) | +8.81% | 6.583 → 6.050 s | Faster |
| 32K | 2,554.41 (2,534.3–2,576.2) | 2,774.37 (2,757.7–2,778.5) | +8.61% | 12.828 → 11.811 s | Faster |
| 64K | 2,533.69 (2,533.0–2,534.4) | 2,769.23 (2,768.2–2,769.5) | +9.30% | 25.866 → 23.666 s | Faster |
| 128K | 2,497.72 (2,493.7–2,503.3) | 2,734.52 (2,730.5–2,735.3) | +9.48% | 52.476 → 47.932 s | Faster |

Prefill, depth, aggregate and boundary results use three runs per build. A speed change requires non-overlapping ranges. Overlap is marked as noise.

### Decode at depth and concurrency

| Workload | Main t/s (range) | Head t/s (range) | Delta | Verdict |
|---|---:|---:|---:|---|
| Decode at 32K | 96.29 (95.4–97.0) | 96.62 (95.4–97.2) | +0.34% | Noise |
| Decode at 128K | 89.33 (84.9–92.4) | 89.35 (84.8–92.5) | +0.03% | Noise |
| C1 aggregate | 95.69 (95.1–96.5) | 96.90 (96.3–97.7) | +1.26% | Noise |
| C2 aggregate | 126.72 (123.2–126.8) | 127.09 (123.9–127.4) | +0.29% | Noise |
| C4 aggregate | 160.79 (159.3–163.4) | 161.79 (161.7–165.2) | +0.62% | Noise |
| C8 aggregate | 205.87 (205.7–205.9) | 208.48 (201.6–212.7) | +1.27% | Noise |
| C16 aggregate | 264.05 (262.5–265.4) | 266.96 (266.1–267.1) | +1.10% | Faster |

Depth uses three greedy completions per length, counting tokens after the first over the time between the first and last streamed token. C1–C16 divide total generated tokens by batch wall time, including prefill and queueing. Each batch has 16 requests, two per category, capped at 128 generated tokens.

Two initial main runs lost connections at C16 through the container relay. Both were excluded. The scored concurrency runs used direct loopback on both builds with the same 240 requests.

### Memory

| Counter | Main (GiB) | Head (GiB) | Difference |
|---|---:|---:|---:|
| Device-wide GTT + VRAM | 67.381 | 71.572 | +4.191 |
| Container memory.peak | 34.106 | 32.992 | -1.114 |
| Engine RSS high-water mark | 0.969 | 1.026 | +0.057 |

GPU memory is the peak combined AMDGPU GTT and VRAM allocation sampled every 0.5 s. The other counters overlap with those allocations. Both peaks use the same phases. The separate 2K and 32K comparison is excluded from memory totals because the main run recorded clocks and temperature only.

The gap was 0.31 GiB at the end of the last 4K prompt, 4.13 GiB at the end of the first 8K prompt and 4.19 GiB at the end of the last 128K prompt. The increase coincided with first use of the two-panel path. The counters cannot attribute it to individual buffers.

</details>

[Raw measurements and verification](BenchmarkMatrix-5adfa8d.zip) · [CSV including boundary tests](BenchmarkMatrix-5adfa8d.csv) · [BetterBench comparison](bb-compare9.md) · [Boundary analysis](BoundaryFix.md)

## Trade-offs

- Against the earlier 8K build, the standard 8K median held steady (+0.37%). The interleaved 8K median fell 5.63% across both build orders, with overlapping ranges. The first 8K request took 240–249 ms longer. The roughly 4 GiB rise in allocations shifted from 4,097 to 8,192 tokens. The preceding 4,097-token request saved 172–211 ms. The sum of first-token times over all 12 requests changed by at most 0.21%.
- Chat was 0.23% slower by paired mean. It carries zero weight in BetterBench but still matters for short conversations. The gain targets long uncached prompts.
- Peak GPU allocations rose by 4.19 GiB. The extra hidden panel uses 48 MiB. The DFlash feedback minimum grows by 48 MiB, W1 activations by 320 MiB and W2 output by 60 MiB. Buffers can share storage. DRAM bytes per token were not measured.
- The short-tail cases require a second stage. Prefill capacity rises from 4,096 to 8,192 tokens. Weights, slot count, context length and checkpoint limits are unchanged.

## Correctness

| Check | Command or method | Result |
|---|---|---|
| Package and variants | `bash tools/check.sh` and `python3 programs/Quat3rnion/nemochonk/variants/check.py` | 5 programs and 2 export checks passed |
| GPU comparisons | `tools/test-prefill-{dense,moe,wy,dsa}.py` with main as baseline | 18 dense cases, both 4K halves of 81,920 routes, 4 WY and 4 fused GDP shapes, and sparse selector IDs matched |
| Storage and cache | `tools/test-nemochonk-paged-kv.py` against flat `b385a8b` | 71 kernels, 773 launches and 8 storage shapes passed |
| DFlash2 and highest slots | `python3 tools/test-nemochonk-dflash.py --gpu` | 79 checks including slot 15, a 4,097-token split, and mixed packets after a gap |
| Short-batch routing | `python3 tools/test-nemochonk.py --gpu` and host dispatch checks | 14 GPU checks, including 9 new cases, and 33 host cases each for MTP and DFlash2 passed. |
| BetterBench outputs | Matched requests, reasoning, answers, token counts and stop reasons | 160/160 measured and 24/24 warmup records matched. On each build, 100 measured requests produced visible text and 60 ended during reasoning. |
| T=0 uncached prompts | Digests, token counts and stop reasons | 21/21 matched. 21 pairs reached the limit during reasoning. |
| T=0 boundary cases | Digests, token counts and stop reasons | 12/12 matched. 12 pairs reached the limit during reasoning. |
| Short-tail replays | Original failing requests and additional lengths | DFlash2 matched on 9/9 original and 27/27 expanded cases. Built-in MTP matched on 16/16. |
| Visible answer and cache checks | Label retrieval and 65,536-token prefix reuse | All 16 response pairs matched, including three priming requests. Ten of 13 lookups returned the exact label. Both builds reached the cap on the other three. Separate 4,097- and 4,098-token appends both returned the expected label. |
| Earlier 8K diagnostic | Full vocabulary every 512 positions on one 32K prompt | All 16,777,216 logits matched bit for bit. Maximum KL was 0. Four recurrent and hidden snapshots matched. |
| `HALOGEN_KV_SLOTS=2` and max sessions | Fresh servers at 2 and 16 slots | Both builds found the label in the 16,790-token prompt at both settings. All 12 serial checks matched and all 18 concurrent lookups were correct per build. |
| Existing host test failures | `python3 tools/test-nemochonk-draw.py` | The same eight `chain_*` confidence checks fail on both commits. The unchanged test expects a Boolean where the unchanged kernel writes confidence bits. Token checks passed. |
| Original divergent prompts | Same three prompts with up to 8,192 generated tokens | The previous build differed from main on 3/3 visible answers. The fix matched 3/3 through the natural stop, including reasoning and visible text. |
| GPU faults | Kernel journal, 2026-12-27 from 20:00:20 to 22:35:19 UTC | No matching GPU faults, resets or timeouts. Direct `dmesg` access was restricted. |

**Short final panel** — The first 8K build sent the last 1–8 tokens after 4K through the wide BF16 projection. Main uses the short Q4 projection for those tokens. Restoring that dispatch fixed all observed serial boundary mismatches. The original nine tests ended during reasoning. The [boundary analysis](BoundaryFix.md) separates the kernel replay from visible-answer checks.

**Concurrent replay** — All 96 C1 and C2 records matched. Across C1–C16, 157/240 complete records matched and visible text differed in 13/240 cases. Two greedy C16 comparisons found 0 and 8 differing generations out of 16. Comparing each build with itself found 13/16 on main and 14/16 on head. The concurrent tests do not establish exact parity.

## Not tested

The live tests used the abliterated text weights. Built-in MTP received the 16-case replay only. Image requests and non-abliterated weights were outside this text benchmark. The earlier vocabulary and state checks used the 8K pilot. These tests cover sampled inputs only.

## Sources

Based on [Textiles main at 62f7764](https://github.com/peonist-ai/textiles/commit/62f7764b5da5eeb3fcfd1412058d25f77dab6f1a). Existing weights and the optional [DFlash2 revision](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2/tree/9ab9d4aa5aa89e631f4f2e8b640e96e03943abd6) are unchanged. The timing harness uses [BetterBench](https://github.com/GGZ14/BetterBench).
