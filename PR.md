# perf(nemochonk): batch routed experts across two 4K prefill panels

## Result

Cold 32K prefill rose from **2,554 to 2,762 fresh tokens/s (+8.11%)** on ZFlow. Median time to first token fell from 12.83 to 11.87 s. Weighted decode reached 114.62 t/s (-0.77%, slower), C16 aggregate reached 266.47 t/s (+0.92%, noise), and peak GPU allocations rose by 4.19 GiB.

**Reviewer request** — Please repeat cold 32K for both builds on the same well-cooled machine if available. ZFlow has limited thermal headroom. The 2K/32K runs peaked at 83°C on main and 83°C on head. The longer sweep reached 95°C and 91°C respectively. More cooling could improve throughput. The size of that effect is unknown.

## Setup

| Setting | Value |
|---|---|
| Program | `Quat3rnion/nemochonk` |
| Base / measured head | `62f7764` / `885255390` |
| Machine, power limits | ASUS ROG Flow Z13 GZ302EA, Ryzen AI Max+ 395, Radeon 8060S, 128 GB. Configured SPL/SPPT/FPPT 70/75/80 W. GPU 2,400 MHz, fabric 2,000 MHz. |
| Halogen image | 0.24.2, image `3533fa07c8aa`, native Loom 0.3.0. Same scheduler and sampler on both builds. |
| Weights and revision | Quat3rnion abliterated Nano 95B-A7B Preview `960ca4a` and tlwu DFlash2 `9ab9d4a` |
| Slots, context, variant | 16 slots, 1,048,576 context capacity, DFlash2. One active text request for cold prefill. |
| Benchmark, version, passes | BetterBench 26.12.2.2 with seed 1085 and low reasoning. Single stream uses 3 warmups and 20 measured runs per category at temperature 0.7. Cold prefill uses 3 distinct synthetic requests per size at temperature 0. |

After the proposal fix I measured the revised PR and reused the `62f7764` results from the same machine and settings. The builds ran at different times. Each phase started a fresh server. Cold requests used identical inputs with zero cached tokens. Prefill divides fresh tokens by time to the first nonempty streamed reasoning or answer chunk, including HTTP overhead. All 4,812 samples at ≥80% GPU activity recorded 2,400 MHz GPU and 2,000 MHz fabric.

## Changes

Attention and recurrent state advance in order through two 4,096-token panels. Both panels feed a single batch of routed experts at each of 28 layers. Smaller requests retain the single-panel path. The verifier still packs at most 4,096 rows and reserves space for every remaining span.

Main runs a short final batch through a different projection kernel. For a single text span with 1–8 tokens left after 4K, the fix advances the first panel, then runs the short batch on the GPU. It also preserves the 1,024 + 1 split for a 1,025-token remainder. The engine samples once. Full 8K panels still share expert work.

**Review fixes.** `604956f` widens reads and writes during proposal, which sees the original packet before the verifier packs it. A 4,096-token prompt can place the next span at index 4,096. The original packet can reach index 8,191. Packed destinations still stop at 4,095. `8852553` gives the two expert panels different activations, routing IDs and coefficients and checks their joint output against two independent baseline runs.

Rows 1–7 use earlier 32K profiles, 8–12 use GPU replays, 13 compares optimized 4K and 8K builds, and 14 compares the 8K workload before and after the short-tail fix. These historical timings cannot be added. The review changes address correctness and test coverage. Class A here covers the sampled kernel outputs and serial greedy hashes on the combined patch. Concurrent output parity remains unverified.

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
| Weighted decode, 1 stream (t/s) | 115.51 | 114.62 | -0.77% | Slower by paired mean |
| Aggregate throughput, 16 streams (t/s) | 264.05 | 266.47 | +0.92% | Noise |
| Cold 32K prefill (t/s) | 2,554.41 | 2,761.65 | +8.11% | Faster |
| Decode at 128K (t/s) | 89.33 | 88.78 | -0.62% | Noise |
| Peak GPU memory (GiB) | 67.38 | 71.57 | +4.19 GiB | Observed peak |

<details><summary>Full matrix</summary>

### Single-stream decode

| Category | Weight | Main median t/s | Head median t/s | Paired mean delta | 95% CI | Verdict |
|---|---:|---:|---:|---:|---:|---|
| Code | 30% | 120.65 | 119.73 | -0.72% | -0.79% to -0.66% | Slower |
| Reasoning | 20% | 100.45 | 99.58 | -0.81% | -0.90% to -0.72% | Slower |
| Prose | 15% | 90.96 | 90.12 | -0.67% | -0.79% to -0.54% | Slower |
| JSON | 15% | 134.01 | 133.16 | -0.76% | -0.85% to -0.67% | Slower |
| File edit | 10% | 128.34 | 127.56 | -0.76% | -0.87% to -0.64% | Slower |
| Summarization | 10% | 126.49 | 125.37 | -0.77% | -0.86% to -0.68% | Slower |
| Chat | 0% | 98.64 | 97.90 | -0.98% | -1.11% to -0.85% | Slower |
| Math | 0% | 138.79 | 137.68 | -0.76% | -0.83% to -0.69% | Slower |

BetterBench weights the category medians. Chat and math have zero weight. Its offline comparison tests the mean of paired differences, which can move differently from medians. Applying the same test separately to 20 weighted pass scores gives -0.75% (95% CI -0.77% to -0.73%). Running main first could affect differences this small.

Across all 160 measured requests, median time to first token was 382.9 ms on main and 343.1 ms on head.

### Fresh prompt processing

| Prompt | Main t/s (range) | Head t/s (range) | Delta | First token, main → head | Verdict |
|---|---:|---:|---:|---:|---|
| 2K | 2,237.54 (2,215.5–2,251.1) | 2,383.22 (2,379.0–2,389.2) | +6.51% | 0.915 → 0.859 s | Faster |
| 4K | 2,504.30 (2,503.6–2,504.9) | 2,634.14 (2,627.9–2,656.8) | +5.18% | 1.636 → 1.555 s | Faster |
| 8K | 2,392.38 (2,389.7–2,529.0) | 2,594.52 (2,586.1–2,595.3) | +8.45% | 3.424 → 3.157 s | Faster |
| 16K | 2,488.81 (2,486.7–2,491.2) | 2,703.57 (2,699.2–2,704.4) | +8.63% | 6.583 → 6.060 s | Faster |
| 32K | 2,554.41 (2,534.3–2,576.2) | 2,761.65 (2,758.0–2,781.5) | +8.11% | 12.828 → 11.865 s | Faster |
| 64K | 2,533.69 (2,533.0–2,534.4) | 2,764.21 (2,764.0–2,764.9) | +9.10% | 25.866 → 23.709 s | Faster |
| 128K | 2,497.72 (2,493.7–2,503.3) | 2,724.86 (2,724.0–2,725.3) | +9.09% | 52.476 → 48.102 s | Faster |

Prefill, depth and aggregate results use three runs per build. A speed change requires non-overlapping ranges. Overlap is marked as noise.

### Decode at depth and concurrency

| Workload | Main t/s (range) | Head t/s (range) | Delta | Verdict |
|---|---:|---:|---:|---|
| Decode at 32K | 96.29 (95.4–97.0) | 95.33 (94.5–96.0) | -1.00% | Noise |
| Decode at 128K | 89.33 (84.9–92.4) | 88.78 (84.0–91.8) | -0.62% | Noise |
| C1 aggregate | 95.69 (95.1–96.5) | 97.17 (96.4–97.9) | +1.55% | Noise |
| C2 aggregate | 126.72 (123.2–126.8) | 127.00 (123.9–127.5) | +0.22% | Noise |
| C4 aggregate | 160.79 (159.3–163.4) | 163.65 (161.6–165.3) | +1.78% | Noise |
| C8 aggregate | 205.87 (205.7–205.9) | 206.66 (200.4–210.7) | +0.38% | Noise |
| C16 aggregate | 264.05 (262.5–265.4) | 266.47 (264.8–270.0) | +0.92% | Noise |

Depth uses three greedy completions per length, counting tokens after the first over the time between the first and last streamed token. C1–C16 divide total generated tokens by batch wall time, including prefill and queueing. Each batch has 16 requests, two per category, capped at 128 generated tokens.

Two initial main runs lost connections at C16 through the container relay. Both were excluded. The scored concurrency runs used direct loopback on both builds with the same 240 requests.

### Memory

| Counter | Main (GiB) | Head (GiB) | Difference |
|---|---:|---:|---:|
| Device-wide GTT + VRAM | 67.381 | 71.572 | +4.191 |
| Container memory.peak | 34.106 | 35.912 | +1.806 |
| Engine RSS high-water mark | 0.969 | 1.058 | +0.090 |

GPU memory is the peak combined AMDGPU GTT and VRAM allocation sampled every 0.5 s. The other counters overlap with those allocations. Both peaks use the same phases. The separate 2K and 32K comparison is excluded from memory totals because the main run recorded clocks and temperature only.

The gap was 0.31 GiB at the end of the last 4K prompt, 4.13 GiB at the end of the first 8K prompt and 4.19 GiB at the end of the last 128K prompt. The increase coincided with first use of the two-panel path. The counters cannot attribute it to individual buffers.

</details>

[Raw base and head results](BenchmarkMatrix-8852553.zip) · [Full CSV](BenchmarkMatrix-8852553.csv) · [BetterBench comparison](bb-compare44.md) · [Earlier boundary analysis](https://github.com/jaberrio/textiles/blob/0eedbb82a64bf1833cb8523957b13d34e47691b2/BoundaryFix.md)

## Trade-offs

- **Decode slowed in all eight categories.** All 160 measured requests decoded more slowly, with the same outputs, token counts and chunk counts. The mean gap between streamed updates rose from 22.27 to 22.45 ms. Weighted throughput fell 0.77%. The runs took place at different times, so this comparison cannot isolate the cause.
- Faster first tokens saved 6.22 s summed over those 160 requests. Subsequent updates took 4.22 s longer in total. Summed request time fell by 2.00 s. Longer generations can outweigh this prefill benefit.
- On `5adfa8d7e`, interleaving 4,097-token and 8K prompts moved the initial allocation cost to the first 8K request. Its first token took 240–249 ms longer than the earlier 8K prototype. The combined latency across 12 requests changed by at most 0.21%. This diagnostic was outside the revised timing matrix.
- Peak GPU allocations rose by 4.19 GiB. The extra hidden panel uses 48 MiB. The DFlash feedback minimum grows by 48 MiB, W1 activations by 320 MiB and W2 output by 60 MiB. Buffers can share storage. DRAM bytes per token were not measured.
- Short tails require a second stage. Prefill capacity rises from 4,096 to 8,192 tokens. Weights, slot count, context length and checkpoint limits are unchanged.

## Correctness

| Check | Command or method | Result |
|---|---|---|
| Package and variants | `bash tools/check.sh` and `python3 programs/Quat3rnion/nemochonk/variants/check.py` | 5 programs and 2 export checks passed |
| Original-packet bounds | `python3 tools/test-nemochonk-ngram.py` | All 24 new cases failed on `8a1451b` and passed on the revised program. They cover 2, 4, 8 and 16 spans, hits, misses, padding and MTP reads. Reverting only MTP bounds reproduced 8 failures. Test-only commit `993c37a` also checks the active mask and padded rows. |
| GPU proposal path | Additional gfx1151 fixtures for n-gram, MTP preparation and Q1K selection | 48 packets passed 168 bitwise comparisons, including a final write at index 8,191 and guard words. The Q1K launch grid was fixed to the active lanes for Loom tests. |
| Paired experts | `tools/test-prefill-moe.py` on gfx1151 with `62f7764` as baseline | Both `y` and `out` matched concatenated independent 4K references under skewed and hot routing. All 81,920 routes formed a permutation. A separate control duplicated the first panel’s activations and failed the output check even though the permutation passed. |
| DFlash2 and highest slots | `python3 tools/test-nemochonk-dflash.py --gpu` | 79 checks passed, including slot 15, a 4,097-token split and mixed packets after a gap. |
| Short-batch routing | `python3 tools/test-nemochonk.py --gpu` | 14 GPU checks passed, including the short-tail cases. |
| BetterBench outputs | Request, reasoning, answer, counts and stop reason | 160/160 measured and 24/24 warmup records matched. Visible answers appeared in 100/160 on main and 100/160 on head. |
| T=0 cold prompts | Digests, counts and stop reasons | 21/21 matched. All reached the limit during reasoning. |
| `HALOGEN_KV_SLOTS=2` and max sessions | Fresh servers at 2 and 16 slots | Both builds found the label in the 16,790-token prompt at both settings. 12/12 serial checks matched and all 18 concurrent lookups were correct per build. |
| Existing host failures | `python3 tools/test-nemochonk-draw.py` | Same eight `chain_*` confidence failures on both builds. The check expects a Boolean where the kernel writes probability bits. Token checks passed. |
| GPU faults | Kernel journal from 2026-12-27 23:41:26 UTC to 2026-12-28 00:12:32 UTC | No matching GPU faults, resets or timeouts. Direct `dmesg` access was restricted. |
| Storage and cache | `tools/test-nemochonk-paged-kv.py` against flat `b385a8b` | 71 kernels, 773 launches and 8 storage shapes passed. |

**Concurrent replay** — 94/96 complete C1 and C2 records matched. Across C1–C16, 152/240 complete records matched and visible text differed in 13/240 cases. The two greedy C16 comparisons found 7 and 0 differing generations out of 16. Comparing each build with itself found 13/16 on main and 10/16 on head. Concurrent output parity remains unverified.

**Earlier checks** — On `5adfa8d7e`, the short-tail fix matched 12/12 boundary cases, 36/36 DFlash2 replays, 16/16 built-in MTP cases and the three original divergent answers through natural stop. The 4,097- and 4,098-token appends both returned the requested label. Earlier GPU checks covered 18 dense cases, four WY and four GDP shapes and sparse selector IDs. An 8K pilot matched all 16,777,216 sampled logits. The [prior evidence](https://raw.githubusercontent.com/jaberrio/textiles/0eedbb82a64bf1833cb8523957b13d34e47691b2/BenchmarkMatrix-5adfa8d.zip) documents those diagnostics separately.

## Not tested

The live matrix used the abliterated DFlash2 text package. Non-abliterated weights, image requests and a full end-to-end built-in MTP sweep were outside this run. The optional boundary and order timing sweeps were not repeated. Parity claims apply only to the checked outputs.

## Sources

Based on [Textiles main at 62f7764](https://github.com/peonist-ai/textiles/commit/62f7764b5da5eeb3fcfd1412058d25f77dab6f1a). Existing weights and the optional [DFlash2 revision](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2/tree/9ab9d4aa5aa89e631f4f2e8b640e96e03943abd6) are unchanged. The timing harness uses [BetterBench](https://github.com/GGZ14/BetterBench).

## Checklist

- [x] Submitted under Apache-2.0.
- [x] No weights or new third-party files are committed.
- [x] `bash tools/check.sh` passes.
- [x] Each optimization has its own commit.
- [x] The parity tests exercise the new path with nonzero outputs.
- [x] The 20-pass run covers the last change to measured program code.
- [x] `tested_with` and `reported` match the measured program and table.
- [x] Updated the 32K prefill milestone. C16 did not qualify for a milestone.
