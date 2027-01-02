# Agnes · focused review checks

These checks used the same local `d6979a0` graph and Dyluhn weights as the 20-pass run. Each group had its own server. The comparisons use [archived prompt and output hashes](previous-checks.json). No reference model was launched.

## Ordinary output

| Archived reference | Greedy text hashes equal | Seeded sample equal | Greedy differences |
|---|---:|---:|---|
| `48b132f` earlier Dyluhn | 14/15 | Yes | needle:208 |
| `25c7cc6` earlier default | 15/15 | Yes | None |
| `869f4f8` archived stock | 13/15 | Yes | greedy, needle:208 |

The arithmetic response included 701, 644 and 1,345. The retrieval test found `OCEAN-4267` at 33,048 tokens. The other 13 greedy prompts asked for a short acknowledgement. This checks text hashes, not token-level distributions or general instruction-following quality. The seeded sample used temperature 0.65, top-p 0.93, top-k 25 and seed 7123. Reasoning was disabled for these probes.

## Cold prefill on fixed prompts

These are engine counters on fresh prompts. Each row uses the same inputs as the earlier Dyluhn check. There were three lengths per row except at 64K. Both sides used the same draft weights. They ran in separate sessions, so changes are descriptive.

| Actual tokens | N | Archived `48b132f` t/s | Local `d6979a0` t/s | Median change | Old range t/s | New range t/s | Local TTFT (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2,308–2,337 | 3 | 1,014.2 | 1,218.3 | +20.1% | 995.9–1,015.0 | 1,212.0–1,290.9 | 1.93 |
| 8,332–8,444 | 3 | 1,018.7 | 1,626.8 | +59.7% | 996.6–1,029.7 | 1,573.2–1,634.2 | 5.18 |
| 16,519–16,588 | 3 | 1,018.4 | 1,713.8 | +68.3% | 970.2–1,018.8 | 1,605.0–1,730.0 | 9.71 |
| 32,945–33,009 | 3 | 1,790.5 | 1,802.5 | +0.7% | 1,715.4–1,807.6 | 1,768.9–1,803.1 | 18.35 |
| 65,330 | 1 | 1,772.1 | 1,803.0 | — | — | — | 36.31 |

Each local result at 2K, 8K and 16K exceeded the highest archived rate at its size. The 32K ranges overlap. There is only one 64K measurement on each build. Neither longer length establishes a speedup. The TTFT column measures wall time until the first visible answer text, with reasoning off.

**Local package metadata** uses pooled time for cold 32K prefill. The three prompts total 98,960 tokens over 55.243 seconds, or **1,791.3 t/s**. The table reports the median of the three individual rates.

Device-wide VRAM plus GTT on the same sequence peaked at 98.63 GiB in the archive and 88.79 GiB on this patch. These are sampled device readings. The engine tracks its internal allocation pool separately.

[Fixed-input results](ag20reviewdyl/1-ast20dyl.jsonl) · [Telemetry](ag20reviewdyl/1-ast20dyl-hw.csv)

## Steady single-stream decode at depth

Three different arithmetic prompts per depth, greedy, reasoning disabled, up to 96 generated tokens. The rate counts tokens after the first, divided by elapsed time from the first visible update to the last. TTFT includes any first-use overhead and appears separately.

| Prompt tokens | N | Cached tokens | Median TTFT (s) | Median decode t/s | Range t/s | Output tokens |
|---|---:|---|---:|---:|---|---|
| 32,768 | 3 | 0, 0, 0 | 17.90 | 24.66 | 23.80–26.29 | 92, 96, 92 |
| 130,944 | 3 | 0, 0, 0 | 71.20 | 10.13 | 9.54–10.83 | 92, 92, 92 |

Against the earlier default drafter, 2/6 output hashes matched at depth.
Against archived stock, 3/6 output hashes matched at depth.

**Repeated input at 32,768 tokens.** The same uncached prompt ran twice on the same Dyluhn graph, with temperature zero, the same seed, and a 96-token cap. One run followed the functional checks. The other was the first request on a fresh server. Their responses differed.

| Local request order | Generated tokens | Text SHA-256 prefix | Identical archived output |
|---|---:|---|---|
| [After the slot and cache checks](ag20testfour/1-ast20dyl.jsonl) | 96 | `01600de0b99c` | `25c7cc6` |
| [First on a new server](ag20reviewdyl/2-ast20dyl.jsonl) | 92 | `5f39b6d787a8` | `869f4f8` |

The repeat rules out a bit-exact serving claim. These two runs do not identify the cause or isolate an effect of the patch. The probes saved hashes and short excerpts, so they cannot establish the semantic quality of the complete responses.

Peak device allocation was 84.46 GiB. The 130,944-token prompt leaves 128 positions in the 131,072-token context.

[Deep-context results](ag20reviewdyl/2-ast20dyl.jsonl) · [Telemetry](ag20reviewdyl/2-ast20dyl-hw.csv)

## Prefix reuse across restart

Cold, RAM and disk replay returned exactly `SKY-9407` for the same 33,737-token prompt. They reused 0, 33,730 and 33,730 tokens, respectively. After a new process started, the disk hit restored 778.4 MiB in 161.9 ms with zero restoration failures. Only this synthetic case was checked. The temporary cache was isolated from normal serving.

[First process](ag20reviewdyl/3-ast20dyl.jsonl) · [After restart](ag20reviewdyl/4-ast20dyl.jsonl)
