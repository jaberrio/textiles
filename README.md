# NemoChonk DFlash2 measurements on ZFlow

Download **[BenchmarkMatrix-d19aaf5.zip](./BenchmarkMatrix-d19aaf5.zip)** for the data, analysis and reproduction scripts. The two builds are Textiles main [`0ed2a95`](https://github.com/peonist-ai/textiles/commit/0ed2a952760546541b7383691a772f1563add869) and [`d19aaf5`](https://github.com/jaberrio/textiles/commit/d19aaf500946b6437678eed275af6d00423307de). The same Halogen 0.27.0 image served both.

## Verify the results offline

Extract the archive. In a fresh copy, run the following from its root with Python 3 and NumPy installed.

```sh
sha256sum -c SHA256SUMS
python3 -B audit.py
python3 -B matrix_csv.py
```

- `versions.json` pins the sources, package file digests, runtime, hardware and workload. `runtime.env` records the environment for the main performance runs. The native chat preset sets the actual context and prefill capacities. The API reports the package context of 1,048,576. Its generic drafter fields do not identify the DFlash2 graph embedded in this package. See `bench.active.sha256`, the package hashes and `component.json`.
- `main27` and `head27` contain the original BetterBench result JSON with the container hostname replaced by ZFlow. Each server processed the same 184 different nonces, including three warmups per category. `compare27.md` contains the BetterBench offline comparison. The additional 95% interval in `decode-comparison.json` uses 16,000 paired resamples within prompt ID, seed 2228. Sequential runs may include time drift.
- `baseplus` and `headplus` contain cold prompts, concurrency, retrieval and boundary tests. The two decode-at-depth rows reuse the 192-token generations in the cold test. Throughput includes reasoning. The three-repeat matrix flags disjoint ranges as faster or slower and overlapping ones as noise. This rule is descriptive.
- `base2` and `head2` contain separate profiled diagnostics, two-slot tests and serial replay. `baselive` and `headlive` contain unprofiled short requests, the sampling checks and guide results. The guide includes cancellation and concurrency. Its API hashes are stored separately from the first 38 requests in each live run.
- `output-hashes.jsonl` retains request, stop, reasoning, answer and token information. The token digest is SHA-256 of ordered unsigned 32-bit IDs in little-endian form. The logging hook ran on both builds. The export excludes raw token lists, completion text, weights and container files. The sampling logs retain digests and verdicts only.
- `gpu/negative.json` is a deliberate negative control. The previous sampler read a score after adding zero and failed two signed-zero comparisons. `gpu/shape.json` and `gpu/head.json` are the corrected bitwise tests. `gpu/ci.log` shows the package checks and omits the generated repository index.

### Nonzero wrapper exits

All 20 passes completed on both builds. The main timing wrapper exited 1 after checking the kernel log. The display driver reported `optc3_lock` on both builds. The other runs retained this warning in `new-faults.log` and treated it separately. The stock single-request sampler test reports seed-dependent greedy output on **both** builds. The original two-slot main wrapper exited 1 at that check before the lanes check. The other sampling wrappers collected the remaining checks and returned 17 for the recorded failure. See the sampling logs. Batched runs can differ even on repeats of the same binary. Fixed-input serial comparisons are reported separately.

## Repeat on a compatible machine

Use Linux, Podman, the gfx1151 Loom tools and the prerequisites in the Textiles NemoChonk README. Allow space for the installed packages. Use a local branch or tag at each measured SHA so `tools/install.py` can clone the named ref. From each corresponding checkout, set `DEST` to a different empty parent directory and use

```sh
export OPENBLAS_NUM_THREADS=6 OMP_NUM_THREADS=6
python3 tools/install.py Quat3rnion/nemochonk --variant stock --dflash --slots 16 \
  --repo "$PWD" --ref "$(git branch --show-current)" --dest "$DEST"
```

Check the derived hashes against `versions.json`. The measured builds used the same pinned local weight files. The harness uses the digest in `versions.json` on both sides in place of the older default launcher on main. It does not configure power or stop other services.

Use the extracted archive root as the working directory. Set `BB` to the BetterBench 26.12.2.2 checkout containing `corpus/v1` and `betterbench/`, `REPO` to the matching Textiles source, and `PKG` to the installed `$DEST/Quat3rnion/nemochonk-dflash`. Run each command once with `SIDE=main` and once with `SIDE=head` against the matching paths, in separate fresh output directories. Use an idle GPU. The control scripts open a private unnetworked container.

```sh
bash run-evidence.sh "$SIDE" decode "$PKG" "$BB" "$REPO" "$SIDE-decode"
bash run-evidence.sh "$SIDE" matrix "$PKG" "$BB" "$REPO" "$SIDE-matrix"
bash run-evidence.sh "$SIDE" controls "$PKG" "$BB" "$REPO" "$SIDE-controls"
bash run-evidence.sh "$SIDE" profile "$PKG" "$BB" "$REPO" "$SIDE-profile"
```

The last two commands report the sampler test status after the other checks finish. For the bitwise tests, use the candidate package and the two rendered files with `loom-test` on PATH.

```sh
python3 -B gpu_parity.py "$HEAD_PKG" main-decode/active.loom head-decode/active.loom
python3 -B "$HEAD_REPO/tools/test-nemochonk-dflash.py" --gpu
```

The profile is a separate run. `component.json` records the raw trace hashes, complete dispatch counts and skipped trailing bytes. The two `*-dispatches.json` files supply the per-submission times without distributing large binary traces. To regenerate them, place the two new `diagnostic.irpf` files in `logs/base2` and `logs/head2` and pass the IREE profiling tool path to `component.py`. The parser terminates the complete record stream if necessary without adding timed events.
