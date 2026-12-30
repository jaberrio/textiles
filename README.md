# NemoChonk benchmark results for forced input batching

[Download the raw results and audit scripts](NemoChonk-034d14f-evidence.zip) or [read the full matrix](matrix.csv).

The original comparison used main [9f57e5b](https://github.com/peonist-ai/textiles/commit/9f57e5b16168fb38f7ca3428ad86a94bd078f2fe) and the measured program [034d14f](https://github.com/jaberrio/textiles/commit/034d14f2edb01d53555d7191a7d9216a49ea856a). Both ran on the same ZFlow with Halogen 0.27.0, stock weights, DFlash2, 16 slots and a fixed 2,400 MHz GPU.

The matrix uses category medians. [BetterBench compare](compare.md) reports per-pass differences. The primary results are in [summary.json](summary.json). [Follow-up checks](followup.json) keep reverse-order trials and controlled request scheduling separate.

## Verify the archive

The ZIP has SHA-256 `eb0b202bf759f2d26dc7823c00c3fac54f47678ba55b1139edaafee6f652de48`. Extract it to a new directory and run the following there with Python 3.11 or newer and NumPy.

```sh
sha256sum -c CONTENTS.sha256
python3 -B audit_matrix.py
python3 -B audit_parity.py
python3 -B audit_followup.py
```

See the README inside the ZIP for reproduction instructions and the limits of the output comparisons.
