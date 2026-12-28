# NemoChonk prefill evidence

The baseline is [main after #56](https://github.com/peonist-ai/textiles/commit/7232d775220ec8efb3d360ec318a24ab157c9e78). The measured PR commit is [c52d8c3](https://github.com/jaberrio/textiles/commit/c52d8c318e52d19d13dde156131fe781fac32fdd). The last metadata commit only updates `provenance.json`. All timings came from the same ZFlow with a 70 W sustained limit, GPU at 2,400 MHz and fabric at 2,000 MHz. Both arms used the same native Halogen 0.24.2 and Loom 0.3.0 release.

Cold 32K prefill went from 3,088.87 to 3,158.31 t/s (+2.25%, noise). Single-stream decode went from 115.18 to 115.19 t/s (+0.01%, faster). See [the full matrix](tables.md), [the CSV](matrix.csv) or [the component timings](profiles.csv).

[Download raw results and reproduction scripts](BenchmarkMatrix-c52d8c3.zip)

ZIP SHA-256 `99a159747a11495b1dead77ebe8a6a81f9c355f03a68e774a1c55709b880b522`
