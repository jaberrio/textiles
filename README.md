# NemoChonk 8K prefill measurements for Textiles #44

[PR #44](https://github.com/peonist-ai/textiles/pull/44) · [Measurement details](PR.md) · [Full CSV](BenchmarkMatrix-8852553.csv) · [BetterBench comparison](bb-compare44.md) · [Evidence ZIP](BenchmarkMatrix-8852553.zip)

The revised program at `8852553` was measured against the earlier `62f7764` results on the same ZFlow machine with matching settings. The follow-up test and metadata commits leave the measured program unchanged.

Cold 32K prefill improved 8.11%. Weighted single-stream decode fell 0.77%. The C16 ranges overlap. All 184 serial BetterBench records matched. Concurrent output parity remains unverified.

Extract the ZIP and run `python -B verify44.py` with Python 3.10 or newer to check the raw records and regenerate the figures offline. Run `python -B tables44.py` for Markdown tables and the CSV.

The ZIP has SHA-256 digest `b7ed29d3d307b284d8bfbe8fc2e34570a5a995260d1a83dbd167b5bd672f4095`.
