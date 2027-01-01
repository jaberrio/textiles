# Agnes 3.1 Pro prefill on Strix Halo

The experiment compares [stock 869f4f8](https://github.com/peonist-ai/textiles/commit/869f4f83573019636a6dc950ebbdf2f649694453) with [70b2fb2](https://github.com/jaberrio/textiles/commit/70b2fb28b0e0123ea67a4a0c9443c79e363e6abf). Main at 0982e71 and stock have the same Agnes subtree. Graph ecf19c89 was introduced in 72267cb. The two later commits only add tests, so the raw BetterBench notes use 72267cb for the patch. The measured graph and 33 other runtime files are identified by SHA-256 in each manifest.

See [RESULTS.md](RESULTS.md) for the tables and [matrix.csv](matrix.csv) for the unrounded values. This is a preliminary BetterBench `--quick` comparison on one ROG Flow Z13, Ryzen AI Max+ 395, gfx1151, 128 GB, 70 W sustained with dynamic clocks. It covers five measured single-stream passes per category. The longer 20-pass merge run and dedicated long-context decode were skipped.

[Download the evidence ZIP](Agnes-70b2fb2-evidence.zip) and extract it into an empty directory. The README inside covers the commands, raw records, diagnostic builds, functional checks and known differences.

- ZIP SHA-256 `1187bc7b47cd04b4aa4f912ced8890a82477d3dc89b5c439878657ff6d77bedd`
- Internal manifest SHA-256 `c418f580329c63c95debad592d7b1381622144bafd390e81b2ff31fe73648b96`
