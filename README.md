# PR #38 rebase validation

Baseline is merged #33 at `0c9ff735fc54786012539a76a9dda6897590d8c7`. The measured candidate is `d097dde640d6028609f750f7590ea2d6aa4f4bd6`. Both include the upstream MTP owner fix.

| Matched run on ZFlow | Baseline | Candidate |
|---|---:|---:|
| Weighted decode | 113.05 t/s | 114.18 t/s |
| Median TTFT | 273.82 ms | 273.81 ms |
| Cold 32K prefill | 2,200.57 t/s | 2,197.64 t/s |

All 184 single-stream output records matched. The controlled C8 target-verifier replay used the archived C16 workload and matched 14,942,208 logits and 57 packed target rows. Separate unconstrained C16 HTTP batches varied by run and build. See both the per-request hashes and the fixed-input report.

- [Summary](summary.json), [baseline](base2), and [candidate](head2) contain request digests, output hashes and timings.
- [Controlled baseline replay](passControl/report.json), [candidate replay](passMeasured/report.json), and [synthetic kernel parity](kernel-parity.json) cover the verifier checks.
- To regenerate the matched summary, run `python3 summarize-pr38.py base2 head2 summary.json`. The execution scripts refer to the existing ZFlow Loom lab and the earlier benchmark harness. This archive includes the data needed to reproduce the calculation.
