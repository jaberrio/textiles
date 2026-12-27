# NemoChonk 8K prefill measurements

[Performance matrix](PR.md) · [Boundary behavior](BoundaryFix.md) · [CSV](BenchmarkMatrix-5adfa8d.csv) · [BetterBench comparison](bb-compare9.md) · [Full evidence ZIP](BenchmarkMatrix-5adfa8d.zip)

The comparison uses Textiles main `62f7764` and the measured program `5adfa8d7e` on the same ROG Flow Z13 with 16 slots, Halogen 0.24.2 and DFlash2. The final chart and provenance commit changes no program code.

The [archive](BenchmarkMatrix-5adfa8d.zip) contains the recorded results, input and output digests, clock and memory samples, probe descriptions and verification scripts. The README inside covers reproduction. For an offline check after extraction, use Python 3.10 or newer.

~~~sh
python -B verify_matrix9.py
python -B verify_tail9.py
python -B proof9.py
~~~

The ZIP has SHA-256 digest `49b2887c540755396de996385929d8dfadfa8e8dcc736da7bcb65e1bcc7f09d1`.
