"""Exercise the actual split and restore kernels on gfx1151 without model weights.

Run python3 packing/test_prefill_split.py with NumPy and loom-test on PATH.
"""
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def test_case(work, n, stop):
    """Stop after each stage so a symmetric restore cannot hide a wrong shift."""
    wide = n == 32768
    stages = ("pipe_head", "pipe_full", "pipe_shift", "pipe_restore") if wide else (
        "edge_head", "edge_tail", "edge_restore")
    name = f"n{n}_{stages[stop]}"
    rows = [f"check.case public @{name} {{"]
    types = {}

    def bind(key, values):
        file = f"{name}_{key}.npy"
        np.save(work / file, values.astype(np.int32))
        types[key] = f"tensor<{values.size}xi32>"
        rows.append(f'  %{key} = check.file.read.npy path("{file}") : {types[key]}')

    # One text span. KV and mRoPE source positions deliberately differ.
    meta = np.array([1, 248044, 0, n, n, 7903, 7, 2, 0, 9, 0, 11, 7123, 6421])
    ids = np.arange(n) + 101
    bind("meta", meta)
    bind("ids", ids)
    bind("saved", np.array([-7]))
    args = ["meta", "ids", "saved"]
    if wide:
        bind("unused", np.array([13]))
        args.append("unused")

    prefix = 2048 if wide else n - n % 4096
    if stop == 0:
        meta[3:5] = prefix
    if stages[stop] in ("edge_tail", "pipe_shift"):
        meta[3:5] = n - prefix
        meta[[5, 13]] += prefix
        if wide:
            ids = np.roll(ids, -prefix)
        else:
            k = n - prefix
            ids[:k], ids[-k:] = ids[-k:].copy(), ids[:k].copy()
    bind("expected_meta", meta)
    bind("expected_ids", ids)

    inputs = ", ".join("%" + key for key in args)
    signature = ", ".join(types[key] for key in args)
    rows.append("  kernel.launch.serial {")
    for stage in stages[:stop + 1]:
        rows.append(f"    kernel.launch @agnes_{stage}_kernel[]({inputs}) : []({signature})")
    rows.append("  }")
    for key in ("meta", "ids"):
        rows.append(f"  check.expect.bitwise actual(%{key}) expected(%expected_{key}) : {types[key]}")
    rows.extend(["  check.return", "}"])
    return "\n".join(rows)


def main():
    source = (Path(__file__).resolve().parents[1] / "program/engram.loom").read_text()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        cases = [test_case(work, n, stop) for n in (4097, 4098, 8224, 28704, 32768)
                 for stop in range(4 if n == 32768 else 3)]
        # Use just the kernels under test so no runtime services are needed.
        kernels = []
        for part in source.split("kernel.def ")[1:]:
            if not part.startswith(('export("agnes_edge_', 'export("agnes_pipe_')):
                continue
            if "materialize" not in part.splitlines()[0]:
                kernels.append("kernel.def " + part.split("\n}\n", 1)[0] + "\n}")
        (work / "split.loom").write_text("\n\n".join(kernels + cases) + "\n")
        result = subprocess.check_output(
            ["loom-test", "split.loom", "--device=amdgpu", "--target=amdgpu:gfx1151"], cwd=work)
        samples = json.loads(result)["samples"]
        if len(samples) != len(cases) or not all(
                s["passed"] and s["expectations"]["passed_count"] == 2 for s in samples):
            raise SystemExit(result.decode())
        print(f"{len(samples)} split stages passed for metadata and token IDs")


if __name__ == "__main__":
    main()
