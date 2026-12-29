"""Verify StrideKV MTP p1 index reuse and the 2048-token crossing.

Runs all checks without a GPU or model weights via test-nemochonk-paged-kv.py's Loom IR
interpreter, and optionally executes the extracted kernels directly on amdgpu:gfx1151 via
`loom-test` when passed `--gpu`.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROGRAM = ROOT / "programs/Quat3rnion/nemochonk/program"


def load_interpreter():
    kv = runpy.run_path(str(Path(__file__).with_name("test-nemochonk-paged-kv.py")))
    orig_step = kv["Group"].step

    def step_with_negf(self, op, tag, rest, a, env, on):
        if op == "scalar.negf":
            return -a[0]
        return orig_step(self, op, tag, rest, a, env, on)

    kv["Group"].step = step_with_negf
    return kv


def make_scores_and_indices(n_rows: int, active_rows: list[int], pos_of: dict[int, int], seed: int):
    """Build deterministic non-zero scores and top-2048 indices with known lowest-scoring entries."""
    rng = np.random.default_rng(seed)
    scores = np.zeros((n_rows, 1048576), "<f4")
    indices = np.full((n_rows, 2048), -1, "<i4")
    lowest_by_row = {}
    for r in active_rows:
        p = pos_of[r]
        if p < 2048:
            indices[r, : p + 1] = np.arange(p + 1, dtype="<i4")
            scores[r, : p + 1] = rng.uniform(1.0, 10.0, size=p + 1).astype("<f4")
            lowest_by_row[r] = []
            continue
        # Pick 2048 unique positions including attention sinks [0..3], a needle at 512, and recent [p-3..p].
        must = [0, 1, 2, 3, 512, p - 3, p - 2, p - 1, p]
        pool = np.setdiff1d(np.arange(p + 1, dtype="<i4"), np.array(must, dtype="<i4"))
        rest = rng.choice(pool, size=2048 - len(must), replace=False)
        sel = np.concatenate([np.array(must, dtype="<i4"), rest])
        rng.shuffle(sel)
        indices[r] = sel
        # Assign strictly positive scores with 8 unique lowest-scoring non-must victims.
        sc = rng.uniform(5.0, 20.0, size=2048).astype("<f4")
        must_set = set(must)
        victim_slots = [i for i, idx in enumerate(sel) if int(idx) not in must_set][:8]
        for rank, slot in enumerate(victim_slots):
            # rank 0 is lowest (0.10), rank 7 is 8th lowest (0.80)
            sc[slot] = np.float32(0.10 * (rank + 1))
        scores[r, sel] = sc
        lowest_by_row[r] = [int(sel[s]) for s in victim_slots]
    return scores, indices, lowest_by_row


def test_tier1(kv, code):
    """Verify Tier 1 MTP p1 prep, crossing-2048 gate (2044..2047), and tail patching."""
    for name in ("stridekv_mtp_prep_1", "stridekv_mtp_cross_gate_1", "stridekv_mtp_patch_1"):
        assert name in code, f"missing Tier 1 kernel @{name}"

    def run_prep(pos, scores, indices, gate):
        kv["run"](code, "stridekv_mtp_prep_1", {
            "%pos": kv["Buffer"](np.array([pos], "<i4").view("u1")),
            "%scores": kv["Buffer"](scores.ravel().view("u1")),
            "%indices": kv["Buffer"](indices.ravel().view("u1")),
            "%gate": kv["Buffer"](np.array([gate], "<i4").view("u1")),
        })

    def run_gate(pos, gate, step_k):
        cg = np.full(1, -1, "<i4")
        pg = np.full(1, -1, "<i4")
        kv["run"](code, "stridekv_mtp_cross_gate_1", {
            "%pos": kv["Buffer"](np.array([pos], "<i4").view("u1")),
            "%gate": kv["Buffer"](np.array([gate], "<i4").view("u1")),
            "%step_k": step_k,
            "%cross_go": kv["Buffer"](cg.view("u1")),
            "%patch_go": kv["Buffer"](pg.view("u1")),
        })
        return int(cg[0]), int(pg[0])

    def run_patch(pos, indices, gate, step_k):
        kv["run"](code, "stridekv_mtp_patch_1", {
            "%pos": kv["Buffer"](np.array([pos], "<i4").view("u1")),
            "%indices": kv["Buffer"](indices.ravel().view("u1")),
            "%gate": kv["Buffer"](np.array([gate], "<i4").view("u1")),
            "%step_k": step_k,
        })

    # 1. Dense context (< 2044): Step 0 + Steps 1..4 append cleanly in order.
    scores, indices, _ = make_scores_and_indices(1, [0], {0: 100}, seed=11)
    run_prep(100, scores, indices, gate=1)
    np.testing.assert_array_equal(indices[0, :101], np.arange(101, dtype="<i4"))
    np.testing.assert_array_equal(indices[0, 101:], -1)
    for k in (1, 2, 3, 4):
        p = 100 + k
        cg, pg = run_gate(p, gate=1, step_k=k)
        assert (cg, pg) == (0, 1), f"dense p={p} k={k}: got {(cg, pg)}"
        run_patch(p, indices, gate=pg, step_k=k)
        np.testing.assert_array_equal(indices[0, : p + 1], np.arange(p + 1, dtype="<i4"))
        np.testing.assert_array_equal(indices[0, p + 1 :], -1)

    # 2. Crossing 2048 boundary: chains starting at 2044, 2045, 2046, 2047.
    for p0 in (2044, 2045, 2046, 2047):
        scores, indices, _ = make_scores_and_indices(1, [0], {0: p0}, seed=100 + p0)
        run_prep(p0, scores, indices, gate=1)
        # Step 0 must not touch dense IDs.
        np.testing.assert_array_equal(indices[0, : p0 + 1], np.arange(p0 + 1, dtype="<i4"))
        np.testing.assert_array_equal(indices[0, p0 + 1 :], -1)
        for k in (1, 2, 3, 4):
            p = p0 + k
            cg, pg = run_gate(p, gate=1, step_k=k)
            if p < 2048:
                assert (cg, pg) == (0, 1), f"p0={p0} k={k} p={p}: expected (0,1), got {(cg, pg)}"
                run_patch(p, indices, gate=pg, step_k=k)
                np.testing.assert_array_equal(indices[0, : p + 1], np.arange(p + 1, dtype="<i4"))
                np.testing.assert_array_equal(indices[0, p + 1 :], -1)
            else:
                # Crossing >= 2048: full exact indexer refresh runs (cg=1) and patch is skipped (pg=0),
                # so recent positions 2044..2047 are NEVER overwritten.
                assert (cg, pg) == (1, 0), f"p0={p0} k={k} p={p}: expected (1,0), got {(cg, pg)}"
                # Simulate full refresh output containing all recent positions [2044..p].
                refreshed = np.arange(p - 2047, p + 1, dtype="<i4")
                indices[0] = refreshed
                run_patch(p, indices, gate=pg, step_k=k)
                np.testing.assert_array_equal(indices[0], refreshed)
                for recent in range(2044, p + 1):
                    assert recent in indices[0], f"p0={p0} k={k}: lost recent pos {recent}"

    # 3. Sparse context (p0 = 2048 and p0 = 4096): 4 lowest-scoring moved to [2044..2047], patched cleanly.
    for p0 in (2048, 4096):
        scores, indices, lowest = make_scores_and_indices(1, [0], {0: p0}, seed=200 + p0)
        orig_set = set(indices[0].tolist())
        run_prep(p0, scores, indices, gate=1)
        assert set(indices[0].tolist()) == orig_set, "prep lost or duplicated indices"
        # lowest[0] goes to 2047, lowest[1] to 2046, lowest[2] to 2045, lowest[3] to 2044.
        assert indices[0, 2047] == lowest[0][0]
        assert indices[0, 2046] == lowest[0][1]
        assert indices[0, 2045] == lowest[0][2]
        assert indices[0, 2044] == lowest[0][3]
        keep_before = indices[0, :2044].copy()
        for sink in (0, 1, 2, 3, 512, p0 - 1, p0):
            assert sink in keep_before
        for k in (1, 2, 3, 4):
            p = p0 + k
            cg, pg = run_gate(p, gate=1, step_k=k)
            assert (cg, pg) == (0, 1), f"sparse p0={p0} k={k}: got {(cg, pg)}"
            run_patch(p, indices, gate=pg, step_k=k)
            assert indices[0, 2048 - k] == p
        np.testing.assert_array_equal(indices[0, :2044], keep_before)
        np.testing.assert_array_equal(indices[0, 2044:2048], np.array([p0 + 4, p0 + 3, p0 + 2, p0 + 1], "<i4"))

    # 4. Inactive gate (gate == 0): outputs (0, 0) and mutates nothing.
    cg, pg = run_gate(2049, gate=0, step_k=2)
    assert (cg, pg) == (0, 0)
    snap = indices.copy()
    run_prep(4096, scores, indices, gate=0)
    run_patch(4097, indices, gate=0, step_k=1)
    np.testing.assert_array_equal(indices, snap)
    print("OK: Tier 1 MTP p1 (dense, 2044-2047 crossing refresh, sparse 2048/4096 prep+patch, gate=0)")


def test_gpu(llm_path: Path):
    """Compile and execute extracted StrideKV kernels directly on amdgpu:gfx1151 via loom-test."""
    import json

    tool = str(Path(os.environ["LOOM_BIN"]) / "loom-test") if "LOOM_BIN" in os.environ else shutil.which("loom-test")
    assert tool, "loom-test not found on PATH or LOOM_BIN"
    llm = llm_path.read_text()

    wanted_kernels = ("stridekv_mtp_prep_1", "stridekv_mtp_cross_gate_1", "stridekv_mtp_patch_1")

    code = []
    for kn in wanted_kernels:
        m = re.search(rf'^kernel\.def export\("{kn}"\) @{kn}\(.*?^\}}$', llm, re.M | re.S)
        assert m, f"missing kernel @{kn}"
        code.append(m[0])

    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = Path(tmp_s)
        cases = []

        def npy_dtype(arr: np.ndarray) -> str:
            if arr.dtype == np.float32:
                return "f32"
            if arr.dtype in (np.uint8, np.int8):
                return "i8"
            return "i32"

        def add_buf(cid: str, name: str, arr: np.ndarray, types: dict[str, str]):
            a = np.ascontiguousarray(arr).reshape(-1)
            if a.dtype == np.uint8:
                a = a.view(np.int8)
            path = f"{cid}_{name}.npy"
            np.save(tmp / path, a)
            types[name] = f"tensor<{a.size}x{npy_dtype(a)}>"
            code.append(f'  %{name} = check.file.read.npy path("{path}") : {types[name]}')

        def expect_buf(cid: str, name: str, arr: np.ndarray, types: dict[str, str]):
            add_buf(cid, name + "_exp", arr, types)
            code.append(f"  check.expect.bitwise actual(%{name}) expected(%{name}_exp) : {types[name]}")

        # Case 1: Tier 1 crossing 2048 (p0=2046 -> Step 1 p=2047 patch, Step 2 p=2048 cross=1/patch=0)
        cases.append("tier1_cross_2046")
        t = {}
        code.append("check.case public @tier1_cross_2046 {")
        scores_c, idx_c, _ = make_scores_and_indices(1, [0], {0: 2046}, seed=701)
        idx_want = idx_c.copy()
        idx_want[0, 2047] = 2047
        add_buf("t1c", "p0", np.array([2046], "<i4"), t)
        add_buf("t1c", "p1", np.array([2047], "<i4"), t)
        add_buf("t1c", "p2", np.array([2048], "<i4"), t)
        add_buf("t1c", "gate", np.array([1], "<i4"), t)
        add_buf("t1c", "scores", scores_c, t)
        add_buf("t1c", "idx", idx_c, t)
        add_buf("t1c", "cg1", np.array([-1], "<i4"), t)
        add_buf("t1c", "pg1", np.array([-1], "<i4"), t)
        add_buf("t1c", "cg2", np.array([-1], "<i4"), t)
        add_buf("t1c", "pg2", np.array([-1], "<i4"), t)
        code.append("  %k1 = check.literal value(1) : index")
        code.append("  %k2 = check.literal value(2) : index")
        code.append(f"  kernel.launch @stridekv_mtp_prep_1(%p0, %scores, %idx, %gate) : ({t['p0']}, {t['scores']}, {t['idx']}, {t['gate']})")
        code.append(f"  kernel.launch @stridekv_mtp_cross_gate_1(%p1, %gate, %k1, %cg1, %pg1) : ({t['p1']}, {t['gate']}, index, {t['cg1']}, {t['pg1']})")
        code.append(f"  kernel.launch @stridekv_mtp_patch_1(%p1, %idx, %pg1, %k1) : ({t['p1']}, {t['idx']}, {t['pg1']}, index)")
        code.append(f"  kernel.launch @stridekv_mtp_cross_gate_1(%p2, %gate, %k2, %cg2, %pg2) : ({t['p2']}, {t['gate']}, index, {t['cg2']}, {t['pg2']})")
        code.append(f"  kernel.launch @stridekv_mtp_patch_1(%p2, %idx, %pg2, %k2) : ({t['p2']}, {t['idx']}, {t['pg2']}, index)")
        expect_buf("t1c", "cg1", np.array([0], "<i4"), t)
        expect_buf("t1c", "pg1", np.array([1], "<i4"), t)
        expect_buf("t1c", "cg2", np.array([1], "<i4"), t)
        expect_buf("t1c", "pg2", np.array([0], "<i4"), t)
        expect_buf("t1c", "idx", idx_want, t)
        code.extend(["  check.return", "}"])

        # Case 2: Tier 1 sparse p0=2048 -> prep moves 4 lowest victims to [2044..2047], Steps 1..4 patch 2049..2052
        cases.append("tier1_sparse_2048")
        t = {}
        code.append("check.case public @tier1_sparse_2048 {")
        scores_s, idx_s, lowest_s = make_scores_and_indices(1, [0], {0: 2048}, seed=702)
        # Compute exact expected post-prep+patch indices via our Python interpreter on the same inputs
        kv_ref = load_interpreter()
        code_ref = kv_ref["functions"](llm)
        idx_ref = idx_s.copy()
        kv_ref["run"](code_ref, "stridekv_mtp_prep_1", {
            "%pos": kv_ref["Buffer"](np.array([2048], "<i4").view("u1")),
            "%scores": kv_ref["Buffer"](scores_s.ravel().view("u1")),
            "%indices": kv_ref["Buffer"](idx_ref.ravel().view("u1")),
            "%gate": kv_ref["Buffer"](np.array([1], "<i4").view("u1")),
        })
        assert idx_ref[0, 2047] == lowest_s[0][0] and idx_ref[0, 2044] == lowest_s[0][3]
        for k in (1, 2, 3, 4):
            idx_ref[0, 2048 - k] = 2048 + k
        add_buf("t1s", "p0", np.array([2048], "<i4"), t)
        add_buf("t1s", "gate", np.array([1], "<i4"), t)
        add_buf("t1s", "scores", scores_s, t)
        add_buf("t1s", "idx", idx_s, t)
        add_buf("t1s", "cg", np.array([-1], "<i4"), t)
        add_buf("t1s", "pg", np.array([-1], "<i4"), t)
        code.append(f"  kernel.launch @stridekv_mtp_prep_1(%p0, %scores, %idx, %gate) : ({t['p0']}, {t['scores']}, {t['idx']}, {t['gate']})")
        for k in (1, 2, 3, 4):
            add_buf("t1s", f"pk{k}", np.array([2048 + k], "<i4"), t)
            code.append(f"  %k{k} = check.literal value({k}) : index")
            code.append(f"  kernel.launch @stridekv_mtp_cross_gate_1(%pk{k}, %gate, %k{k}, %cg, %pg) : ({t[f'pk{k}']}, {t['gate']}, index, {t['cg']}, {t['pg']})")
            code.append(f"  kernel.launch @stridekv_mtp_patch_1(%pk{k}, %idx, %pg, %k{k}) : ({t[f'pk{k}']}, {t['idx']}, {t['pg']}, index)")
        expect_buf("t1s", "cg", np.array([0], "<i4"), t)
        expect_buf("t1s", "pg", np.array([1], "<i4"), t)
        expect_buf("t1s", "idx", idx_ref, t)
        code.extend(["  check.return", "}"])

        (tmp / "cases.loom").write_text("\n\n".join(code) + "\n")
        res = subprocess.run(
            [tool, "cases.loom", "--device=amdgpu", "--target=amdgpu:gfx1151"],
            cwd=tmp, text=True, capture_output=True,
        )
        if res.returncode != 0:
            sys.exit(f"FAIL --gpu loom-test:\n{res.stdout}\n{res.stderr}")
        report = json.loads(res.stdout)
        assert report["sample_count"] == len(cases) and all(s["passed"] for s in report["samples"]), res.stdout
        print(f"OK: amdgpu:gfx1151 loom-test passed ({len(cases)} hardware check cases: {', '.join(cases)})")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=PROGRAM / "llm.loom")
    ap.add_argument("--gpu", action="store_true", help="also execute kernels on amdgpu:gfx1151 via loom-test")
    args = ap.parse_args()

    kv = load_interpreter()
    source = args.source.read_text()
    assert not re.search(r"@stridekv_(?:plan|post)_", source), "reverted target DSA reuse is present"
    test_tier1(kv, kv["functions"](source))
    if args.gpu:
        test_gpu(args.source)


if __name__ == "__main__":
    main()
