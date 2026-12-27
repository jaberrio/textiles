"""Verify the two measured programs, inputs, clocks and published throughput.
Run with unoptimized Python 3.10+ from any directory. No model or GPU required.
"""
from pathlib import Path
from statistics import median
import csv
import json
import math
import runpy

P = Path(__file__).resolve().parent
R = P.parent
score = runpy.run_path(str(R / "summarize-pr38.py"))["score"]
graphs = {
    "base": "ba941c641cca0834f1057f22b7a9a48dfe92d375b344e81bcdeeb3644d4dd1e7",
    "head": "3729e2dbc89681ed70163e333702f89c289ee00333f8c73fedbefa3a3632c622",
}
arms = {"base": ["c16abA", "c16baA"], "head": ["c16abB", "c16baB"]}


def read(path):
    return json.loads(path.read_bytes())


def check_run(d, side):
    graph = (d / "graph.sha").read_text().strip()
    assert graph == graphs[side] == (R / (side+"2") / "graph.sha").read_text().strip()
    assert (d / "placement").read_text().strip() == "0-7,16-23"
    health = read(d / "health.json")
    assert health == read(P / "base20fixed" / "health.json")
    assert health["status"] == "ok" and health["slots"] == 16 and health["engine"]
    assert health["mode"] == "native" and health["version"]["api"] == "0.24.2"
    clock = read(d / "clock-summary.json")
    assert not clock["errors"]
    assert clock["before"] == clock["after"] == {
        "bounds": [2400, 2400], "fabric": 2000,
        "power": {"ppt_pl1_spl": 70, "ppt_pl2_sppt": 75, "ppt_pl3_fppt": 80}}
    with (d / "clocks.csv").open(newline="") as f:
        samples = list(csv.DictReader(f))
    assert len(samples) == clock["samples"] > 0
    assert sum(int(r["busy_pct"]) >= 80 for r in samples) == clock["active_count"] > 0
    assert all((r["gpu_mhz"], r["fabric_mhz"]) == ("2400", "2000") for r in samples)
    return len(samples)


def cases(rows):
    assert len(rows) == 16
    assert all(row["ok"] and row["tokens"] > 0 and not row["cached"] and row["finish"] for row in rows)
    return [(row["id"], row["request"], row["n"]) for row in rows]


def summarize(values):
    return {"values": values, "median": median(values), "range": [min(values), max(values)]}


def main():
    if not __debug__:
        raise ValueError("Checks require assertions")
    single = score(P / "base20fixed", P / "head20fixed")
    assert single["hashes_total"] == single["hashes_equal"] == 184
    assert single["decode_pairs"] == 160
    assert [round(x, 2) for x in single["weighted"]] == [114.04, 115.27, 1.08]
    single["clock_samples"] = {side: check_run(P/(side+"20fixed"), side) for side in arms}
    old = read(R / "base2" / "c16.json")
    results = {}
    times = {}
    for side, tags in arms.items():
        samples, greedy, warmup = [], [], []
        count = {}
        for tag in tags:
            run = P / tag
            count[tag] = check_run(run, side)
            batches = read(run / "c16.json")
            assert [r["phase"] for r in batches] == ["warmup", "sample1", "sample2", "sample3", "greedy"]
            times[tag] = batches[0]["utc_unix_s"]
            for b in batches:
                phase, rows = b["phase"], b["requests"]
                assert b["temperature"] == (0. if phase == "greedy" else .7)
                assert cases(rows) == cases(old[int(phase == "greedy")]["requests"])
                assert sum(r["tokens"] for r in rows) == b["generated"] and b["elapsed_s"] > 0
                rate = b["generated"] / b["elapsed_s"]
                assert math.isclose(rate, b["aggregate"], rel_tol=1e-12)
                (greedy if phase == "greedy" else warmup if phase == "warmup" else samples).append(rate)
        assert len(samples) == 6
        results[side] = dict(sampled=summarize(samples), warmup=warmup, greedy=greedy, clock_samples=count)
    order = sorted(times, key=times.get)
    assert order == ["c16abA", "c16abB", "c16baB", "c16baA"]
    a, b = [results[x]["sampled"] for x in ("base", "head")]
    overlap = max(a["range"][0], b["range"][0]) <= min(a["range"][1], b["range"][1])
    delta = 100*(b["median"]/a["median"]-1)
    verdict = "noise" if overlap else "faster" if delta > 0 else "slower"
    results.update(order=order, median_delta_pct=delta, ranges_overlap=overlap, verdict=verdict)
    earlier = score(R / "base2", R / "head2")["prefill"]
    assert round(earlier["median"][1], 2) == 2197.64
    data = dict(single=single, c16=results, earlier_prefill=earlier)
    (P/"summary.json").write_text(json.dumps(data, indent=2)+"\n")
    print("Single stream", single["weighted"])
    print("C16", a, b, delta, verdict)
    print("Earlier cold 32K", earlier["median"])


if __name__ == "__main__":
    main()
