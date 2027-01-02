"""Verify the saved Agnes 20-pass measurements offline. No network calls or model needed."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median, mean

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "ag20dyl"
REV = "d6979a0233e94fa33d2d2cd33fc80beae5b5afc4"
MODEL = "Quat3rnion/agnes-3-1-pro"
GRAPH = "515ec76cb31ba3de19495cfd4cdd5bed7756dc4a3c6933bc431080d1c2533cfc"
DRAFT = "8c83febd7314c0f59fcd14e41743dbcb0a0632a8730d5b00214148571ba85bd3"
TOKENIZER = "4a93dd64296d49378fb60ce9119c6ef652bedded0be2dbb9ad332204f6d19e79"
WEIGHTS = dict(code=.30, reasoning=.20, prose=.15, json=.15, file_edit=.10, summarization=.10)
PHASES = ("decode", "prefill", "concurrency")


def insist(test, why):
    if not test:
        raise ValueError(why)


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def load(f):
    return json.loads(f.read_text(encoding="utf-8"))


def manifest(f):
    rows = [line.split("  ", 1) for line in f.read_text().splitlines()]
    files = {name: sha for sha, name in rows}
    insist(len(files) == len(rows) == 34, f"Runtime file count in {f.name}")
    return files


def check_build(folder, prefix="1-ast20dyl", slots=4):
    cfg = load(folder / (prefix + "-config.json"))
    h = load(folder / (prefix + "-health.json"))
    insist((cfg["revision"], cfg["graph"], cfg["tokenizer"]) == (REV, GRAPH, TOKENIZER), "Build fingerprint")
    insist((folder / (prefix + "-draft.sha256")).read_text().strip() == DRAFT, "Draft weights")
    ref = ROOT / "runtime.sha256"
    insist(digest(ref) == "136c1709d6f17ce4d82b777f8fb485ee458c9e88cfe313495eacfe1f279eb5f4", "Expected manifest")
    files = manifest(folder / (prefix + "-program.sha256"))
    insist(files == manifest(ref) and files["program/llm.loom"] == GRAPH, "Runtime files")
    insist((h["model"], h["status"], h["version"]["api"]) == (MODEL, "ok", "0.27.1"), "Model server")
    insist((h["slots"], h["context"], h["loom"]["draft_depth"]) == (slots, 131072, 7), "Runtime parameters")
    insist((h["loom"]["preset"], h["reasoning_effort_default"]) == ("chat", "high"), "Chat settings")
    return h


def check_restored(folder):
    h = load(folder / "restored.json")
    insist((h["status"], h["model"], h["slots"], h["loom"]["draft_depth"]) == ("ok", MODEL, 4, 3), "Normal service")


def times(phase, log, file):
    starts = [line.split() for line in log if line.startswith("BEGIN " + phase + " ")]
    ends = [line.split() for line in log if line.startswith("END " + phase + " ")]
    insist(len(starts) == len(ends) == 1, "Phase delimiters for " + phase)
    insist(ends[0][3] == digest(file), "Unmodified result for " + phase)
    return float(starts[0][2]), float(ends[0][2])


def memory(samples):
    used = [(r["vram_bytes"] + r["gtt_bytes"]) / 2**30 for r in samples]
    return dict(peak_gib=max(used), median_gib=median(used), samples=len(samples),
                clock_mean=mean(r["clock_mhz"] for r in samples),
                temp_max=max(r["temp_c"] for r in samples))


def check_phase(phase, start):
    launch = load(RUN / ("cmd-" + phase + ".json"))
    cmd = launch["cmd"]
    insist(launch["start"] == start, "Command start")
    insist("--quick" not in cmd and cmd[cmd.index("--passes") + 1] == "20", "20-pass CLI")
    insist("--" + phase in cmd and "program=" + REV in cmd and "drafter=Dyluhn-192efa0" in cmd, "Phase and revision")
    out = load(RUN / ("d6979a0-" + phase + ".json"))
    cfg, env = out["config"], out["env"]
    insist(out["betterbench_version"] == "26.12.2.2" and env["model"] == MODEL, "BetterBench and model")
    insist(env["notes"] == dict(program=REV, drafter="Dyluhn-192efa0", halogen="0.27.1", slots="4"), "Benchmark build notes")
    insist((cfg["runs_per_category"], cfg["warmup"], cfg["unique_nonce"]) == (20, 3, True), "Pass counts and nonces")
    insist((cfg["temperature"], cfg["top_p"], cfg["top_k"], cfg["seed"], cfg["greedy"]) == (.7, .95, 20, None, False), "Sampling")
    insist(cfg["weights"] == WEIGHTS and not cfg["run_cache"], "Weighting and phases")
    insist(cfg["concurrency_levels"] == [1, 2, 4] and cfg["concurrency_requests"] == 48, "Concurrency plan")
    insist(not cfg["concurrency_multiturn"], "Single-turn aggregate")
    for key, section in zip(PHASES, ("single_stream", "prefill", "concurrency")):
        insist(bool(out.get(section)) == (key == phase), "Unexpected phase")
    if phase != "prefill":
        insist(env["corpus_hash"] == "e332dceff176d033", "Corpus identity")
    return out


def score(d, n):
    series = d["single_stream"]
    insist(set(series) == set(WEIGHTS) | {"chat", "math"} and d["config"]["weights"] == WEIGHTS, "Categories")
    rows = []
    for cat, group in series.items():
        insist(len(group) == n, f"{cat} count")
        for r in group:
            insist(r["ok"] and not r["error"] and r["category"] == cat, "Request failure in " + cat)
            insist(r["ttft_ms"] > 0 and 0 <= r["cached_tokens"] <= r["prompt_tokens"], "Timing or cache")
            elapsed_ms = sum(r["update_gaps_ms"])
            observed = (r["completion_tokens"] - 1) * 1000 / elapsed_ms
            insist(math.isclose(observed, r["decode_tps"], rel_tol=1e-7), "Decoded token rate for " + r["prompt_id"])
        rows.append(dict(category=cat, weight=WEIGHTS.get(cat, 0), n=n,
                         decode=median(r["decode_tps"] for r in group),
                         ttft=median(r["ttft_ms"] for r in group),
                         capped=sum(r["finish_reason"] == "length" for r in group),
                         answer=sum(r["ttfa_ms"] is not None for r in group)))
    allrows = [r for recs in series.values() for r in recs]
    answers = [r["ttfa_ms"] for r in allrows if r["ttfa_ms"] is not None]
    def weighted(field):
        return sum(r["weight"] * r[field] for r in rows) / sum(r["weight"] for r in rows)
    return dict(rows=rows, n=len(allrows), decode=weighted("decode"), ttft=weighted("ttft"),
                tokens=sum(r["completion_tokens"] for r in allrows),
                cache_count=sum(r["cached_tokens"] > 0 for r in allrows),
                cache_per_request=sorted({r["cached_tokens"] for r in allrows}),
                capped=sum(r["capped"] for r in rows), answered=len(answers),
                in_reasoning=sum(r["truncated_in_reasoning"] for r in allrows),
                unknown=sum(r["reasoning_source"] == "unknown" for r in allrows),
                answer_ms=median(answers) if answers else None)


def prefill(d):
    cfg = d["config"]
    insist((cfg["prefill_runs"], cfg["prefill_warmup"], cfg["prefill_max_tokens"]) == (8, 2, 16), "Prefill plan")
    insist([s["target_depth"] for s in d["prefill"]] == [2000, 8000, 16000, 32000, 64000], "Prefill targets")
    rows = []
    for p in d["prefill"]:
        insist(not p.get("skipped"), "Skipped depth")
        cols = [p[k] for k in ("prompt_tokens", "cached_tokens", "ttft_ms", "pp_tps")]
        insist(all(len(c) == 8 for c in cols), "Incomplete prefill samples")
        fresh = []
        for tokens, hit, ms, pp in zip(*cols):
            insist(ms > 0 and 0 <= hit < tokens and math.isclose(pp, 1000 * tokens / ms, rel_tol=1e-6), "Prefill arithmetic")
            fresh.append(1000 * (tokens - hit) / ms)
        rows.append(dict(target=p["target_depth"], n=len(fresh), tokens=median(cols[0]), cached=median(cols[1]),
                         ttft=median(cols[2]), pp=median(cols[3]), fresh=median(fresh)))
    return rows


def concurrency(d):
    insist([s["level"] for s in d["concurrency"]] == [1, 2, 4], "Concurrency levels")
    rows = []
    for c in d["concurrency"]:
        insist(c["ok"] == c["requests"] == len(c["ttft_ms"]) == len(c["decode_tps"]) == 48, "Incomplete sweep")
        tps = c["aggregate_tps"]
        tokens = tps * c["wall_s"]
        insist(tps > 0 and abs(tokens - round(tokens)) < 1e-5, "Aggregate counts")
        rows.append(dict(level=c["level"], ok=c["ok"], wall_s=c["wall_s"], aggregate=tps, tokens=round(tokens),
                         ttft=median(c["ttft_ms"]), decode=median(c["decode_tps"]),
                         cache_count=sum(hit > 0 for hit in c["cached_tokens"])))
    return rows


def audit(partial=False):
    check_build(RUN)
    insist(digest(ROOT/"quick4.json") == "12e27d2da1487a7141966e664a903decbc8de160e08d1b29fca4963f5edff0a6",
           "Config file fingerprint")
    insist(load(ROOT/"quick4.json")=={"concurrency_levels":[1,2,4]}, "Config may only limit the slot sweep.")
    log = (RUN / "1-ast20dyl.jsonl").read_text(encoding="utf-8").splitlines()
    insist(any(line.startswith("Verified d6979a0,") for line in log), "Preflight verification")
    with (RUN / "1-ast20dyl-hw.csv").open(newline="") as f:
        hw = [{k: float(v) for k, v in x.items()} for x in csv.DictReader(f)]
    info = dict(program=REV, phases={}, gpu=memory(hw))
    prev = hw[0]["epoch_s"]
    for phase in PHASES:
        path = RUN / ("d6979a0-" + phase + ".json")
        if partial and not path.exists():
            break
        start, end = times(phase, log, path)
        insist(prev <= start < end, "Phase order")
        prev = end
        data = check_phase(phase, start)
        phase_hw = [x for x in hw if start <= x["epoch_s"] <= end]
        insist(len(phase_hw) >= 3 * (end-start), "Telemetry coverage")
        info["phases"][phase] = dict(begin=start, end=end, sha256=digest(path), gpu=memory(phase_hw))
        if phase == "decode":
            info["decode"] = score(data, 20)
        elif phase == "prefill":
            info["prefill"] = prefill(data)
        else:
            info["concurrency"] = concurrency(data)
    if not partial:
        check_restored(RUN)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Read completed phases during capture only.")
    args = parser.parse_args()
    print(json.dumps(audit(args.partial), indent=2))
