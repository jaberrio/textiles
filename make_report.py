"""Cross-check the offline audit against the pinned BetterBench library and write local reports."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from itertools import chain, combinations, product
from math import isclose
from statistics import mean, median
import sys

from audit import ROOT, RUN, REV, audit, digest, insist, load, score

lib = ROOT.parents[1] / "PR" / "lib"
if (lib / "betterbench").is_dir():
    sys.path.insert(0, str(lib))
from betterbench import __version__
from betterbench import report as bb

insist(__version__ == "26.12.2.2", "Expected BetterBench 26.12.2.2")
OLD = ROOT / "48b132f-quick-decode.json"


def text(filename, data):
    (ROOT / filename).write_bytes((data.strip()+"\n").encode("utf-8"))


def table(filename, records):
    with (ROOT / filename).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def equal(x, y):
    insist(isclose(x, y, rel_tol=1e-9), f"Scoring mismatch {x} vs {y}")


def history(new):
    insist(digest(OLD) == "c0bdea73d166f1383c04942d205340b7692dd05652824b5ec0d818ee99d81b6b", "Archived quick fingerprint")
    old = load(OLD)
    insist(old["env"]["corpus_hash"] == new["env"]["corpus_hash"], "Corpus changed")
    insist(old["env"]["notes"]["program"] == "48b132f", "Previous build")
    insist(old["env"]["notes"]["drafter"] == new["env"]["notes"]["drafter"], "Draft revision")
    for k in ("temperature", "top_p", "top_k", "seed", "greedy", "weights", "unique_nonce"):
        insist(old["config"][k] == new["config"][k], k)
    for cat, recs in old["single_stream"].items():
        insist([r["prompt_id"] for r in recs] == [r["prompt_id"] for r in new["single_stream"][cat][:5]], cat)
    result = score(old, 5)
    equal(result["decode"], bb.combined_score(old)["decode"])
    return result


def quick_mix(new):
    """Average over all possible five-record selections with the original quick prompt counts."""
    old = load(OLD)
    expected = 0.0
    for cat, weight in new["config"]["weights"].items():
        values = defaultdict(list)
        for r in new["single_stream"][cat]:
            values[r["prompt_id"]].append(r["decode_tps"])
        counts = Counter(r["prompt_id"] for r in old["single_stream"][cat])
        choices = [combinations(values[key], n) for key, n in counts.items()]
        expected += weight * mean(median(chain.from_iterable(group)) for group in product(*choices))
    return expected


def native(phase, info):
    result = load(RUN / f"d6979a0-{phase}.json")
    if phase == "decode":
        rows, totals = bb.single_rows(result), bb.combined_score(result)
        equal(totals["decode"], info["decode"]["decode"])
        equal(totals["ttft_p50"], info["decode"]["ttft"])
        for a, b in zip(info["decode"]["rows"], rows):
            equal(a["decode"], b["decode_med"])
            equal(a["ttft"], b["ttft_p50"])
        info["decode"]["update_p99"] = totals["update_p99"]
    if phase == "prefill":
        for a, b in zip(info["prefill"], bb.prefill_rows(result)):
            equal(a["pp"], b["pp_med"])
            equal(a["ttft"], b["ttft_p50"])
            equal(a["tokens"], b["prompt_tokens_med"])
    if phase == "concurrency":
        for a, b in zip(info["concurrency"], bb.concurrency_rows(result)):
            equal(a["aggregate"], b["aggregate_tps"])
            equal(a["ttft"], b["ttft_p50"])
            equal(a["decode"], b["decode_med"])
    text(phase + "-native.md", bb.render_markdown(result))
    return result


def describe_decode(summary, new):
    old = history(new)
    past = {r["category"]: r for r in old["rows"]}
    rows = bb.single_rows(new)
    calculations = []
    for r, item in zip(summary["rows"], rows):
        cat = r["category"]
        data = new["single_stream"][cat]
        calculations.append(dict(**r, iqr=item["decode_iqr"], update_p99=item["update_p99"],
            old_quick=past[cat]["decode"], prompt_ids=len(set(x["prompt_id"] for x in data))))
    table("decode.csv", calculations)
    lines = ["""## Single-stream decode

Each category has three warmups followed by 20 measured requests. BetterBench weights the **category medians**. Chat and math still run with zero weight. Rates count reasoning and answer tokens after the first token.

| Category | Weight | Median t/s | IQR t/s | Median TTFT (ms) | Answer started | Hit token cap |
|---|---:|---:|---:|---:|---:|---:|"""]
    for r in calculations:
        lines.append(f"| {r['category']} | {r['weight']:.0%} | {r['decode']:.2f} | {r['iqr']:.2f} | {r['ttft']:.1f} | {r['answer']}/20 | {r['capped']}/20 |")
    lines += [f"| **Weighted** | **100%** | **{summary['decode']:.2f}** | | **{summary['ttft']:.1f}** | | |",
              "", f"BetterBench recorded {summary['tokens']:,} completion tokens. The weighted p99 gap between streamed updates was {summary['update_p99']:.1f} ms. One update can contain several tokens.",
              "", f"**Time to answer.** {summary['answered']}/160 requests reached answer text, with a median of {summary['answer_ms']/1000:.2f} s among those that did. {summary['capped']}/160 reached BetterBench’s per-prompt output limit. {summary['in_reasoning']} ran out of tokens during reasoning and {summary['capped']-summary['in_reasoning']} more hit the cap after starting an answer. A successful server response does not imply a complete or correct answer.",
              "", f"**Cache.** {summary['cache_count']}/160 requests reported prefix reuse. The server reported {', '.join(map(str,summary['cache_per_request']))} cached tokens per request despite fresh nonces.",
              "", "### Why the earlier quick score is a reference only", ""]
    cuts = []
    for offset in range(0, 20, 5):
        subset = dict(new, single_stream={k:v[offset:offset+5] for k,v in new["single_stream"].items()})
        cuts.append(bb.combined_score(subset)["decode"])
    lines.append(f"The earlier [five-pass Dyluhn run](48b132f-quick-decode.json) on `48b132f` scored **{old['decode']:.2f} t/s**. The new run used the same corpus, model and draft revision. The first five prompt IDs match within each category. The builds, nonces, number of warmups and unseeded samples differ. No paired speedup or regression can be inferred.")
    lines.extend(["", "| Category | Quick `48b132f` t/s | 20 passes `d6979a0` t/s | Contribution to gap (t/s) |",
                  "|---|---:|---:|---:|"])
    for row in calculations:
        if row["weight"]:
            gap = row["weight"] * (row["decode"]-row["old_quick"])
            lines.append(f"| {row['category']} | {row['old_quick']:.2f} | {row['decode']:.2f} | {gap:+.2f} |")
    lines.append(f"| **Weighted** | **{old['decode']:.2f}** | **{summary['decode']:.2f}** | **{summary['decode']-old['decode']:+.2f}** |")
    lines += ["", f"**Prompt mix sensitivity.** The quick test repeats the first code and reasoning prompts twice in five trials. In the 20-pass test, each appears five times in 20. Using only the new data, I enumerated every five-request subset with the old per-category prompt counts, without replacement. The weighted average of those subset medians is **{quick_mix(new):.2f} t/s**. That indicates how the shorter test can move the score on the same build. This calculation cannot isolate the effect of the code changes."]
    lines += ["", "For scale, cutting this one 20-pass run into four consecutive five-pass groups produces " + ", ".join(f"{x:.2f}" for x in cuts) + " t/s. These are slices of the same measurements with different prompt mixes, not new benchmarks or confidence intervals.",
              "", "[Native decode report](decode-native.md) · [Category data](decode.csv) · [Raw results](ag20dyl/d6979a0-decode.json)"]
    return "\n".join(lines)


def describe_prefill(rows):
    table("prefill.csv", rows)
    lines = ["""## Prompt processing

Two warmups and eight measured prompts per depth. The target is an approximate prompt size. The model tokenizer determines the actual length. BetterBench divides all prompt tokens by time to first token (TTFT). The last column subtracts cached tokens first, then takes the median of the eight rates. Both include request overhead.

| Target | Median prompt tokens | Median cached | TTFT (s) | BetterBench t/s | Fresh tokens / TTFT (t/s) |
|---|---:|---:|---:|---:|---:|"""]
    for r in rows:
        tokens = f"{r['tokens']:,.1f}".removesuffix(".0")
        lines.append(f"| {r['target']//1000}K | {tokens} | {r['cached']:,.0f} | {r['ttft']/1000:.3f} | {r['pp']:,.1f} | {r['fresh']:,.1f} |")
    lines += ["", "These lengths and timing boundaries differ from the fixed, cold engine probes. A 32K target should not be read as an exact 32,768-token measurement.",
              "", "[Native prefill report](prefill-native.md) · [Prefill data](prefill.csv) · [Raw results](ag20dyl/d6979a0-prefill.json)"]
    return "\n".join(lines)


def describe_concurrency(rows):
    table("concurrency.csv", rows)
    lines = ["""## Aggregate throughput

Each level runs a separate group of 48 requests. Aggregate counts all generated tokens divided by group wall time, including prefill. The per-stream column is the median decode rate. The aggregate C1 row and the weighted single-stream score use different prompt mixes and different timing boundaries.

| Streams | Successes | Aggregate t/s | Per-stream t/s | Median TTFT (ms) | Elapsed (s) |
|---|---:|---:|---:|---:|---:|"""]
    for r in rows:
        lines.append(f"| {r['level']} | {r['ok']}/48 | {r['aggregate']:.2f} | {r['decode']:.2f} | {r['ttft']:.1f} | {r['wall_s']:.1f} |")
    change = (rows[-1]["aggregate"]/rows[0]["aggregate"]-1)*100
    lines += ["", f"Four streams increased aggregate throughput by {change:.1f}% over C1. The median per-stream rate fell from {rows[0]['decode']:.2f} to {rows[-1]['decode']:.2f} t/s. All {sum(r['cache_count'] for r in rows)} requests reported some prefix reuse. These totals include the entire group wall time. The short, synchronized decode-only probes in the older draft used a different timing window."]
    lines += ["", "[Native concurrency report](concurrency-native.md) · [Concurrency data](concurrency.csv) · [Raw results](ag20dyl/d6979a0-concurrency.json)"]
    return "\n".join(lines)


def render(partial=False):
    info = audit(partial)
    data = {k:native(k, info) for k in info["phases"]}
    d = info["decode"]
    phase_text = ", ".join(data)
    status = ("Interim results for " + phase_text) if partial else "Complete BetterBench run"
    status += f" on `{REV[:7]}`, a local extension of [draft #73](https://github.com/peonist-ai/textiles/pull/73) at `fd56bfc`. Main was excluded."
    summary = f"**{d['decode']:.2f} t/s weighted single-stream decode** with {d['ttft']:.1f} ms weighted time to first token."
    if "concurrency" in info:
        summary += f" Four streams delivered **{info['concurrency'][-1]['aggregate']:.2f} t/s aggregate**."
    summary += f" Peak device allocation across the recorded benchmark was **{info['gpu']['peak_gib']:.2f} GiB**."
    body = ["# Agnes 3.1 Pro · Dyluhn with seven proposals", status, summary,
            "ZFlow, Ryzen AI Max+ 395, Radeon 8060S, 128 GB unified memory. Halogen 0.27.1 in native chat mode, four slots and 131,072 context. [BetterBench 26.12.2.2](https://github.com/GGZ14/BetterBench/tree/fee1c8078f8c6ce1a90ad02a68e666a219a40a2f) ran with `--passes 20` in separate phases on the same server. Decode used high reasoning by default, temperature 0.7, top-p 0.95 and top-k 20. The prefill phase used temperature zero.",
            "[Code review and fix](REVIEW.md) · [Complete local patch](agnes-73-final.patch) · [Offline audit](audit.py)",
            describe_decode(d, data["decode"])]
    if "prefill" in info:
        body.append(describe_prefill(info["prefill"]))
    if "concurrency" in info:
        body.append(describe_concurrency(info["concurrency"]))
    gpu = ["""## GPU usage

| Phase | Minutes | Peak VRAM + GTT (GiB) | Mean GPU clock (MHz) | Peak GPU sensor (°C) |
|---|---:|---:|---:|---:|"""]
    for name, stage in info["phases"].items():
        g = stage["gpu"]
        gpu.append(f"| {name} | {(stage['end']-stage['begin'])/60:.1f} | {g['peak_gib']:.2f} | {g['clock_mean']:.0f} | {g['temp_max']:.0f} |")
    gpu += ["", "Samples are device-wide VRAM plus GTT every 250 ms while the client was running. A phase can retain allocations from a previous phase. These counters include other device allocations and can miss short spikes. Halogen’s own allocation pool uses different accounting.",
            "", "[Device samples](ag20dyl/1-ast20dyl-hw.csv) · [Phase times and fingerprints](ag20dyl/1-ast20dyl.jsonl) · [Runtime file hashes](runtime.sha256)"]
    if not partial and (ROOT/"gpu-allocation.png").exists():
        gpu += ["", "![Device allocation over time and by workload](gpu-allocation.png)",
                "", "[Allocation by workload](gpu-windows.csv) · [Access times used for group boundaries](request-timestamps.txt)"]
    body.append("\n".join(gpu))
    if (ROOT/"PROBES.md").exists():
        body.insert(4, "[Cold prefill, output checks, 32K and near-128K decode and disk cache replay](PROBES.md)")
    if not partial:
        body.append("## Verification\n\nAll 160 decode requests, 40 prefill measurements and 144 concurrency requests returned results. The test runner verified the 34 runtime files, tokenizer and Dyluhn weights before the run. The phase SHA-256 digests match the captured files. The weighted score agrees with an independent reconstruction from stream gaps. The normal four-slot, three-proposal service returned healthy after the run.")
    text("RESULTS.md", "\n\n".join(body))
    text("totals.json", json.dumps(info, indent=2))
    print(status + " " + summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    render(parser.parse_args().partial)
