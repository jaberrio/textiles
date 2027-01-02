"""Offline correctness checks and long-context measurements alongside BetterBench."""
import csv
import hashlib
import json
from math import isclose
from statistics import median

from audit import ROOT, DRAFT, TOKENIZER, check_build, check_restored, digest, load, insist, memory

EXTRA = ROOT / "ag20reviewdyl"


def records(folder, index=1):
    lines = (folder / f"{index}-ast20dyl.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(x) for x in lines if x.startswith("{")]
    for r in rows:
        if "reply" in r:
            insist(hashlib.sha256(r["reply"].encode()).hexdigest() == r["reply_sha"], "Reply hash")
    d = {r["case"]:r for r in rows}
    insist(len(rows) == len(d), "Duplicate case")
    return d


def hw(index):
    with (EXTRA/f"{index}-ast20dyl-hw.csv").open() as f:
        return memory([{k:float(v) for k,v in x.items()} for x in csv.DictReader(f)])


def matches(current, old, names, reply_key="reply_sha"):
    mismatches = []
    for name in names:
        a, b = current[name], old[name]
        insist(a["prompt_sha"] == b["prompt_sha"] and a["tokens"] == b["tokens"], "Input identity " + name)
        if a[reply_key] != b["reply_sha"]:
            mismatches.append(name)
    return mismatches


def preflight():
    f = ROOT / "previous-checks.json"
    insist(digest(f) == "dd23d710339fa00ebbc65954c94f0bdb910f168d90ee73ef3d0040fdd091f5a4", "Previous checks changed")
    old = load(f)
    insist(old["48b132f"]["draft"] == DRAFT and all(r["tokenizer"] == TOKENIZER for r in old.values()), "Reference identity")
    for folder, slots in [("ag20testtwo", 2), ("ag20testfour", 4)]:
        path = ROOT / folder
        check_build(path, slots=slots)
        check_restored(path)
        cases = records(path)
        insist(len(cases) == (2 if slots == 2 else 13), "Live fixture count")
        insist(all(r["ok"] for name,r in cases.items() if name != "cold-32768"), "Live sanity")
        for i in range(slots):
            r = cases[f"slot-{i}"]
            insist(r["expected"] in r["reply"], "Output routed to wrong slot")
    for k in ("repeat","append8k","append2k"):
        insist(cases[k]["hit"] and cases[k]["cached"] > 0, k)
    existing = cases["cold-32768"]
    insist(existing["tokens"]==32768 and existing["cached"] == 0, "Exact 32K query")
    insist(not matches({"depth-32768-0":existing},old["25c7cc6-depth"]["rows"],["depth-32768-0"],"hash"), "32K control")
    return old


def compare_checks(old):
    raw = records(EXTRA)
    previous = old["48b132f"]
    insist(len(raw) == 16 and set(raw) == set(previous["rows"]), "Ordinary checks")
    for name,r in raw.items():
        insist(r["cached"] == 0 and r["engine_tokens"] == r["tokens"], f"Cold input {name}")
        insist(isclose(r["prefill_tps"], r["tokens"]/r["engine_seconds"]), "Engine timing")
        if name not in ["greedy", "sample", "needle:208"]:
            insist(r["reply"].strip() == "ack", "Fixed acknowledgement")
    facts = [str(k) in raw["greedy"]["reply"] for k in (701,644,1345)]
    needle = "OCEAN-4267" in raw["needle:208"]["reply"]
    insist(needle and all(facts), "Retrieval or arithmetic failure")
    lines = ["""# Agnes · focused review checks

These checks used the same local `d6979a0` graph and Dyluhn weights as the 20-pass run. Each group had its own server. The comparisons use [archived prompt and output hashes](previous-checks.json). No reference model was launched.

## Ordinary output

| Archived reference | Greedy text hashes equal | Seeded sample equal | Greedy differences |
|---|---:|---:|---|"""]
    names = [name for name in raw if name != "sample"]
    for rev, note in [("48b132f","earlier Dyluhn"),("25c7cc6","earlier default"),("869f4f8","archived stock")]:
        before = old[rev]["rows"]
        changed = matches(raw, before, names)
        same = not matches(raw, before, ["sample"])
        lines.append(f"| `{rev}` {note} | {15-len(changed)}/15 | {'Yes' if same else 'No'} | {', '.join(changed) if changed else 'None'} |")
    lines.extend(["", f"The arithmetic response included 701, 644 and 1,345. The retrieval test found `OCEAN-4267` at {raw['needle:208']['tokens']:,} tokens. The other 13 greedy prompts asked for a short acknowledgement. This checks text hashes, not token-level distributions or general instruction-following quality. The seeded sample used temperature 0.65, top-p 0.93, top-k 25 and seed 7123. Reasoning was disabled for these probes.",
        "", "## Cold prefill on fixed prompts", "",
        "These are engine counters on fresh prompts. Each row uses the same inputs as the earlier Dyluhn check. There were three lengths per row except at 64K. Both sides used the same draft weights. They ran in separate sessions, so changes are descriptive.",
        "", "| Actual tokens | N | Archived `48b132f` t/s | Local `d6979a0` t/s | Median change | Old range t/s | New range t/s | Local TTFT (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"])
    passed = []
    for bucket in ("2k", "8k", "16k", "32k", "64k"):
        keys = [k for k in raw if k.split(":")[0] == bucket]
        insist(len(keys) == (1 if bucket == "64k" else 3), bucket)
        sizes = [raw[k]["tokens"] for k in keys]
        a = [previous["rows"][k]["tokens"]/previous["rows"][k]["engine_seconds"] for k in keys]
        b = [raw[k]["prefill_tps"] for k in keys]
        label = f"{min(sizes):,}–{max(sizes):,}" if len(keys)>1 else f"{sizes[0]:,}"
        spread = f"{min(b):,.1f}–{max(b):,.1f}" if len(keys)>1 else "—"
        before = f"{min(a):,.1f}–{max(a):,.1f}" if len(keys)>1 else "—"
        if len(keys)>1 and min(b)>max(a):
            passed.append(bucket.upper())
        ttft = median(raw[k]["ttft"] for k in keys)
        change = f"{100*(median(b)/median(a)-1):+.1f}%" if len(keys)>1 else "—"
        lines.append(f"| {label} | {len(keys)} | {median(a):,.1f} | {median(b):,.1f} | {change} | {before} | {spread} | {ttft:.2f} |")
    insist(passed == ["2K","8K","16K"],"Check the prefill range interpretation")
    lines += ["", "Each local result at 2K, 8K and 16K exceeded the highest archived rate at its size. The 32K ranges overlap. There is only one 64K measurement on each build. Neither longer length establishes a speedup. The TTFT column measures wall time until the first visible answer text, with reasoning off."]
    peak = hw(1)["peak_gib"]
    group = [r for name,r in raw.items() if name.split(':')[0] == '32k']
    count = sum(r['tokens'] for r in group)
    seconds = sum(r['engine_seconds'] for r in group)
    lines += ["", f"**Local package metadata** uses pooled time for cold 32K prefill. The three prompts total {count:,} tokens over {seconds:.3f} seconds, or **{count/seconds:,.1f} t/s**. The table reports the median of the three individual rates.",
              "", f"Device-wide VRAM plus GTT on the same sequence peaked at {previous['peak_gib']:.2f} GiB in the archive and {peak:.2f} GiB on this patch. These are sampled device readings. The engine tracks its internal allocation pool separately.", "", "[Fixed-input results](ag20reviewdyl/1-ast20dyl.jsonl) · [Telemetry](ag20reviewdyl/1-ast20dyl-hw.csv)"]
    return lines


def depth(old):
    rows = records(EXTRA,2)
    insist(len(rows)==6,"Depth trials")
    lines = ["""## Steady single-stream decode at depth

Three different arithmetic prompts per depth, greedy, reasoning disabled, up to 96 generated tokens. The rate counts tokens after the first, divided by elapsed time from the first visible update to the last. TTFT includes any first-use overhead and appears separately.

| Prompt tokens | N | Cached tokens | Median TTFT (s) | Median decode t/s | Range t/s | Output tokens |
|---|---:|---|---:|---:|---|---|"""]
    for n in (32768,130944):
        group = [rows[f"depth-{n}-{i}"] for i in range(3)]
        for r in group:
            insist(r["tokens"] == n and 4 <= r["n"] <= 96, "Depth count")
            insist(isclose(r["decode"], (r["n"]-1)/(r["last"]-r["first"])), "Steady decode timing")
        ttft = median(r["ttft"] for r in group)
        rates = [r["decode"] for r in group]
        gen = ", ".join(str(r["n"]) for r in group)
        hits = ", ".join(str(r["cached"]) for r in group)
        lines.append(f"| {n:,} | 3 | {hits} | {ttft:.2f} | {median(rates):.2f} | {min(rates):.2f}–{max(rates):.2f} | {gen} |")
    lines.append("")
    for label, note in (("25c7cc6-depth", "the earlier default drafter"),("869f4f8-depth", "archived stock")):
        changed = matches(rows,old[label]["rows"],rows,"hash")
        lines.append(f"Against {note}, {6-len(changed)}/6 output hashes matched at depth.")
    first = records(ROOT/"ag20testfour")["cold-32768"]
    again = rows["depth-32768-0"]
    insist(first["prompt_sha"] == again["prompt_sha"] and first["cached"] == again["cached"] == 0, "32K repeat")
    insist(again["hash"] == old["869f4f8-depth"]["rows"]["depth-32768-0"]["reply_sha"], "32K historical comparison")
    insist(first["hash"] != again["hash"], "Check the repeated-prompt finding")
    lines += ["", "**Repeated input at 32,768 tokens.** The same uncached prompt ran twice on the same Dyluhn graph, with temperature zero, the same seed, and a 96-token cap. One run followed the functional checks. The other was the first request on a fresh server. Their responses differed.",
              "", "| Local request order | Generated tokens | Text SHA-256 prefix | Identical archived output |",
              "|---|---:|---|---|",
              f"| [After the slot and cache checks](ag20testfour/1-ast20dyl.jsonl) | {first['n']} | `{first['hash'][:12]}` | `25c7cc6` |",
              f"| [First on a new server](ag20reviewdyl/2-ast20dyl.jsonl) | {again['n']} | `{again['hash'][:12]}` | `869f4f8` |",
              "", "The repeat rules out a bit-exact serving claim. These two runs do not identify the cause or isolate an effect of the patch. The probes saved hashes and short excerpts, so they cannot establish the semantic quality of the complete responses."]
    lines += ["", f"Peak device allocation was {hw(2)['peak_gib']:.2f} GiB. The 130,944-token prompt leaves 128 positions in the 131,072-token context.", "", "[Deep-context results](ag20reviewdyl/2-ast20dyl.jsonl) · [Telemetry](ag20reviewdyl/2-ast20dyl-hw.csv)"]
    return lines


def check_disk():
    a, b = records(EXTRA,3), records(EXTRA,4)
    insist(set(a)=={"cold","ram"} and set(b)=={"disk"}, "Replay cases")
    cold, ram, disk = a["cold"],a["ram"],b["disk"]
    tests = [cold,ram,disk]
    insist(len({r["prompt_sha"] for r in tests}) == 1 and len({r["reply_sha"] for r in tests}) == 1, "Cache identity")
    insist(all(r["ok"] and r["reply"].strip()=="SKY-9407" for r in tests), "Cached outputs")
    insist(not cold["cached"] and ram["cached"] > 0 and disk["cached"] > 0, "Cache reuse")
    insist(cold["after"]["persisted"] > 0 and disk["after"]["hits"] > disk["before"]["hits"], "Disk hit")
    insist(disk["after"]["restored_bytes"] > 0 and disk["after"]["restore_failed"]==0, "Disk restoration")
    return ["## Prefix reuse across restart","",
        f"Cold, RAM and disk replay returned exactly `SKY-9407` for the same {cold['tokens']:,}-token prompt. They reused {cold['cached']:,}, {ram['cached']:,} and {disk['cached']:,} tokens, respectively. After a new process started, the disk hit restored {disk['after']['restored_bytes']/2**20:,.1f} MiB in {disk['after']['restore_ms_total']:.1f} ms with zero restoration failures. Only this synthetic case was checked. The temporary cache was isolated from normal serving.", "",
        "[First process](ag20reviewdyl/3-ast20dyl.jsonl) · [After restart](ag20reviewdyl/4-ast20dyl.jsonl)"]


def main():
    old=preflight()
    for num in range(1,5):
        check_build(EXTRA, f"{num}-ast20dyl")
    check_restored(EXTRA)
    text = "\n\n".join("\n".join(lines) for lines in (compare_checks(old),depth(old),check_disk()))
    (ROOT/"PROBES.md").write_bytes((text+"\n").encode())
    print(text)


if __name__=="__main__":
    main()
