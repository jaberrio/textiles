"""Run sampled C16 on the archived request set and log clock samples."""
from pathlib import Path
import csv
import json
import re
import sys
import threading
import time

dest = Path(sys.argv[1]).resolve()
gpu = Path("/sys/class/drm/card1/device")
assert (gpu / "vendor").read_text().strip() == "0x1002"
assert (gpu / "device").read_text().strip() == "0x1586"

def bounds():
    return [int(v) for v in re.findall(r"(?m)^[01]:\s*(\d+)Mhz", (gpu / "pp_od_clk_voltage").read_text())]

def active(domain):
    match = re.search(r"(\d+)Mhz\s*\*", (gpu / f"pp_dpm_{domain}").read_text(), re.I)
    return int(match[1]) if match else None

def context():
    power = Path("/sys/class/firmware-attributes/asus-armoury/attributes")
    return dict(bounds=bounds(), fabric=active("fclk"), power={
        name: int((power / name / "current_value").read_text())
        for name in ("ppt_pl1_spl", "ppt_pl2_sppt", "ppt_pl3_fppt")
    })

def monitor(done, samples, errors):
    while not done.is_set():
        try:
            samples.append((time.time(), int((gpu / "gpu_busy_percent").read_text()),
                            active("sclk"), active("fclk")))
        except (OSError, ValueError) as error:
            errors.append(str(error))
        done.wait(.25)

from concurrent.futures import ThreadPoolExecutor
import asyncio,random
import matrix38 as m

def plan():
    """Recover the exact last C16 request list through the old benchmark's generator."""
    m.SPLIT="tail"
    corpus={cat:[m.replace(p,max_tokens=min(128,p.max_tokens)) for p in items[:2]]
            for cat,items in m.load_corpus().items()}
    flat=[p for g in corpus.values() for p in g]
    assert len(flat)==16
    nonce=m.nonce
    rng=random.Random(84314)
    for _ in range(64):
        nonce(rng)
    items=[]
    async def record(url,model,messages,**kw):
        items.append((url,model,messages,kw))
    old=m.runner.stream_chat
    m.runner.stream_chat=record
    try:
        cfg=m.Config(concurrency_levels=[16],concurrency_requests=16,seed=m.SEED,reasoning_effort="low")
        for p in flat:
            asyncio.run(m.runner._one(m.URL,m.MODEL,p,cfg,rng))
    finally:
        m.runner.stream_chat=old
    return items

def c16():
    assert __debug__ and sys.argv[2]=='c16'
    requests=plan()
    assert len(requests)==16
    print("BetterBench",m.__version__,m.CORPUS_VERSION,"seed",m.SEED,flush=True)
    old=json.loads((Path(__file__).resolve().parents[1]/"base2/c16.json").read_text())
    assert [z['temperature'] for z in old]==[.7,0.,.7]
    seen=[]
    for label,temperature in [('warmup',.7),('sample1',.7),('sample2',.7),('sample3',.7),('greedy',0.)]:
        def send(args):
            url,model,messages,kw=args
            _,box,_,_=m.call(url,model,messages,**dict(kw,temperature=temperature))
            return box
        ts=time.time()
        start=time.monotonic()
        with ThreadPoolExecutor(16) as pool:
            rows=list(pool.map(send,requests))
        elapsed=time.monotonic()-start
        tokens=sum(x['tokens'] for x in rows)
        aggregate=tokens/elapsed
        result=dict(phase=label,temperature=temperature,utc_unix_s=ts,elapsed_s=elapsed,
                    generated=tokens,aggregate=aggregate,requests=rows)
        seen.append(result)
        m.save(dest/"c16.json",seen)
        print(label,temperature,round(aggregate,3),"t/s",tokens,"tokens",flush=True)
        expected=old[1 if temperature==0. else 0]['requests']
        assert [(r['id'],r['request'],r['n']) for r in rows]==[(r['id'],r['request'],r['n']) for r in expected]
        assert all(r['ok'] and r['tokens']>0 and r['cached']==0 and r['finish'] for r in rows)
        assert bounds()==[2400,2400]
        assert active('fclk')==2000

before = context()
assert before["bounds"] == [2400, 2400], before
samples, errors = [], []
done = threading.Event()
worker = threading.Thread(target=monitor, args=(done, samples, errors), daemon=True)
worker.start()
try:
    assert before["fabric"]==2000 and list(before["power"].values())==[70,75,80]
    m.client._Timeline.add=m.add
    c16()
finally:
    m.client._Timeline.add=m.raw_add
    done.set()
    worker.join()
    with (dest / "clocks.csv").open("w", newline="") as output:
        rows = csv.writer(output)
        rows.writerow(["utc_unix_s", "busy_pct", "gpu_mhz", "fabric_mhz"])
        rows.writerows(samples)
    after = context()
    active_samples = [(g, f) for _, busy, g, f in samples if busy >= 80]
    clock = dict(before=before, after=after, active_count=len(active_samples),
                 active_gpu_values=sorted({g for g, _ in active_samples if g is not None}),
                 active_fabric_values=sorted({f for _, f in active_samples if f is not None}),
                 active_missing=sum(g is None or f is None for g, f in active_samples),
                 samples=len(samples), errors=errors)
    (dest / "clock-summary.json").write_text(json.dumps(clock, indent=2)+"\n")
    print("Clock samples", clock, flush=True)
assert after["bounds"] == [2400, 2400], after
assert after==before and not errors and len(samples)>0
assert all(g==2400 and f==2000 for _,busy,g,f in samples if busy>=80)
