"""Re-run the changed PR38 measurements against merged #33."""
from pathlib import Path
from types import SimpleNamespace
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
import asyncio, json, random, sys, time
import matrix38 as m

dest=Path(sys.argv[1])
mode=sys.argv[2]
home=Path(__file__).resolve().parents[1]
if mode in ("merge","quick"):
    f=home/("ov38/mergepair.py" if mode=="merge" else "dflash_paired_verification.py")
    scope={"__file__":str(f),"__name__":"r38_measure"}
    exec(compile(f.read_bytes(),str(f),"exec"),scope)
    scope["run"](m.URL,dest/"decode")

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
    requests=plan()
    assert len(requests)==16
    summary=[]
    for rep in range(3):
        temperature=.7 if rep!=1 else 0.
        def send(args):
            url,model,messages,kw=args
            kw=dict(kw,temperature=temperature)
            _,box,_,_=m.call(url,model,messages,**kw)
            return box
        start=time.monotonic()
        with ThreadPoolExecutor(16) as pool:
            rows=list(pool.map(send,requests))
        elapsed=time.monotonic()-start
        assert all(x["ok"] for x in rows)
        results=dict(temperature=temperature,requests=rows,aggregate=sum(x["tokens"] for x in rows)/elapsed)
        summary.append(results)
        print("C16",rep,temperature,round(results["aggregate"],2),flush=True)
        m.save(dest/"c16.json",summary)

m.client._Timeline.add=m.add
try:
    c16()
    if mode in ("merge","quick"):
        # Keep only the row that feeds the published prefill number.
        src=__import__("inspect").getsource(m.context).replace("   long=k in (32,128)","   if k != 32:continue\n   long=True")
        scope=dict(vars(m))
        exec(compile(src,"prefill32","exec"),scope)
        result={}
        scope["context"](dest/"prefill.json",result)
        m.save(dest/"prefill.json",result)
finally:
    m.client._Timeline.add=m.raw_add
