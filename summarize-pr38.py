"""Summarize matched decode and TTFT results for the PR38 rebase."""
from pathlib import Path
from statistics import median
import json,sys

WEIGHTS=dict(code=.30,reasoning=.20,prose=.15,json=.15,file_edit=.10,summarization=.10,chat=0,math=0)
def read(path,name):
    return json.loads((path/name).read_bytes())

def decode(folder):
    d=read(folder,"decode.json")
    p=read(folder,"decode.decode.parity")
    n=d["config"]["runs_per_category"]
    w=d["config"]["warmup"]
    assert n==20 and w==3 and len(p)==184
    assert all(r["ok"] and r["finish"] for r in p)
    by={}
    for cat,r in d["single_stream"].items():
        group=[q for q in p if q["category"]==cat]
        rows=group[w:]
        assert len(rows)==len(r)==n
        assert all(a["prompt"]==b["prompt_id"] and a["completion_tokens"]==b["completion_tokens"] and b["cached_tokens"]==0 and b["ok"]
                   for a,b in zip(rows,r,strict=True))
        by[cat]=[dict(x,request=y["request"]) for x,y in zip(r,rows,strict=True)]
    assert set(by)==set(WEIGHTS)
    return d,p,by

def score(base,head):
    b,bp,x=decode(base)
    h,hp,y=decode(head)
    assert b["config"]==h["config"] and b["betterbench_version"]==h["betterbench_version"]
    assert [q['request'] for q in bp]==[q['request'] for q in hp]
    exact=sum(q==r for q,r in zip(bp,hp,strict=True))
    result=dict(
        hashes_equal=exact,
        hashes_total=len(bp),
        differences=[dict(category=a["category"],prompt=a["prompt"],keys=[k for k in a if a[k]!=z[k]]) for a,z in zip(bp,hp) if a!=z],
        categories={}
    )
    wins=0
    for cat,a in x.items():
        z=y[cat]
        assert [p["request"] for p in a]==[p["request"] for p in z]
        am,bm=[median(t["decode_tps"] for t in v) for v in (a,z)]
        wins+=sum(r["decode_tps"]>q["decode_tps"] for q,r in zip(a,z,strict=True))
        result["categories"][cat]=[am,bm,100*(bm/am-1)]
    aa,zz=[sum(result["categories"][k][i]*w for k,w in WEIGHTS.items()) for i in range(2)]
    av,bv=[[r["ttft_ms"] for rows in v.values() for r in rows] for v in (x,y)]
    tt=[median(av),median(bv)]
    result.update(weighted=[aa,zz,100*(zz/aa-1)],decode_wins=wins,decode_pairs=len(av),ttft=tt,
                  ttft_pairs_slower=sum(r>l for l,r in zip(av,bv,strict=True)),ttft_delta_pct=100*(tt[1]/tt[0]-1))
    for key,name in (("prefill","prefill.json"),("c16","c16.json")):
        if not all((f/name).is_file() for f in (base,head)):
            continue
        a,z=[read(f,name) for f in (base,head)]
        if key=="prefill":
            a,z=a["contexts"],z["contexts"]
            assert len(a)==len(z)==3 and all(p["request"]==q["request"] and p["cached"]==q["cached"]==0 for p,q in zip(a,z,strict=True))
            groups=[[r["pp"] for r in group] for group in (a,z)]
        else:
            assert len(a)==len(z)==3
            assert all([p["request"] for p in r["requests"]]==[p["request"] for p in s["requests"]] for r,s in zip(a,z,strict=True))
            # Greedy arm is a correctness diagnostic. Sampled arms use identical input bytes.
            groups=[[r["aggregate"] for r in v if r["temperature"]==.7] for v in (a,z)]
            def same(a,b):
                return all(a[k]==b[k] for k in ("reasoning","visible","finish","tokens"))
            result["c16_exact"]=[sum(same(a,b) for a,b in zip(q["requests"],r["requests"],strict=True)) for q,r in zip(a,z,strict=True)]
        result[key]=dict(values=groups,median=[median(g) for g in groups],
                         ranges_overlap=max(min(g) for g in groups)<=min(max(g) for g in groups))
    return result
if __name__=="__main__":
    result=score(*(Path(p) for p in sys.argv[1:3]))
    Path(sys.argv[3]).write_text(json.dumps(result,indent=2)+"\n")
    print({k:v for k,v in result.items() if k not in ("differences","categories")})
