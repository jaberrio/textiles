"""Exercise the archived C16 batch against the paired verifier."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request,urlopen
import json,sys,hashlib
import numpy as np

where=Path(__file__).resolve().parent
folder=Path(sys.argv[1])
script=where/"bench-pr38.py"
params=dict(__file__=str(script),__name__="replay_fixture")
argv=sys.argv
sys.argv=[str(script),str(folder),"plan"]
exec(compile(script.read_text().split("m.client._Timeline.add=m.add")[0],str(script),"exec"),params)
sys.argv=argv
items=params["plan"]()
archived=json.loads((where.parent/"ov38/controls.json").read_bytes())[0]
by={(r["id"],r["request"]) for r in archived["sampled"]}
for u,url,msg,kw in items:
    key=json.dumps([url,msg,{k:kw.get(k) for k in ('max_tokens','temperature','top_p','top_k','seed','extra_body')}],ensure_ascii=False)
    assert (kw["prompt_id"],hashlib.sha256(key.encode()).hexdigest()) in by
results={}
for temp in (.7,0.):
    # The asynchronous request batch may be partitioned by the scheduler.
    # Every target packet encountered inside a run is replayed identically.
    def run(item):
        _,model,msg,kw=item
        body=dict(model=model,messages=msg,temperature=temp,max_tokens=kw["max_tokens"],
                  top_k=kw["top_k"],top_p=kw["top_p"],seed=kw["seed"],reasoning_effort="low")
        req=Request("http://127.0.0.1:18739/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})
        with urlopen(req,timeout=140) as response:
            done=json.load(response)
        outcome=done["choices"][0]
        used=done["usage"]
        assert used["completion_tokens"]>0
        return dict(id=kw["prompt_id"],n=used["prompt_tokens"],tokens=used["completion_tokens"],
                    finish=outcome["finish_reason"],hash=hashlib.sha256(json.dumps(outcome["message"],sort_keys=True).encode()).hexdigest())
    with ThreadPoolExecutor(16) as pool:
        rows=list(pool.map(run,items))
    results[str(temp)]=rows
    print("completed",temp,len(rows),flush=True)
f,=folder.glob("loom-rounds-*.bin")
raw=np.memmap(f,mode="r",dtype="<i4").reshape(-1,57344//4)
valid=raw[raw[:,0]==382708,:88]
# Non-verifier epochs can retain the most recent observation. Collapse them.
valid=valid[np.r_[True,(valid[1:]!=valid[:-1]).any(axis=1)]] if len(valid) else valid
rows=[]
for round in valid:
    assert 0<=round[1]<=8
    rows.extend(round[8:88].reshape(8,10)[:round[1]])
rows=np.array(rows,dtype="<i4").reshape(-1,10)
bad=rows[(rows[:,3]!=rows[:,4])|(rows[:,5]!=0)]
ref=dict(epochs=len(valid),pack_hist=np.bincount(valid[:,1],minlength=9).tolist(),valid_rows=len(rows),owners=np.unique(rows[:,1]).tolist(),
         compared_logits=len(rows)*262144,logit_rows_differing=int((rows[:,5]!=0).sum()),
         differing_logits=int(rows[:,5].sum()),
         token_rows_differing=int((rows[:,3]!=rows[:,4]).sum()),
         first_differences=bad[:16].tolist())
assert len(rows)>0
(folder/"report.json").write_text(json.dumps(dict(report=ref,results=results),indent=2))
print(ref,flush=True)
