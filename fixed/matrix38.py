"""One matched pair, with separate checks for prompt processing and concurrency.
Only sends synthetic test messages to the isolated loopback service.
"""
import asyncio,json,random,sys,os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from contextvars import ContextVar
from hashlib import sha256
from betterbench import client,runner,__version__,CORPUS_VERSION
from betterbench.config import Config
from betterbench.corpus import load_corpus,nonce
from betterbench.prefill import make_prefill_messages
from tokenizers import Tokenizer
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent
URL='http://127.0.0.1:18731/v1'
MODEL='Quat3rnion/nemochonk'
SEED=1085
SPLIT=os.environ.get('MATRIX_PHASE','whole')
assert SPLIT in ('whole','prefix','tail')
def digest(s):return sha256(s.encode()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=1)+'\n')
active=ContextVar('texts',default=None)
raw_add,raw_send=client._Timeline.add,client.stream_chat_sync
def add(timeline,content,reasoning):
 raw_add(timeline,content,reasoning)
 rec=active.get()
 if rec is not None:
  rec[0].append(content or '')
  rec[1].append(reasoning or '')
def call(url,model,messages,**kw):
 assert url==URL and model==MODEL
 rec=([],[])
 token=active.set(rec)
 try:r=raw_send(url,model,messages,**kw)
 finally:active.reset(token)
 content,reasoning=[''.join(x) for x in rec]
 payload=json.dumps([model,messages,{k:kw.get(k)for k in ['max_tokens','temperature','top_p','top_k','seed','extra_body']}],ensure_ascii=False)
 box=dict(id=kw['prompt_id'],request=digest(payload),visible=digest(content),reasoning=digest(reasoning),
          n=r.prompt_tokens,cached=r.cached_tokens or 0,tokens=r.completion_tokens,decode=r.decode_tps,pp=r.pp_tps,
          ttft=r.ttft_ms,ok=r.ok,finish=r.finish_reason)
 if not r.ok:print('failed',box['id'],str(r.error)[:150],flush=True)
 return r,box,content,reasoning
