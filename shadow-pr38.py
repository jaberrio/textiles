"""Compare old and new target verifier arithmetic on the same live C8 packet.

The shadow runs before acceptance. It has independent temporary buffers, sees
the same metadata, proposed token IDs, KV owners, positions and committed
history, and never commits. Restore the recurrent fork before the real pass.
"""
from pathlib import Path
import json,re,sys

D=Path(__file__).resolve().parent
OFFSET=219021568
BYTES=57344
KERNEL=r'''kernel.def export("review_clear") @review_clear() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%out: buffer) {
  %o = index.constant 219021568 : offset
  %x = buffer.view %out[%o] : buffer -> view<1xi32>
  %z = scalar.constant 0 : i32
  view.store %z, %x[0] : i32, view<1xi32>
  kernel.return
}
kernel.def export("review_compare") @review_compare() {
  %one = index.constant 1 : index
  %rows = index.constant 8 : index
  %lanes = index.constant 256 : index
  kernel.launch.config workgroups(%rows, %one, %one) workgroup_size(%lanes, %one, %one) : index
} launch(%reference: buffer, %candidate: buffer, %ref_tokens: buffer, %new_tokens: buffer, %pm: buffer, %positions: buffer, %owners: buffer, %raw: buffer, %out: buffer) {
  %start = index.constant 219021568 : offset
  %base = index.constant 219021600 : offset
  %o = index.constant 0 : offset
  %header = buffer.view %out[%start] : buffer -> view<8xi32>
  %rec = buffer.view %out[%base] : buffer -> view<8x10xi32>
  %count = buffer.view %pm[%o] : buffer -> view<16xi32>
  %a = buffer.view %reference[%o] : buffer -> view<8x262144xi32>
  %b = buffer.view %candidate[%o] : buffer -> view<8x262144xi32>
  %t0 = buffer.view %ref_tokens[%o] : buffer -> view<8xi32>
  %t1 = buffer.view %new_tokens[%o] : buffer -> view<8xi32>
  %pos = buffer.view %positions[%o] : buffer -> view<8xi32>
  %owner = buffer.view %owners[%o] : buffer -> view<8xi32>
  %raws = buffer.view %raw[%o] : buffer -> view<8xi32>
  %row = kernel.workgroup.id<x> : index
  %r = index.cast %row : index to i32
  %tid = kernel.workitem.id<x> : index
  %z = index.constant 0 : index
  %zero = scalar.constant 0 : i32
  %one = scalar.constant 1 : i32
  %leader = index.cmp eq, %tid, %z : index
  %r0 = index.cmp eq, %row, %z : index
  %leader0 = scalar.andi %leader, %r0 : i1
  %live_n = view.load %count[0] : view<16xi32> -> i32
  scf.if %leader0 {
    %magic = scalar.constant 382708 : i32
    view.store %magic, %header[0] : i32, view<8xi32>
    view.store %live_n, %header[1] : i32, view<8xi32>
  }
  %live = scalar.cmpi slt, %r, %live_n : i32
  scf.if %live {
    %lim = index.constant 262144 : index
    %step = index.constant 256 : index
    %sentinel = scalar.constant 262144 : i32
    %nm, %first = scf.for %i = [%tid to %lim step %step](%n = %zero : i32, %min = %sentinel : i32) -> (i32, i32) {
      %x = view.load %a[%row, %i] : view<8x262144xi32> -> i32
      %y = view.load %b[%row, %i] : view<8x262144xi32> -> i32
      %bad = scalar.cmpi ne, %x, %y : i32
      %inc = scf.select %bad, %one, %zero : i32
      %ni = scalar.addi %n, %inc : i32
      %id = index.cast %i : index to i32
      %j = scf.select %bad, %id, %sentinel : i32
      %min2 = scalar.minsi %min, %j : i32
      scf.yield %ni, %min2 : i32, i32
    }
    %total = kernel.workgroup.reduce<addi> %nm : i32
    %first_diff = kernel.workgroup.reduce<minsi> %first : i32
    scf.if %leader {
      %a0 = view.load %t0[%row] : view<8xi32> -> i32
      %b0 = view.load %t1[%row] : view<8xi32> -> i32
      %where = view.load %pos[%row] : view<8xi32> -> i32
      %who = view.load %owner[%row] : view<8xi32> -> i32
      %token = view.load %raws[%row] : view<8xi32> -> i32
      view.store %where, %rec[%row, 0] : i32, view<8x10xi32>
      view.store %who, %rec[%row, 1] : i32, view<8x10xi32>
      view.store %token, %rec[%row, 2] : i32, view<8x10xi32>
      view.store %a0, %rec[%row, 3] : i32, view<8x10xi32>
      view.store %b0, %rec[%row, 4] : i32, view<8x10xi32>
      view.store %total, %rec[%row, 5] : i32, view<8x10xi32>
      view.store %first_diff, %rec[%row, 6] : i32, view<8x10xi32>
      %has = scalar.cmpi slt, %first_diff, %sentinel : i32
      scf.if %has {
        %valid = scalar.assume %first_diff [range(%first_diff, 0, 262143)] : i32
        %i = index.cast %valid : i32 to index
        %v0 = view.load %a[%row, %i] : view<8x262144xi32> -> i32
        %v1 = view.load %b[%row, %i] : view<8x262144xi32> -> i32
        view.store %v0, %rec[%row, 7] : i32, view<8x10xi32>
        view.store %v1, %rec[%row, 8] : i32, view<8x10xi32>
      }
    }
  }
  kernel.return
}
'''

def definition(src,kind,name):
    if kind=="kernel":
        target=re.search(r'^kernel\.def [^\n]*export\("'+re.escape(name)+r'"\) @'+re.escape(name)+r'\(',src,re.M)
        if target is None:raise ValueError(name)
        a=target.start()
    else:
        a=src.index("command.def public @"+name+"(")
    return src[a:src.index("\n}\n",a)+3]

def swap(src,old,new):
    assert src.count(old)==1,(old[:130],src.count(old))
    return src.replace(old,new)

def prepare(primary,shadow):
    opened={}
    for arm in {primary,shadow}:
        opened[arm]=(D/(arm+".pkg/program/llm.loom")).read_text()
    src,other=opened[primary],opened[shadow]
    actual,reference=[definition(x,"command","llm_verify") for x in (src,other)]
    boundary=lambda s:s[s.index("  kernel.launch @map_tokens_c8("):s.index("  kernel.launch @g_spec_accept_c8(")]
    block=boundary(reference)
    assert not any(w in block for w in ("@dflash_commit_map","@g_spec_accept","@spec_commit"))
    block,n=re.subn(r"^ +kernel.launch @v8c_spec_export\([^\n]*\n","",block,flags=re.M)
    assert n==1
    # All definitions made in the shadow run use independent scratch.
    # The input position mapping buffers allocated before this block are
    # regenerated by map_tokens_c8 before each invocation.
    locals=set(re.findall(r"^\s*(%\w+) =",block,re.M))
    assert {"%v8_log","%v8_preds"}.issubset(locals)
    block=re.sub(r"%\w+",lambda m:"%shadow_"+m[0][1:] if m[0] in locals else m[0],block)
    renamed={}
    for name in set(re.findall(r"kernel.launch @(\w+)",block)):
        ref=definition(other,"kernel",name)
        try:
            head=definition(src,"kernel",name)
        except ValueError:
            head=None
        if head==ref:continue
        if head is None:
            # Candidate-only route/cache functions depend on extra helpers.
            # Prefer candidate primary for these diagnostic packages.
            raise ValueError(name)
        renamed[name]=ref.replace(f'export("{name}")',f'export("shadow_{name}")',1).replace("@"+name+"(","@shadow_"+name+"(",1)
        block=re.sub(r"@"+name+r"\b","@shadow_"+name,block)
    print("Shadow kernels",sorted(renamed),flush=True)
    # These kernels only read a live packet until the accept command. Rebuild
    # recurrent scratch from the committed cells before the actual target pass.
    fork="  kernel.launch @recurrent_fork(%metadata, %origins, %arena) : (buffer, buffer, buffer)\n"
    compare="  kernel.launch @review_compare(%shadow_v8_log, %v8_log, %shadow_v8_preds, %v8_preds, %v8_pm, %v8_pos, %v8_row, %v8_raw, %residual) : (buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)\n"
    body=boundary(actual)
    result=swap(actual,body,block+fork+body+compare)
    result=result.replace("  %draft_descriptor_size", "  kernel.launch @review_clear(%residual) : (buffer)\n  %draft_descriptor_size",1)
    src=swap(src,actual,KERNEL+"".join(renamed.values())+result)
    pkg=D/(primary+"-replay-"+shadow+".pkg")
    pkg.mkdir()
    base=D/(primary+".pkg")
    for name in base.iterdir():
        if name.name not in ("program","model.json","parameter"):
            (pkg/name.name).symlink_to(name.resolve())
    (pkg/"parameter").symlink_to((D.parent/"ov29/assets/parameter").resolve())
    card=json.loads((base/"model.json").read_text())
    card["presets"]["chat"]["execution"]["rows"]=16
    (pkg/"model.json").write_text(json.dumps(card,indent=2)+"\n")
    (pkg/"program").mkdir()
    for file in (base/"program").iterdir():
        out=pkg/"program"/file.name
        if file.name=="llm.loom":
            out.write_text(src)
        elif file.name=="storage.loom":
            t=file.read_text()
            t,n=re.subn(r"%df_required = scalar\.constant 2190213(?:28|60) : i64",
                        f"%df_required = scalar.constant {OFFSET+BYTES} : i64",t)
            assert n==1
            out.write_text(t)
        else:
            out.symlink_to(file.resolve())
    return pkg

if __name__=="__main__":
    prepare(*sys.argv[1:])
