"""Link a disposable Loom service that captures every successful text epoch."""
from pathlib import Path
import re,shlex,subprocess as sp

lab=Path(__file__).resolve().parent
root=lab.parent
build=root/"native/build"
commands=sp.check_output([build.parent/"buildenv/bin/ninja","-t","commands","loom-serve"],cwd=build,text=True).splitlines()
source=build.parent/"hrx/loom/src/loom/serve/service/text/model.c"
previous=(root/"pf39/model.c").read_text()
assert "LOOM_LAB_OFFSET = 219021568, LOOM_LAB_BYTES = 57344" in previous
code,n=re.subn(r'  if \(iree_status_is_ok\(status\) && span_count == 1 && input_count > 32\) \{\n    fprintf\([^\n]+\n    status = loom_lab_round_submit\(model\);',
              '  if (iree_status_is_ok(status)) {\n    status = loom_lab_round_submit(model);',previous)
assert n==1
staged=lab/"capture-model.c"
staged.write_text(code)
obj=lab/"capture-model.o"
cc=shlex.split(next(l for l in commands if l.endswith(' -c '+str(source))))
sp.run(cc[:cc.index('-MD')]+['-o',str(obj),'-c',str(staged)],cwd=build,check=True)
link=[a for a in shlex.split(commands[-1])[2:-2] if not a.startswith('-Wl,--dependency-file=')]
ix=link.index('-o')
link[ix+1]=str(lab/"capture-serve")
link[ix:ix]=[str(obj),str(root/"pf39/service.o")]
sp.run(link,cwd=build,check=True)
