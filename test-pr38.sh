#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD/release-deps:$PWD/native/arraylib:$PWD/betterbench:$PWD/ov38:$PWD/ov34:$PWD/ov32:$PWD/ov30:$PWD/ov29:$PWD"
export BETTERBENCH_NO_UPDATE_CHECK=1 PYTHONDONTWRITEBYTECODE=1
unset OPENAI_API_KEY
lab=$PWD/rv38
health=http://192.168.0.37:8080/health
systemctl --user is-active --quiet halogen.service
if systemctl --user is-active --quiet rv38-engine.service || systemctl --user is-active --quiet tex150-lab.service || systemctl --user is-active --quiet tex150-recover.timer || podman container exists tex150-80a433f; then exit 2;fi
python3 -c "from pf39.bench import text, enc; assert abs(len(enc(text(4096,501)))-4096)<=2"
curl -fsS --max-time 6 "$health" | jq -e '.status=="ok" and .busy==false and .in_flight==0 and .queued==0' >/dev/null || { echo "busy";exit 3; }
test -x "$HOME/.local/share/pipx/venvs/ai-toolbox-cockpit/bin/python"
test -f "$lab/serve-pr38.py"
test -f "$lab/bench-pr38.py"
for spec in "$@";do
 IFS=: read -r tag name mode <<<"$spec"
 [[ "$tag" =~ ^[a-zA-Z0-9]+$ && "$name" =~ ^[a-zA-Z0-9]+$ ]]
 test ! -e "$lab/$tag"
 test -e "$lab/$name.pkg/model.json"
done
restore(){
 systemctl --user stop rv38-engine.service 2>/dev/null || true
 systemctl --user start halogen.service
 for ((j=0; j<115; j++));do
  if curl -fs --max-time 3 "$health" |jq -e '.status=="ok" and .engine.responds==true' >/dev/null;then
    echo "$(date -Iseconds) Restored the regular endpoint"
    return 0
  fi
  sleep 2
 done
 return 1
}
trap restore EXIT
systemctl --user stop halogen.service
for spec in "$@";do
 IFS=: read -r tag name mode <<<"$spec"
 dest=$lab/$tag
 mkdir "$dest"
 echo "$(date -Iseconds) starting $spec"
 echo "$spec" > "$dest/config"
 systemd-run --user --unit=rv38-engine --collect --service-type=exec --working-directory="$PWD" \
   -p Environment=TEX_PLACEMENT=lo -p Environment=RELEASE_SLOTS=16 -p LimitMEMLOCK=infinity -p KillMode=mixed -p TimeoutStopSec=50 \
   -p "StandardOutput=append:$dest/serve.log" -p StandardError=inherit \
   "$HOME/.local/share/pipx/venvs/ai-toolbox-cockpit/bin/python" -u "$PWD/rv38/serve-pr38.py" "$name"
 ready=0
 for ((j=1;j<=130;j++));do
    if ! systemctl --user is-active --quiet rv38-engine.service;then tail -10 "$dest/serve.log"|cut -c1-170; exit 4;fi
    if curl --max-time 3 -fs http://127.0.0.1:18731/health |jq -e '.status=="ok" and .model=="Quat3rnion/nemochonk" and .slots==16 and .engine.responds==true and .loom.mode=="native"' >/dev/null;then ready=1;break;fi
    sleep 2
 done
 test "$ready" = 1
 pid=$(podman top tex150-80a433f hpid comm |awk '$2 ~ /^flash_serve/ {print $1;exit}')
 [[ "$pid" =~ ^[0-9]+$ ]]
 allow=$(awk '$1=="Cpus_allowed_list:"{print $2}' "/proc/$pid/status")
 test "$allow" = '0-7,16-23'
 echo "$allow" > "$dest/placement"
 expected=$(sha256sum "$lab/$name.pkg/program/llm.loom" |cut -d' ' -f1)
 inview=/proc/$pid/root/models/package/program/llm.loom
 if [[ -r "$inview" ]]; then
    observed=$(sha256sum "$inview"|cut -d' ' -f1)
 else
    observed=$(podman exec tex150-80a433f cat /models/package/program/llm.loom |sha256sum |cut -d' ' -f1)
 fi
 echo "graph expected $expected read $observed"
 test "$expected" = "$observed"
 echo "$observed" > "$dest/graph.sha"
 curl --max-time 4 -fsS http://127.0.0.1:18731/health |jq '{status,model,slots, engine:.engine.responds,mode:.loom.mode,version}' > "$dest/health.json"
 echo "$(date -Iseconds) Ready $tag"
 python3 -u rv38/bench-pr38.py "$dest" "$mode"
 systemctl --user stop rv38-engine.service
 echo "$(date -Iseconds) done $tag"
done
