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
if systemctl --user is-active --quiet rv38-shadow-engine.service || systemctl --user is-active --quiet tex150-lab.service || systemctl --user is-active --quiet tex150-recover.timer || podman container exists tex150-80a433f; then exit 2;fi
python3 -c "from pf39.bench import text, enc; assert abs(len(enc(text(4096,501)))-4096)<=2"
curl -fsS --max-time 6 "$health" | jq -e '.status=="ok" and .busy==false and .in_flight==0 and .queued==0' >/dev/null || { echo "busy";exit 3; }
test -x "$lab/capture-serve"
for spec in "$@";do
 IFS=: read -r tag name mode size <<<"$spec"
 [[ "$size" =~ ^[0-9]+$ ]]
 [[ "$tag" =~ ^[a-zA-Z0-9]+$ && "$name" =~ ^[a-zA-Z0-9-]+$ ]]
 test ! -e "$lab/$tag"
 test "$mode" = shadow
 test -e "$lab/$name.pkg/model.json"
done
restore(){
 systemctl --user stop rv38-shadow-engine.service 2>/dev/null || true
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
 IFS=: read -r tag name mode size <<<"$spec"
 dest=$lab/$tag
 mkdir "$dest"
 echo "$(date -Iseconds) starting $spec"
 echo "$spec" > "$dest/config"
 executable=$lab/capture-serve
 opt=(--device=amdgpu)
 envs=(--setenv="LAB_CHUNK=4096" --setenv="LOOM_ROUND_CAPTURE_DIR=$dest")
 sha256sum "$lab/$name.pkg/program/llm.loom" |cut -d' ' -f1 >"$dest/graph.sha"
 systemd-run --user --collect --unit=rv38-shadow-engine --service-type=exec --working-directory="$PWD" -p LimitMEMLOCK=infinity -p TimeoutStopSec=35 -p "StandardOutput=append:$dest/native.log" -p StandardError=inherit "${envs[@]}" /usr/bin/taskset -c 0-7,16-23 "$executable" --listen=127.0.0.1:18739 "${opt[@]}" --workers=6 --model="$lab/$name.pkg" --preset=chat
 ready=0
 for ((i=0;i<140;i++));do
   if ! systemctl --user is-active --quiet rv38-shadow-engine.service; then tail -12 "$dest/native.log"|cut -c1-465;exit 4;fi
   if curl -fs --max-time 2 http://127.0.0.1:18739/v1/models |grep -qi nemochonk;then ready=1;break;fi
   if curl -fs --max-time 2 http://127.0.0.1:18739/v1/status |jq -e 'any(.data[]?; .loom.registration=="failed")' >/dev/null;then
      curl -fs http://127.0.0.1:18739/v1/status |jq -r '.data[].loom.error.message // empty'|cut -c1-400|head -10
      exit 5
   fi
   sleep 1
 done
 test "$ready" = 1
 python3 -u rv38/shadow-driver-pr38.py "$dest"
 systemctl --user stop rv38-shadow-engine.service
 echo "$(date -Iseconds) done $tag"
done
