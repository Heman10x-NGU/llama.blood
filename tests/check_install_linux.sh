#!/usr/bin/env bash
# Checks tools/install_linux.sh on a Linux host with an NVIDIA GPU. Runs a real install into a
# temporary prefix (with a space in it), runs the installed binaries, and exercises the failure
# paths. Usage: bash tests/check_install_linux.sh
# Logs go to $OUT (default $TMPDIR); the temporary prefixes are removed at the end.
set -uo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd) || exit 1
out=${OUT:-${TMPDIR:-/tmp}}/install-check.$$
mkdir -p "$out" || exit 1
model=$repo/models/l32-1b-q4_0.gguf
installer=$repo/tools/install_linux.sh
lock=${HEAVY_LOCK:-}
bad=0
server=

cleanup() {
  stop_server
  rm -rf "$out/work"
}
# stop_server: stop the installed server if it runs, wait for it, and make sure it is gone.
stop_server() {
  local pid=${server:-}
  [ -n "$pid" ] || return 0
  kill "$pid" 2>/dev/null
  wait "$pid" 2>/dev/null
  if kill -0 "$pid" 2>/dev/null; then
    kill -KILL "$pid" 2>/dev/null
    wait "$pid" 2>/dev/null
  fi
}
trap cleanup EXIT
mkdir -p "$out/work"

ok() { echo "ok  $*"; }
no() { echo "BAD $*"; bad=1; }
# run NAME EXPECTED_RC COMMAND...: run the installer, keep both streams, compare the exit code.
run() {
  local name=$1 want=$2 rc=0
  shift 2
  "$@" >"$out/$name.out" 2>"$out/$name.err" || rc=$?
  if [ "$rc" -eq "$want" ]; then ok "$name (exit $rc)"; else no "$name: exit $rc, want $want"; fi
}
greps() { # greps NAME FILE TEXT...
  local name=$1 file=$2
  shift 2
  for text in "$@"; do
    grep -qF -- "$text" "$file" || no "$name: '$text' missing from $file"
  done
}
heavy() { if [ -n "$lock" ]; then flock "$lock" "$@"; else "$@"; fi; }
# need_vram MIB: wait up to 30 minutes for free GPU memory; another process may be using the card.
need_vram() {
  local waited=0 free
  while :; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ')
    [ "${free:-0}" -ge "$1" ] && return 0
    [ "$waited" -ge 1800 ] && { no "only ${free:-0} MiB of GPU memory free"; return 1; }
    sleep 15
    waited=$((waited + 15))
  done
}

# --help, bad option, dry run
run help 0 bash "$installer" --help
greps help "$out/help.out" "usage: bash tools/install_linux.sh" "--uninstall" "--dry-run"
run help_short 0 bash "$installer" -h
run badopt 1 bash "$installer" --bogus
greps badopt "$out/badopt.err" "unknown option --bogus"
prefix="$out/work/with space/pre fix"
run dryrun 0 bash "$installer" --dry-run --prefix "$prefix"
greps dryrun "$out/dryrun.out" "would BC_ARCHS=" "selfcheck" "dry run: nothing changed"
[ -e "$prefix" ] && no "dry run created $prefix" || ok "dry run created nothing"

# No nvcc: CUDA_BIN alone decides where nvcc is.
run no_nvcc 1 env CUDA_BIN="$out/work/no-cuda" bash "$installer" --dry-run --prefix "$prefix"
greps no_nvcc "$out/no_nvcc.err" "no nvcc in CUDA_BIN"

# No driver: a stub nvidia-smi that fails shadows the real one.
mkdir -p "$out/work/stub"
printf '#!/bin/sh\nexit 1\n' >"$out/work/stub/nvidia-smi"
chmod +x "$out/work/stub/nvidia-smi"
run no_driver 1 env PATH="$out/work/stub:$PATH" bash "$installer" --dry-run --prefix "$prefix"
greps no_driver "$out/no_driver.err" "cannot see a GPU"

# Real install. It builds the kernels for this GPU, so it takes a while.
run install 0 env HEAVY_LOCK="$lock" bash "$installer" --prefix "$prefix"
grep -qE 'sm_(86|89|120|90|80)$|sm_[0-9]+' "$out/install.out" && ok "install picked a compute capability" || no "no compute capability in the install log"
manifest="$prefix/lib/llama-blood/installed.list"
[ -x "$prefix/bin/blood_cpp" ] && [ -x "$prefix/bin/llama-blood-server" ] && ok "both binaries installed" || no "binaries missing"
[ "$(grep -c . "$manifest" 2>/dev/null)" = 2 ] && ok "manifest lists both binaries" || no "manifest wrong: $(cat "$manifest" 2>/dev/null)"

# The installed CLI works from another directory.
cd "$out/work" || exit 1
need_vram 1500 && run selfcheck 0 heavy "$prefix/bin/blood_cpp" selfcheck
[ -s "$out/selfcheck.err" ] && ok "selfcheck reported" || no "selfcheck reported nothing"
need_vram 3000 && run generate 0 heavy "$prefix/bin/blood_cpp" generate "$model" --prompt Hello -n 8
[ -s "$out/generate.out" ] && ok "generation printed text" || no "generation printed nothing"
cd "$repo" || exit 1

# Server: one completion over HTTP. The whole start-request-stop sequence runs under one lock, so
# the lock is never held by a process that outlives it. $! is the server itself, and server_step
# stops it again, waits for it, and proves it is gone.
server_step() {
  : >"$out/server.err"
  "$prefix/bin/llama-blood-server" "$model" --port 0 --ctx 2048 --tail 256 --agents 1 2>"$out/server.err" &
  server=$!
  local port= code=
  for _ in $(seq 120); do
    port=$(grep -oE 'listening on http://127\.0\.0\.1:[0-9]+' "$out/server.err" | grep -oE '[0-9]+$') && [ -n "$port" ] && break
    kill -0 "$server" 2>/dev/null || break
    sleep 1
  done
  if [ -n "$port" ]; then
    code=$(curl -sS -o "$out/chat.json" -w '%{http_code}' --max-time 180 \
      -H 'content-type: application/json' -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":8}' \
      "http://127.0.0.1:$port/v1/chat/completions" || echo 000)
    [ "$code" = 200 ] && ok "chat request answered 200" || no "chat request answered $code"
    grep -q '"choices"' "$out/chat.json" 2>/dev/null && ok "chat reply has choices" || no "chat reply: $(head -c 200 "$out/chat.json" 2>/dev/null)"
  else
    no "server did not listen: $(tail -c 400 "$out/server.err")"
  fi
  stop_server
  if kill -0 "$server" 2>/dev/null; then no "server still runs after the stop"; else ok "server stopped"; fi
  server=
}
need_vram 3000 || true
export prefix model out
export -f stop_server server_step ok no
if [ -n "$lock" ]; then
  flock "$lock" bash -c 'trap stop_server EXIT INT TERM; server_step' >"$out/server_step.log" 2>&1
  grep BAD "$out/server_step.log" >/dev/null && bad=1
  cat "$out/server_step.log"
else
  server_step
fi

# Uninstall keeps foreign files and the binary someone changed after the install.
printf 'mine\n' >"$prefix/bin/other-tool"
printf 'mine\n' >"$prefix/lib/other-file"
printf 'edit' >>"$prefix/bin/llama-blood-server"
run uninstall_changed 0 bash "$installer" --prefix "$prefix" --uninstall
greps uninstall_changed "$out/uninstall_changed.out" "removed bin/blood_cpp" "kept    bin/llama-blood-server"
[ -e "$prefix/bin/blood_cpp" ] && no "uninstall left blood_cpp" || ok "uninstall removed its unchanged file"
[ -e "$prefix/bin/llama-blood-server" ] && ok "uninstall kept the changed file" || no "uninstall deleted the changed file"
[ -e "$prefix/bin/other-tool" ] && [ -e "$prefix/lib/other-file" ] && ok "uninstall kept foreign files" || no "uninstall touched foreign files"
[ -e "$manifest" ] && ok "manifest kept while a changed file remains" || no "manifest removed with a kept file"

# A clean uninstall removes the manifest and the empty directories.
p2=$out/work/clean
mkdir -p "$p2/bin" "$p2/lib/llama-blood"
printf x >"$p2/bin/blood_cpp"
printf '%s\t%s\n' "$(sha256sum "$p2/bin/blood_cpp" | cut -d' ' -f1)" bin/blood_cpp >"$p2/lib/llama-blood/installed.list"
run uninstall_clean 0 bash "$installer" --prefix "$p2" --uninstall
[ -e "$p2/bin/blood_cpp" ] && no "clean uninstall left the file" || ok "clean uninstall removed the file"
[ -e "$p2/lib/llama-blood/installed.list" ] && no "clean uninstall left the manifest" || ok "clean uninstall removed the manifest"
run uninstall_none 1 bash "$installer" --prefix "$p2" --uninstall
greps uninstall_none "$out/uninstall_none.err" "nothing to uninstall"

# A failed build leaves the previous install intact.
p3=$out/work/keep
run install_first 0 env HEAVY_LOCK="$lock" bash "$installer" --prefix "$p3" --no-fetch
before=$(sha256sum "$p3/bin/blood_cpp" | cut -d' ' -f1)
mkdir -p "$out/work/failbin"
real=$(command -v blood)
printf '#!/bin/sh\n[ "$1" = build ] && { echo "stub: build fails" >&2; exit 7; }\nexec %s "$@"\n' "$real" >"$out/work/failbin/blood"
chmod +x "$out/work/failbin/blood"
run install_fail 7 env PATH="$out/work/failbin:$PATH" HEAVY_LOCK="$lock" bash "$installer" --prefix "$p3" --no-fetch
[ "$(sha256sum "$p3/bin/blood_cpp" | cut -d' ' -f1)" = "$before" ] && ok "failed build left the install intact" || no "failed build changed the installed binary"
[ "$(grep -c . "$p3/lib/llama-blood/installed.list")" = 2 ] && ok "manifest intact after failed build" || no "manifest damaged by failed build"

[ -e "$prefix/bin/blood_cpp" ] && echo "installed prefix kept at $prefix"
echo "logs: $out"
if [ "$bad" -eq 0 ]; then echo PASS; else echo FAIL; exit 1; fi
