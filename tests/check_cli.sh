#!/usr/bin/env bash
# Exit codes and output streams of both binaries. Run it from the repo root after a build:
# bash tests/check_cli.sh [MODEL]
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
model="${1:-models/l32-1b-q4_0.gguf}"
tmp=$(mktemp -d) || exit 1
trap 'rm -rf "$tmp"' EXIT
bad=0
# check EXIT STREAM TEXT COMMAND...: the exit code, and TEXT on that stream with the other one empty.
check() {
  local want="$1" stream="$2" text="$3" other=err rc=0
  shift 3
  [ "$stream" = err ] && other=out
  "$@" >"$tmp/out" 2>"$tmp/err" || rc=$?
  if [ "$rc" -eq "$want" ] && grep -qF -- "$text" "$tmp/$stream" && [ ! -s "$tmp/$other" ]; then
    echo "ok  $*"
  else
    echo "BAD $*: exit $rc, want $want with '$text' on std$stream"; head -c 400 "$tmp/out" "$tmp/err"; bad=1
  fi
}
for f in --help -h help; do check 0 out "usage: blood_cpp" ./blood_cpp "$f"; done
for f in --version -V; do check 0 out "blood_cpp 1.0.0" ./blood_cpp "$f"; done
for f in --help -h; do check 0 out "usage: llama-blood-server" ./llama-blood-server "$f"; done
for f in --version -V; do check 0 out "llama-blood-server 1.0.0" ./llama-blood-server "$f"; done
check 1 err "usage: blood_cpp" ./blood_cpp
check 1 err "usage: blood_cpp" ./blood_cpp --bogus
check 1 err "usage: blood_cpp generate" ./blood_cpp generate "$model" --prompt hi
check 1 err "usage: llama-blood-server" ./llama-blood-server
check 1 err "usage: llama-blood-server" ./llama-blood-server --bogus
check 1 err "usage: llama-blood-server" ./llama-blood-server "$model" --bogus 1

printf 'Hello' >"$tmp/prefix.txt"
printf '[" there"]' >"$tmp/suffixes.json"
for n in 131072 4294967295; do
  check 1 err "more than the context limit of 131072" ./blood_cpp generate "$model" --prompt hi -n "$n"
  check 1 err "more than the context limit of 131072" ./blood_cpp agents "$model" --prefix "$tmp/prefix.txt" --suffixes "$tmp/suffixes.json" -n "$n"
done
# A model directory is an Inkling 2 model: without --inkling it must reach DIR/tokenizer.json, not the GGUF loader.
mkdir "$tmp/inkdir"
check 1 err "is a directory with no tokenizer.json" ./blood_cpp tokenize "$tmp/inkdir" "$tmp/prefix.txt"
printf '{}' >"$tmp/inkdir/tokenizer.json"
check 1 err "$tmp/inkdir/tokenizer.json is not a tokenizer.json" ./blood_cpp tokenize "$tmp/inkdir" "$tmp/prefix.txt"
# An error can quote the model file. A pipe or a file gets the exact text. A terminal gets escapes, also when only stderr is one.
esc=$(printf '\033')
printf 'GGUF\3\0\0\0\0\0\0\0\0\0\0\0\1\0\0\0\0\0\0\0\24\0\0\0\0\0\0\0general.architecture\10\0\0\0\5\0\0\0\0\0\0\0\033[31m%32s' >"$tmp/esc.gguf"
for c in "./blood_cpp info" ./llama-blood-server; do
  check 1 err "architecture ${esc}[31m, want" $c "$tmp/esc.gguf"
  command -v script >/dev/null || { echo "skip $c on a terminal: no script command"; continue; }
  run="$c '$tmp/esc.gguf' >'$tmp/out'"
  if [ "$(uname)" = Darwin ]; then script -q "$tmp/tty" sh -c "$run"; else script -qc "$run" "$tmp/tty"; fi </dev/null >/dev/null
  if grep -qF 'architecture \x1b[31m, want' "$tmp/tty" && ! grep -qF "$esc" "$tmp/tty"; then
    echo "ok  $c on a terminal"
  else
    echo "BAD $c on a terminal: want the escape written out"; head -c 400 "$tmp/tty" | od -c; bad=1
  fi
done
if [ "$bad" -eq 0 ]; then echo PASS; else echo FAIL; exit 1; fi
