#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
grep -qxF '    caps: [.Env, .Fs, .Process, .Stdio, .Tty]' src/package.blood
# `! grep` does not stop a script under `set -e`, so test it explicitly.
if grep -nE '\.Net|"http"' src/package.blood; then echo "network access declared in the CLI package"; exit 1; fi
bad='_?(socket|socketpair|connect|bind|listen|accept|getaddrinfo|gethostbyname|send|sendto|sendmsg|recv|recvfrom|recvmsg)(@.*)?$'
n=$(nm -u blood_cpp | awk '{print $NF}' | grep -cE "^$bad" || true)
[ "$n" -eq 0 ] || { echo "network symbols in the CLI: $n"; exit 1; }
if [ "$(uname)" = Darwin ]; then
  extra=$(otool -L blood_cpp | tail -n +2 | awk '{print $1}' | grep -vE '/(Metal|Foundation|libSystem\.B\.dylib|libobjc\.A\.dylib)$' || true)
  [ -z "$extra" ] || { echo "unexpected library: $extra"; exit 1; }
fi
echo "seal ok"
