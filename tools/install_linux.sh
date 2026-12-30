#!/usr/bin/env bash
# Installs llama.blood from this checkout for the current user, without root. It checks the host,
# reads the GPU compute capability, builds the CUDA kernels, builds both binaries, runs
# ./blood_cpp selfcheck, and only then copies blood_cpp and llama-blood-server into PREFIX/bin.
#
#   bash tools/install_linux.sh                  # install into ~/.local/bin
#   bash tools/install_linux.sh --prefix DIR     # install somewhere else
#   bash tools/install_linux.sh --dry-run        # check the host and print the steps
#   bash tools/install_linux.sh --uninstall      # remove what this installer put there
#
# It never downloads a toolchain, never changes the global Blood default (it sets
# BLOOD_TOOLCHAIN=$pin for its own build only), and leaves a previous install untouched if any
# step fails. Uninstall removes only files listed in PREFIX/lib/llama-blood/installed.list.
set -euo pipefail

usage() {
  cat <<'EOF'
usage: bash tools/install_linux.sh [--prefix DIR] [--dry-run] [--uninstall] [--no-fetch] [--help]

  --prefix DIR   install under DIR/bin (default: $PREFIX, else $HOME/.local)
  --dry-run      check the host and print the build and install steps, change nothing
  --uninstall    remove the files a previous run installed
  --no-fetch     skip `blood pkg fetch` (use with an already filled package store, or offline)
  -h, --help     print this text

The installer needs x86-64 Linux, an NVIDIA GPU with a working driver, nvcc, xxd, clang,
sha256sum and the Blood version this checkout pins in workspace.blood.
EOF
}

say() { printf '%s\n' "$*"; }
die() { printf 'install_linux.sh: %s\n' "$*" >&2; exit 1; }
would() {
  if [ "$dry" = 1 ]; then say "would $*"; else say "+ $*"; fi
}
# wait_vram MIB: wait up to 30 minutes for a GPU run, another process may be using the card.
wait_vram() {
  local mib=$1 free waited=0
  while :; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || true)
    if [ "${free:-0}" -ge "$mib" ]; then return 0; fi
    [ "$waited" -ge 1800 ] && die "only ${free:-0} MiB of GPU memory free, need $mib: free the GPU or retry later"
    say "waiting for $mib MiB of free GPU memory (${free:-0} MiB now)"
    sleep 15
    waited=$((waited + 15))
  done
}
# heavy: run a build or the GPU selfcheck under the machine-wide build lock, when one is set.
heavy() {
  if [ -n "$lock" ]; then flock "$lock" "$@"; else "$@"; fi
}

dry=0
uninstall=0
fetch=1
prefix=${PREFIX:-$HOME/.local}

while [ $# -gt 0 ]; do
  case $1 in
  --prefix) [ $# -ge 2 ] || die "--prefix needs a directory"; prefix=$2; shift 2 ;;
  --prefix=*) prefix=${1#*=}; shift ;;
  --dry-run) dry=1; shift ;;
  --uninstall) uninstall=1; shift ;;
  --no-fetch) fetch=0; shift ;;
  -h | --help) usage; exit 0 ;;
  *) die "unknown option $1 (try --help)" ;;
  esac
done
[ -n "$prefix" ] || die "--prefix needs a non-empty directory"
case $prefix in /*) ;; *) prefix=$PWD/$prefix ;; esac
# Trailing slashes would show up twice in printed paths.
while [ "${prefix%/}" != "$prefix" ]; do prefix=${prefix%/}; done
bin=$prefix/bin
lib=$prefix/lib/llama-blood
manifest=$lib/installed.list

if [ "$uninstall" = 1 ]; then
  [ "$prefix" != "" ] && [ "$prefix" != / ] || die "refusing to uninstall from /"
  [ -f "$manifest" ] || die "no install manifest at $manifest: nothing to uninstall"
  kept=0
  while IFS=$'\t' read -r sum path; do
    [ -n "${path:-}" ] || continue
    case $path in /* | *..*) die "bad manifest entry: $path" ;; esac
    target=$prefix/$path
    if [ ! -e "$target" ] && [ ! -L "$target" ]; then
      say "gone    $path"
    elif [ "$(sha256sum "$target" | cut -d' ' -f1)" != "$sum" ]; then
      say "kept    $path (changed since install)"
      kept=1
    elif [ "$dry" = 1 ]; then
      say "would remove $path"
    else
      rm -f "$target"
      say "removed $path"
    fi
  done <"$manifest"
  if [ "$kept" = 0 ] && [ "$dry" = 0 ]; then
    rm -f "$manifest"
    say "uninstalled from $prefix"
  elif [ "$kept" = 1 ]; then
    say "some files were kept; the manifest is still $manifest"
  fi
  exit 0
fi

# ---- host checks: one message per problem, each saying what to do --------------------------

[ "$(uname -s)" = Linux ] || die "this installer is for Linux; build by hand elsewhere"
case $(uname -m) in
x86_64 | amd64) ;;
*) die "need x86-64 Linux, this is $(uname -m): the CUDA kernels only build for x86-64" ;;
esac
command -v nvidia-smi >/dev/null || die "nvidia-smi not found: install the NVIDIA driver for your card, then rerun"
[ -n "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || true)" ] ||
  die "nvidia-smi cannot see a GPU: check \`nvidia-smi -L\`, or on WSL2 use /usr/lib/wsl/lib/nvidia-smi"
for tool in xxd clang sha256sum flock; do
  command -v "$tool" >/dev/null || die "$tool not found: install it (on Debian/Ubuntu: sudo apt install xxd clang coreutils util-linux)"
done
command -v blood >/dev/null || die "blood not found on PATH: install Blood, then add its bin directory to PATH"

# nvcc: CUDA_BIN, then PATH, then the CUDA_HOME and common toolkit locations.
nvcc=
if [ -n "${CUDA_BIN:-}" ]; then
  [ -x "$CUDA_BIN/nvcc" ] && nvcc=$CUDA_BIN/nvcc || die "no nvcc in CUDA_BIN=$CUDA_BIN"
else
  nvcc=$(command -v nvcc || true)
  if [ -z "$nvcc" ]; then
    for d in "${CUDA_HOME:+$CUDA_HOME/bin}" /usr/local/cuda/bin /opt/cuda/bin; do
      [ -n "$d" ] || continue
      if [ -x "$d/nvcc" ]; then nvcc=$d/nvcc; break; fi
    done
  fi
  [ -n "$nvcc" ] ||
    die "nvcc not found: install the CUDA Toolkit, then set CUDA_HOME to it or put its bin directory on PATH"
fi
# tools/build_cuda.sh runs plain `nvcc`.
PATH=$(dirname "$nvcc"):$PATH
export PATH
say "using nvcc $nvcc"

pin=$(sed -n 's/^[[:space:]]*toolchain:[[:space:]]*"\([0-9][0-9.]*\)".*/\1/p' workspace.blood 2>/dev/null | head -n1)
[ -n "$pin" ] || die "cannot read the pinned Blood version from workspace.blood (run this from the checkout)"
got=$(blood --version 2>/dev/null | awk 'NR == 1 { print $2 }' || true)
if [ "$got" != "$pin" ]; then
  # Try the pin through the variable only; the global default stays as it is.
  if [ "$(BLOOD_TOOLCHAIN=$pin blood --version 2>/dev/null | awk 'NR == 1 { print $2 }' || true)" = "$pin" ]; then
    say "blood $got is the default; this checkout pins $pin, so the build uses BLOOD_TOOLCHAIN=$pin"
  else
    die "this checkout pins Blood $pin but blood is $got: run \`blood toolchain install $pin\`, then rerun (the installer does not download it)"
  fi
else
  say "blood $got matches the checkout pin"
fi
export BLOOD_TOOLCHAIN=$pin

cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' ' || true)
case $cap in
[0-9]*.[0-9]) ;;
*) die "cannot read the GPU compute capability from nvidia-smi (got '$cap')" ;;
esac
arch=${cap/./}
[ "$arch" -ge 80 ] || say "warning: compute $cap is older than sm_80; the tensor core kernels may not run"
say "building kernels for sm_$arch (compute $cap)"

[ -e "$bin/blood_cpp" ] && [ ! -e "$manifest" ] &&
  die "$bin/blood_cpp exists but no manifest does: move it aside, or pick another --prefix"

# ---- build, selfcheck, install -------------------------------------------------------------

lock=${HEAVY_LOCK:-}

if [ "$fetch" = 1 ]; then # locked dependencies, not a toolchain
  would "blood pkg fetch"
  [ "$dry" = 0 ] && heavy blood pkg fetch
fi
would "BC_ARCHS=$arch bash tools/build_cuda.sh"
BC_ARCHS=$arch
export BC_ARCHS
[ "$dry" = 0 ] && heavy bash tools/build_cuda.sh
for entry in bcpp.main:blood_cpp llama_blood_server.main:llama-blood-server; do
  would "blood build ${entry%%:*} --release -o ${entry#*:}"
done
if [ "$dry" = 0 ]; then
  heavy blood build bcpp.main --release -o blood_cpp
  heavy blood build llama_blood_server.main --release -o llama-blood-server
fi
would "./blood_cpp selfcheck"
if [ "$dry" = 0 ]; then
  wait_vram 1500
  heavy ./blood_cpp selfcheck
fi
would "install blood_cpp and llama-blood-server into $bin"
if [ "$dry" = 1 ]; then
  say "dry run: nothing changed"
  exit 0
fi

mkdir -p "$bin" "$lib"
stage=$(mktemp -d "$lib/.stage.XXXXXX")
trap 'rm -rf "$stage"' EXIT
cp blood_cpp llama-blood-server "$stage/"
chmod 755 "$stage/blood_cpp" "$stage/llama-blood-server"
# Hashes first, so an interrupted run still leaves a manifest that names what is live.
tmpm=$(mktemp "$lib/.list.XXXXXX")
{
  for f in blood_cpp llama-blood-server; do
    printf '%s\tbin/%s\n' "$(sha256sum "$stage/$f" | cut -d' ' -f1)" "$f"
  done
} >"$tmpm"
for f in blood_cpp llama-blood-server; do
  cp "$stage/$f" "$bin/.$f.new.$$"
  mv -f "$bin/.$f.new.$$" "$bin/$f" # rename within the same directory
done
mv -f "$tmpm" "$manifest"
rm -rf "$stage"
trap - EXIT
say "installed blood_cpp and llama-blood-server into $bin"
case :$PATH: in
*:"$bin":*) ;;
*) say "note: $bin is not on PATH; add it, e.g. export PATH=\"$bin:\$PATH\"" ;;
esac
say "try: $bin/blood_cpp selfcheck"
