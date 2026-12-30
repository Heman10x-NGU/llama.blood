#!/usr/bin/env bash
# Downloads the PR 3A models into models/ and checks their SHA-256. Files already there are kept.
# Run from the repo root: bash tests/fetch_models_v2.sh   (about 8.5 GB)
# With the argument mistral, downloads only the Mistral model (7.5 GB, Apache 2.0) instead.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models

get() { # get FILE SHA256 HF_REPO HF_FILE [REVISION]
  local f="models/$1" sum="$2" url="https://huggingface.co/$3/resolve/${5:-main}/$4"
  if [ ! -s "$f" ]; then
    curl -fL --retry 5 --no-progress-meter -C - -o "$f.part" "$url"
    echo "$sum  $f.part" | shasum -a 256 -c - || { echo "wrong checksum: $f.part"; exit 1; }
    mv "$f.part" "$f"
  else
    echo "$sum  $f" | shasum -a 256 -c - || { echo "wrong checksum: $f"; exit 1; }
  fi
}
if [ "${1:-}" = mistral ]; then
  get nemo-12b-q4_k_m.gguf 7c1a10d202d8788dbe5628dc962254d10654c853cae6aaeca0618f05490d4a46 bartowski/Mistral-Nemo-Instruct-2407-GGUF Mistral-Nemo-Instruct-2407-Q4_K_M.gguf a2dd64a0a76ea1bdb2bb6ab6fa5496b003c7c908
  exit
fi
get qwen3-0.6b-q4_k_m.gguf ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a unsloth/Qwen3-0.6B-GGUF Qwen3-0.6B-Q4_K_M.gguf
get qwen3-0.6b-q8_0.gguf 9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031 Qwen/Qwen3-0.6B-GGUF Qwen3-0.6B-Q8_0.gguf
get qwen3-4b-q4_k_m.gguf 7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5 Qwen/Qwen3-4B-GGUF Qwen3-4B-Q4_K_M.gguf
get l31-8b-q4_k_m.gguf 7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c bartowski/Meta-Llama-3.1-8B-Instruct-GGUF Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
