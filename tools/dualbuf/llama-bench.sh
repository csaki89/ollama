#!/usr/bin/env bash
# llama-bench of the image (the dual-buffer llama.cpp) with the image's ROCm backend. Every argument goes to llama-bench, e.g.
#   docker exec <CONTAINER> /usr/lib/ollama/dualbuf-test/llama-bench.sh -m <MODEL.gguf> -p 512 -n 64
# The model of the app: the blob of its GGUF under <OLLAMA_MODELS>/blobs (ollama show --modelfile <name> names it in FROM).
# The expert cache and the zones take their settings from the environment as in the app (LLAMA_EXPERT_CACHE*, ...).
set -eu
export LD_LIBRARY_PATH="/usr/lib/ollama/rocm_v10:/usr/lib/ollama:${LD_LIBRARY_PATH:-}"
export GGML_BACKEND_PATH="${GGML_BACKEND_PATH:-/usr/lib/ollama/rocm_v10/libggml-hip.so}"
exec /usr/lib/ollama/llama-bench "$@"
