#!/usr/bin/env bash
# llama-bench of the image (the dual-buffer llama.cpp) with the image's ROCm backend, in the ROCm environment Ollama gives a
# runner (docs/DECISIONS.md 156): `ollama dualbuf-rocm-env` runs the server's config load and ROCm discovery, so with a
# multi-model config each rocm card's gfx_override is its HSA_OVERRIDE_GFX_VERSION_<KFD node>, the global
# HSA_OVERRIDE_GFX_VERSION is dropped, and only the config's cards are visible. Every argument goes to llama-bench, e.g.
#   docker exec <CONTAINER> /usr/lib/ollama/dualbuf-test/llama-bench.sh -m <MODEL.gguf> -p 512 -n 64
# The model of the app: the blob of its GGUF under <OLLAMA_MODELS>/blobs (ollama show --modelfile <name> names it in FROM).
# The expert cache as the app places it: LLAMA_BENCH_EXPERT_CACHE=1 with -lm none (a prompt in one ubatch: -b and -ub its size); the
# cache's other settings from the environment as in the app (LLAMA_EXPERT_CACHE*); an op profile: LLAMA_OP_PROFILE=gen|prompt
# (LLAMA_OP_PROFILE_SKIP=1 leaves the warmup out).
# DUALBUF_ROCM_ENV=keep: the environment as given (no discovery). The run stops if llama-bench sees no ROCm device (it would
# measure the CPU); DUALBUF_BENCH_ALLOW_CPU=1 lets it run anyway.
set -eu
if [ "${DUALBUF_ROCM_ENV:-ollama}" != keep ]; then
    OLLAMA_BIN=$(command -v ollama || echo /bin/ollama)
    log=$(mktemp)
    if ! envs=$("$OLLAMA_BIN" dualbuf-rocm-env 2>"$log"); then
        grep -E " (WARN|ERROR) |level=(WARN|ERROR)|Error|dualbuf" "$log" >&2 || cat "$log" >&2
        rm -f "$log"
        echo "llama-bench.sh: no ROCm environment from Ollama's discovery (DUALBUF_ROCM_ENV=keep runs with the environment as given)" >&2
        exit 1
    fi
    grep -E "dualbuf-rocm-env:| (WARN|ERROR) |level=(WARN|ERROR)" "$log" >&2 || true
    rm -f "$log"
    eval "$envs"
    echo "llama-bench.sh: the runner's ROCm environment: $(printf '%s\n' "$envs" | sed -e 's/^export //' -e "s/'//g" | tr '\n' ' ')" >&2
fi
export LD_LIBRARY_PATH="/usr/lib/ollama/rocm_v10:/usr/lib/ollama:${LD_LIBRARY_PATH:-}"
export GGML_BACKEND_PATH="${GGML_BACKEND_PATH:-/usr/lib/ollama/rocm_v10/libggml-hip.so}"
B=/usr/lib/ollama/llama-bench
if [ "${DUALBUF_BENCH_ALLOW_CPU:-0}" != 1 ]; then
    devs=$("$B" --list-devices 2>/dev/null || true)
    if ! printf '%s\n' "$devs" | grep -qE '^[[:space:]]*ROCm[0-9]+'; then
        printf '%s\n' "$devs" >&2
        echo "llama-bench.sh: llama-bench sees no ROCm device: the numbers would be the CPU's (check the environment above;" \
            "DUALBUF_BENCH_ALLOW_CPU=1 runs anyway)" >&2
        exit 1
    fi
    printf '%s\n' "$devs" | grep -E '^[[:space:]]*ROCm[0-9]+' | sed 's/^[[:space:]]*/llama-bench.sh: device /' >&2
fi
exec "$B" "$@"
