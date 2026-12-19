#!/usr/bin/env bash
# rocprofv3 of the image's ROCm (rocprofiler-sdk, under /usr/lib/ollama/rocprof), with the image's HIP runtime.
# Every argument goes to rocprofv3. Examples, in the running app container:
#   kernel trace and per-kernel statistics of llama-bench (one token at a time, the backend of the image):
#     docker exec <CONTAINER> /usr/lib/ollama/dualbuf-test/rocprofv3.sh --kernel-trace --stats --output-format csv \
#       -d /tmp/prof -- /usr/lib/ollama/dualbuf-test/llama-bench.sh -m <MODEL.gguf> -p 0 -n 32
#   the same for a runner the app starts: start the app's process tree under it instead (OLLAMA_HOST on another port)
# Output: the directory given with -d (default: the current one); the statistics files end in _stats.csv.
set -eu
P=/usr/lib/ollama/rocprof
[ -d "$P" ] || { echo "no rocprofiler-sdk in this image ($P)" >&2; exit 1; }
export ROCM_PATH="$P"
export LD_LIBRARY_PATH="$P/lib:/usr/lib/ollama/rocm_v10:/usr/lib/ollama:${LD_LIBRARY_PATH:-}"
# the ggml HIP backend for the profiled llama-bench / llama-server
export GGML_BACKEND_PATH="${GGML_BACKEND_PATH:-/usr/lib/ollama/rocm_v10/libggml-hip.so}"
R="$P/bin/rocprofv3"
if head -c 2 "$R" | grep -q '#!'; then
    exec python3 "$R" "$@"
fi
exec "$R" "$@"
