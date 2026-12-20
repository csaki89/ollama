#!/usr/bin/env bash
# The profile of a model on the image's ROCm backend (docs/DECISIONS.md 156): where the device time of a generated token and
# of a prompt goes, per op type, per node name and per split (the op profile of the dual-buffer llama.cpp: every op timed on
# the device by events, each split on its own), and the kernel trace of rocprofv3 by kernel category (no change to the run).
#   docker exec <CONTAINER> /usr/lib/ollama/dualbuf-test/profile.sh -m <MODEL.gguf> [-n 32] [-p 3000] [-o <DIR>] [-- <llama-bench args>]
# -n: generated tokens of the generation runs, -p: the prompt of the prompt runs (in one ubatch, as the app runs it), -o: the
# output directory (default /tmp/dualbuf-profile; its op-*.log and rocprof-* are overwritten). The expert cache is on as in
# the app (LLAMA_BENCH_EXPERT_CACHE=1; LLAMA_EXPERT_CACHE*, e.g. LLAMA_EXPERT_CACHE_EXEC=stream, from the environment).
# The same profile of the app's own runner: LLAMA_OP_PROFILE=gen,prompt in the app's environment (the first generated token
# and the first prompt batch of every request; the lines start with "op_profile:").
set -eu
T=$(dirname "$(readlink -f "$0")")
M="" N=32 P=3000 O=/tmp/dualbuf-profile
while [ $# -gt 0 ]; do
    case "$1" in
        -m) M=$2; shift 2 ;;
        -n) N=$2; shift 2 ;;
        -p) P=$2; shift 2 ;;
        -o) O=$2; shift 2 ;;
        --) shift; break ;;
        *) echo "profile.sh: unknown argument $1" >&2; exit 2 ;;
    esac
done
[ -n "$M" ] || { echo "usage: profile.sh -m <MODEL.gguf> [-n 32] [-p 3000] [-o <DIR>] [-- <llama-bench args>]" >&2; exit 2; }
mkdir -p "$O"
UB=$(( P < 4096 ? P : 4096 ))
[ "$UB" -ge 32 ] || UB=32

# the runner's ROCm environment once (the profiled processes do not run the discovery)
OLLAMA_BIN=$(command -v ollama || echo /bin/ollama)
envs=$("$OLLAMA_BIN" dualbuf-rocm-env 2>"$O/rocm-env.log") || { cat "$O/rocm-env.log" >&2; exit 1; }
eval "$envs"
export DUALBUF_ROCM_ENV=keep
export LLAMA_BENCH_EXPERT_CACHE="${LLAMA_BENCH_EXPERT_CACHE:-1}"
COMMON=(-m "$M" -ngl 99 -lm none -r 1)

echo "== op profile: a generated token ($O/op-gen.log)"
LLAMA_OP_PROFILE=gen LLAMA_OP_PROFILE_SKIP=1 "$T/llama-bench.sh" "${COMMON[@]}" -p 0 -n "$N" "$@" >"$O/op-gen.log" 2>&1 || { tail -20 "$O/op-gen.log"; exit 1; }
grep -E "^op_profile:|expert cache:|tg$N" "$O/op-gen.log" | grep -vE "by name:.*\(the rest\)" || true

echo "== op profile: a prompt of $P tokens in ubatches of $UB ($O/op-prompt.log)"
LLAMA_OP_PROFILE=prompt LLAMA_OP_PROFILE_SKIP=1 "$T/llama-bench.sh" "${COMMON[@]}" -p "$P" -n 0 -b "$UB" -ub "$UB" "$@" >"$O/op-prompt.log" 2>&1 || { tail -20 "$O/op-prompt.log"; exit 1; }
grep -E "^op_profile:|expert cache:|pp$P" "$O/op-prompt.log" || true

if [ -x "$T/rocprofv3.sh" ] && [ -d /usr/lib/ollama/rocprof ]; then
    echo "== rocprofv3 kernel trace: generation ($O/rocprof-gen)"
    rm -rf "$O/rocprof-gen" "$O/rocprof-prompt"
    "$T/rocprofv3.sh" --kernel-trace --output-format csv -d "$O/rocprof-gen" -- \
        "$T/llama-bench.sh" "${COMMON[@]}" -p 0 -n "$N" "$@" >"$O/rocprof-gen.log" 2>&1 || { tail -20 "$O/rocprof-gen.log"; exit 1; }
    python3 "$T/rocprof-summary.py" "$O/rocprof-gen" --tokens $(( N + 1 )) # the warmup token too
    echo "== rocprofv3 kernel trace: a prompt of $P tokens ($O/rocprof-prompt)"
    "$T/rocprofv3.sh" --kernel-trace --output-format csv -d "$O/rocprof-prompt" -- \
        "$T/llama-bench.sh" "${COMMON[@]}" -p "$P" -n 0 -b "$UB" -ub "$UB" "$@" >"$O/rocprof-prompt.log" 2>&1 || { tail -20 "$O/rocprof-prompt.log"; exit 1; }
    python3 "$T/rocprof-summary.py" "$O/rocprof-prompt" --tokens $(( 2 * P )) # the warmup prompt too
fi
