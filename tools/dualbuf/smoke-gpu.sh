#!/usr/bin/env bash
# The GPU smoke test of the image (docs/DECISIONS.md 156), on the machine with the card, in the running app container:
#   docker exec <CONTAINER> /usr/lib/ollama/dualbuf-test/smoke-gpu.sh -m <MODEL.gguf>
# 1. llama-bench in the runner's ROCm environment (llama-bench.sh: the config's per-card gfx override) on the ROCm device, the
#    size the app runs: a 3000-token prompt in one ubatch and a generation, both measured (t/s > 0) on a ROCm backend, no
#    out-of-memory, the expert cache on (its size and the generation's path in the run's summary), the prompt staged in one
#    ubatch;
# 2. the op profile of a generated token and a prompt batch (the expert cache on as in the app): the ops timed on the device;
# 3. rocprofv3: a kernel trace of a short generation, summarized by kernel category.
# Exit 0 if every step passed. Every step places the model as the app does (LLAMA_BENCH_EXPERT_CACHE=1, -lm none: a MoE model's
# experts in host memory, the expert cache on the device), so a MoE model larger than the card runs too.
set -u
export LLAMA_BENCH_EXPERT_CACHE="${LLAMA_BENCH_EXPERT_CACHE:-1}"
T=$(dirname "$(readlink -f "$0")")
M=""
while [ $# -gt 0 ]; do
    case "$1" in
        -m) M=$2; shift 2 ;;
        *) echo "smoke-gpu.sh: unknown argument $1" >&2; exit 2 ;;
    esac
done
[ -n "$M" ] || { echo "usage: smoke-gpu.sh -m <MODEL.gguf>" >&2; exit 2; }
O=$(mktemp -d /tmp/dualbuf-smoke.XXXXXX)
fail=0
step() { echo "== $1"; }
ok()   { echo "PASS: $1"; }
bad()  { echo "FAIL: $1"; fail=1; }

step "1. llama-bench on the ROCm device (a 3000-token prompt in one ubatch, the expert cache)"
if "$T/llama-bench.sh" -m "$M" -ngl 99 -lm none -p 3000 -n 16 -b 3000 -ub 3000 -r 1 -o json >"$O/bench.json" 2>"$O/bench.err"; then
    grep -E "llama-bench.sh:|expert cache: [0-9]+ of|expert cache: off|the prompt of|prompt's staging area" "$O/bench.err" || true
    grep -E "summary:" "$O/bench.err" | tail -2 | sed -e 's/^.*summary: /  summary: /' | cut -c1-400
    if grep -qE "expert cache: [0-9]+ of [0-9]+ MoE layers" "$O/bench.err" && ! grep -q "expert cache: off" "$O/bench.err" &&
       grep -qE "summary: .*cache [1-9][0-9]* MiB; generation on the (split|stream) path" "$O/bench.err"; then
        ok "the expert cache is on"
    else
        bad "the expert cache is not on ($O/bench.err)"
    fi
    if grep -qE "the prompt of 3000 tokens in ubatches of 3000 tokens \(1 ubatches" "$O/bench.err" &&
       grep -qE "3000 tokens staged in 1 ubatches" "$O/bench.err"; then
        ok "the prompt staged in one ubatch"
    else
        bad "the prompt was not staged in one ubatch ($O/bench.err)"
    fi
    if python3 - "$O/bench.json" <<'EOF'
import json, sys
runs = json.load(open(sys.argv[1]))
good = [r for r in runs if "ROCm" in r.get("backends", "") and r.get("avg_ts", 0) > 0]
for r in runs:
    print(f"  {r.get('backends')}: pp {r.get('n_prompt')} tg {r.get('n_gen')}: {r.get('avg_ts', 0):.1f} t/s")
sys.exit(0 if len(good) == len(runs) == 2 else 1)
EOF
    then ok "llama-bench measured on ROCm"; else bad "llama-bench: not two measured ROCm runs ($O/bench.json)"; fi
else
    grep -iE "out of memory|error" "$O/bench.err" | head -5; tail -20 "$O/bench.err"; bad "llama-bench did not run"
fi

step "2. the op profile (a generated token, a prompt batch)"
if LLAMA_OP_PROFILE=gen,prompt LLAMA_OP_PROFILE_SKIP=0 \
        "$T/llama-bench.sh" -m "$M" -ngl 99 -lm none -p 512 -n 4 -b 512 -ub 512 -r 1 >"$O/op.log" 2>&1; then
    grep -E "^op_profile: a (generated token|prompt batch) \(|prompt's staging area|expert cache: [0-9]+ of" "$O/op.log" || true
    if grep -qE "^op_profile: a generated token \(1 tokens\):.*device-timed [0-9.]*[1-9][0-9.]* ms" "$O/op.log" &&
       grep -qE "^op_profile: a prompt batch \([0-9]+ tokens\):.*device-timed [0-9.]*[1-9][0-9.]* ms" "$O/op.log"; then
        ok "the ops timed on the device"
    else
        bad "no device-timed op profile ($O/op.log)"
    fi
else
    tail -20 "$O/op.log"; bad "the profiled llama-bench did not run"
fi

step "3. rocprofv3 kernel trace"
if (eval "$(command -v ollama >/dev/null && ollama dualbuf-rocm-env 2>/dev/null)"; DUALBUF_ROCM_ENV=keep \
        "$T/rocprofv3.sh" --kernel-trace --output-format csv -d "$O/rocprof" -- \
        "$T/llama-bench.sh" -m "$M" -ngl 99 -lm none -p 0 -n 4 -r 1) >"$O/rocprof.log" 2>&1 &&
        python3 "$T/rocprof-summary.py" "$O/rocprof" --tokens 5 --top 10 >"$O/rocprof-summary.txt" 2>&1; then
    head -30 "$O/rocprof-summary.txt"
    ok "rocprofv3 traced the kernels"
else
    grep -iE "error|cannot open|not found" "$O/rocprof.log" | head -10
    cat "$O/rocprof-summary.txt" 2>/dev/null | head -5
    bad "rocprofv3 ($O/rocprof.log)"
fi

echo "== the logs: $O"
[ "$fail" = 0 ] && echo "smoke-gpu: PASS" || echo "smoke-gpu: FAIL"
exit $fail
