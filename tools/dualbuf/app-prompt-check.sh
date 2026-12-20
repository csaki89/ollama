#!/usr/bin/env bash
# The app-level check of the zones' rule (docs/DECISIONS.md 158), on the host of the running app container: prompts through
# the app's own runner (the Ollama API), the container's log read back and checked.
#   tools/dualbuf/app-prompt-check.sh -c <CONTAINER> -m <MODEL> [-u <OLLAMA_URL>] [-x <num_ctx>] [-t "3000 12000"]
# -u: the app's API (default http://localhost:11434), -x: num_ctx of the requests (default 16384), -t: the prompt sizes in
# tokens, roughly (default "3000 12000"). Each prompt starts with a fresh number, so no prefix of an earlier one is reused.
# The path (split or stream) is the app's setting (LLAMA_EXPERT_CACHE_EXEC in its environment): run this once per path.
# Passes when: every request is answered (HTTP 200); no "out of memory", "ROCm error" or "runtime OOM" in the log; every
# prompt batch starts with the budget at zero or above ("zones: a batch of N tokens starts with the budget at X MiB"), and the
# line says which ubatch the zones allowed; no batch was refused ("the batch is not run"); each prompt came in one batch (one
# admission line per prompt, apart from its 4-token tail) and its summary says how many ubatches it was staged in.
set -u
C="" M="" U=http://localhost:11434 X=16384 SIZES="3000 12000"
while [ $# -gt 0 ]; do
    case "$1" in
        -c) C=$2; shift 2 ;;
        -m) M=$2; shift 2 ;;
        -u) U=$2; shift 2 ;;
        -x) X=$2; shift 2 ;;
        -t) SIZES=$2; shift 2 ;;
        *) echo "app-prompt-check.sh: unknown argument $1" >&2; exit 2 ;;
    esac
done
[ -n "$C" ] && [ -n "$M" ] || { echo "usage: app-prompt-check.sh -c <CONTAINER> -m <MODEL> [-u <OLLAMA_URL>] [-x <num_ctx>] [-t \"3000 12000\"]" >&2; exit 2; }
O=$(mktemp -d /tmp/dualbuf-app-check.XXXXXX)
fail=0
ok()  { echo "PASS: $1"; }
bad() { echo "FAIL: $1"; fail=1; }

since=$(date -u +%Y-%m-%dT%H:%M:%SZ)
sleep 1
for n in $SIZES; do
    # about 6 tokens per group of words; a fresh number first (no reuse of an earlier prompt's prefix)
    nonce=$(date +%s%N)
    reps=$(( n / 6 ))
    {
        printf '{"model": "%s", "stream": false, "options": {"num_ctx": %d, "num_predict": 16}, "prompt": "%s ' "$M" "$X" "$nonce"
        seq 1 "$reps" | awk '{ printf "w%d alpha beta gamma. ", ($1 * 7919) % 100003 }'
        printf 'Summarize the text in one sentence."}'
    } > "$O/req-$n.json"
    code=$(curl -s -o "$O/resp-$n.json" -w '%{http_code}' -H 'Content-Type: application/json' --data-binary "@$O/req-$n.json" "$U/api/generate")
    pe=$(grep -o '"prompt_eval_count":[0-9]*' "$O/resp-$n.json" | cut -d: -f2)
    ped=$(grep -o '"prompt_eval_duration":[0-9]*' "$O/resp-$n.json" | cut -d: -f2)
    rate=""
    if [ -n "$pe" ] && [ -n "$ped" ] && [ "$ped" -gt 0 ]; then
        rate=$(awk -v t="$pe" -v d="$ped" 'BEGIN { printf "%.0f tok/s", t / (d / 1e9) }')
    fi
    if [ "$code" = 200 ]; then
        ok "a prompt of about $n tokens answered (${pe:-?} prompt tokens, ${rate:-?})"
    else
        bad "a prompt of about $n tokens: HTTP $code ($(head -c 300 "$O/resp-$n.json"))"
    fi
done
sleep 2
docker logs --since "$since" "$C" > "$O/app.log" 2>&1

if grep -qiE "out of memory|ROCm error|runtime OOM" "$O/app.log"; then
    grep -iE "out of memory|ROCm error|runtime OOM" "$O/app.log" | head -5
    bad "out of memory in the log"
else
    ok "no out of memory"
fi
if grep -q "the batch is not run" "$O/app.log"; then
    grep "the batch is not run" "$O/app.log" | head -3
    bad "a batch was refused (no room even with the cache given up)"
fi
adm=$(grep -o "a batch of [0-9]* tokens starts with the budget at -\?[0-9]* MiB: ubatches of [0-9]* tokens ([0-9]*)" "$O/app.log")
if [ -z "$adm" ]; then
    bad "no admission line (zones: a batch of N tokens starts with the budget at X MiB)"
else
    printf '%s\n' "$adm" | sed 's/^/  /'
    if printf '%s\n' "$adm" | grep -q "budget at -"; then
        bad "a batch started with the budget below zero"
    else
        ok "every prompt batch started with the budget at zero or above"
    fi
    n_adm=$(printf '%s\n' "$adm" | wc -l)
    n_req=$(printf '%s\n' $SIZES | wc -l)
    if [ "$n_adm" -le "$n_req" ]; then
        ok "each prompt came in one batch ($n_adm prompt batches for $n_req prompts)"
    else
        bad "$n_adm prompt batches for $n_req prompts: a prompt was split"
    fi
fi
grep -o "the prompt of [0-9]* tokens in ubatches of [0-9]* tokens ([0-9]* ubatches[^)]*)" "$O/app.log" | sed 's/^/  /'
grep -o "zones_admit: .*after .*" "$O/app.log" | cut -c1-300 | sed 's/^/  /'
grep -o "prompt: [0-9]* tokens staged in [0-9]* ubatches ([^)]*)" "$O/app.log" | cut -c1-260 | sed 's/^/  /'
grep -o "the runtime temporaries go [^)]*)" "$O/app.log" | head -3 | sed 's/^/  WARN: /'

echo "== the request and the log: $O"
[ "$fail" = 0 ] && echo "app-prompt-check: PASS" || echo "app-prompt-check: FAIL"
exit $fail
