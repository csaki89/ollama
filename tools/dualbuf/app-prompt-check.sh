#!/usr/bin/env bash
# The app-level check of the zones' rule (docs/DECISIONS.md 158, 159), on the host of the running app container: prompts
# through the app's own runner (the Ollama API), the container's log read back and checked.
#   tools/dualbuf/app-prompt-check.sh -c <CONTAINER> -m <MODEL> [-u <OLLAMA_URL>] [-x <num_ctx>] [-t "3000 12000"] [-s <MODEL2>]
# -u: the app's API (default http://localhost:11434), -x: num_ctx of the requests (default 16384), -t: the prompt sizes in
# tokens, roughly (default "3000 12000"), -s: a second model loaded first by a short request (the multi-model case: it stays
# loaded while the prompts run). Each prompt starts with a fresh number, so no prefix of an earlier one is reused.
# The path (split or stream) is the app's setting (LLAMA_EXPERT_CACHE_EXEC in its environment): run this once per path.
# Passes when: every request is answered (HTTP 200); no "out of memory", "ROCm error", "runtime OOM", "beyond their booking",
# "Load failed" or failed device allocation in the log; every prompt batch starts with the budget at zero or above ("zones: a
# batch of N tokens starts with the budget at X MiB"), the line says which ubatch the zones allowed and that the arena of the
# runtime temporaries was reserved before the batch; no batch was refused ("the batch is not run"); each prompt came in one
# batch (one admission line per prompt, apart from its 4-token tail) and its summary says how many ubatches it was staged in.
set -u
C="" M="" U=http://localhost:11434 X=16384 SIZES="3000 12000" M2=""
while [ $# -gt 0 ]; do
    case "$1" in
        -c) C=$2; shift 2 ;;
        -m) M=$2; shift 2 ;;
        -u) U=$2; shift 2 ;;
        -x) X=$2; shift 2 ;;
        -t) SIZES=$2; shift 2 ;;
        -s) M2=$2; shift 2 ;;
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
if [ -n "$M2" ]; then
    # the second model first, loaded by a short request (it stays loaded: keep_alive), then the prompts of the first one
    code=$(curl -s -o "$O/resp-second.json" -w '%{http_code}' -H 'Content-Type: application/json' \
        -d "{\"model\": \"$M2\", \"stream\": false, \"keep_alive\": \"30m\", \"options\": {\"num_predict\": 8}, \"prompt\": \"Say hello.\"}" "$U/api/generate")
    if [ "$code" = 200 ]; then
        ok "the second model $M2 loaded and answered"
    else
        bad "the second model $M2: HTTP $code ($(head -c 300 "$O/resp-second.json"))"
    fi
fi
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

PAT="out of memory|ROCm error|runtime OOM|beyond their booking|Load failed|Malloc failed|failed to allocate|n_tokens = [0-9]+ > size = |failed to find free space in the KV cache|failed to find a memory slot"
if grep -qiE "$PAT" "$O/app.log"; then
    grep -iE "$PAT" "$O/app.log" | head -8 | cut -c1-300
    bad "out of memory, an allocation beyond the booking or a failed load in the log"
else
    ok "no out of memory, no allocation beyond the booking, no failed load"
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
    n_arena=$(grep -c "starts with the budget at [0-9]* MiB: .*an arena of [0-9]* MiB reserved before the batch" "$O/app.log")
    if [ "$n_arena" -ge "$(printf '%s\n' "$adm" | wc -l)" ]; then
        ok "every prompt batch had its temporaries booked and their arena reserved before it ran"
    else
        bad "a prompt batch without the arena of its temporaries in the admission line"
    fi
    # one rule for the allocations that follow the ubatch (docs/DECISIONS.md 161): the memory takes the batch's ubatch
    bad_mem=$(grep -o "starts with the budget at [0-9]* MiB: ubatches of [0-9]* tokens .*the memory's ubatch part [0-9.]* MiB (up to [0-9]* tokens)" "$O/app.log" |
        sed 's/.*ubatches of \([0-9]*\) tokens .*(up to \([0-9]*\) tokens)$/\1 \2/' | awk '$2 < $1' | wc -l)
    n_mem=$(grep -c "starts with the budget at [0-9]* MiB: .*the memory's ubatch part [0-9.]* MiB (up to [0-9]* tokens)" "$O/app.log")
    if [ "$n_mem" -lt "$(printf '%s\n' "$adm" | wc -l)" ]; then
        bad "a prompt batch without the memory's ubatch part in the admission line"
    elif [ "$bad_mem" -gt 0 ]; then
        bad "a prompt batch with an ubatch larger than its memory takes"
    else
        ok "every prompt batch's ubatch fits its memory (the memory's ubatch part booked with the others)"
    fi
    n_adm=$(printf '%s\n' "$adm" | wc -l)
    n_req=$(printf '%s\n' $SIZES | wc -l)
    if [ "$n_adm" -le "$n_req" ]; then
        ok "each prompt came in one batch ($n_adm prompt batches for $n_req prompts)"
    else
        bad "$n_adm prompt batches for $n_req prompts: a prompt was split"
    fi
fi
grep -o "the prompt of [0-9]* tokens in ubatches of [0-9]* tokens (.*" "$O/app.log" | cut -c1-520 | sed 's/^/  /'
# the memory's ubatch part (a SWA K/V) grown for a prompt and back in the generation
grep -o "the SWA K/V [0-9]* -> [0-9]* cells.*" "$O/app.log" | cut -c1-200 | head -8 | sed 's/^/  /'
grep -o "zones_admit: .*after .*" "$O/app.log" | cut -c1-300 | sed 's/^/  /'
grep -o "prompt: [0-9]* tokens staged in [0-9]* ubatches ([^)]*)" "$O/app.log" | cut -c1-260 | sed 's/^/  /'
grep -o "zones: a batch of [0-9]* tokens starts with the budget at .*" "$O/app.log" | cut -c1-420 | sed 's/^/  /'
grep -o "expert cache: a batch needs room.*" "$O/app.log" | cut -c1-260 | head -5 | sed 's/^/  /'
# the cache coming back after a prompt (docs/DECISIONS.md 160): the layers a prompt dropped, nothing else reallocated
grep -o "expert cache: the generation's compute buffer is smaller.*\|expert cache: generation: the prompt's staging area freed.*" "$O/app.log" | cut -c1-260 | head -6 | sed 's/^/  /'
grep -o "auto zones: the fit failed.*" "$O/app.log" | head -3 | sed 's/^/  WARN: /'
grep -o "auto zones: expert cache: .*" "$O/app.log" | head -2 | cut -c1-200 | sed 's/^/  /'
# the cache's growth after a prompt in the background (docs/DECISIONS.md 162): queued, then done while the answer runs
grep -o "[0-9]* MiB uploading in the background.*\|expert cache: the background upload done.*" "$O/app.log" | head -8 | cut -c1-200 | sed 's/^/  /'
# the margin the fit target keeps free, the admission's last step (without the cache)
grep -o "the margin gives [0-9]* MiB[^)]*)" "$O/app.log" | head -3 | sed 's/^/  /'
grep -o "the runtime temporaries go [^)]*)" "$O/app.log" | head -3 | sed 's/^/  ERROR: /'

echo "== the request and the log: $O"
[ "$fail" = 0 ] && echo "app-prompt-check: PASS" || echo "app-prompt-check: FAIL"
exit $fail
