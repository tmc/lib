#!/usr/bin/env bash
# Run as the payload of an exclusive GB10 lease with a zero-app exit check.
set -euo pipefail

if [[ $# != 5 ]]; then
    printf 'usage: %s MODEL SERVER TEST_BINARY CUPTI_AGENT NEW_RECEIPT_DIR\n' "$0" >&2
    exit 2
fi
model=$1
server=$2
tests=$3
agent=$4
out=$5
prompt='Write a detailed technical tutorial on cache replacement algorithms, with examples in Python and C. Start with section one and continue into implementation details.'
mkdir "$out"

require_idle() {
    local apps
    apps=$(nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader)
    if [[ -n ${apps//[[:space:]]/} ]]; then
        printf 'compute apps present:\n%s\n' "$apps" >&2
        return 1
    fi
}

require_room() {
    require_idle
    free -h
    awk '/^MemAvailable:/ {ok=$2>=40*1024*1024} END {exit !ok}' /proc/meminfo || {
        printf '%s\n' 'less than 40 GiB available for the 27B FP8 checkpoint' >&2
        return 1
    }
}

sha256sum "$server" "$tests" "$agent" "$(command -v cudaprof)" "$(command -v cudavet)" \
    "$model/config.json" "$model/model.safetensors.index.json" > "$out/input.sha256"
require_idle
QWEN35_LIVE_SELFOPT=1 "$tests" -test.v -test.count=1 -test.timeout=4m \
    -test.run '^TestSelfOptNativeGraph$' > "$out/native-graph-test.log" 2>&1
grep -q '^--- PASS: TestSelfOptNativeGraph ' "$out/native-graph-test.log"

common=(-model "$model" -max-batch 1 -graph=true -parity -prompt "$prompt" -max-tokens 64)
require_room
cudaprof capture --inject "$agent" --observe-isolation --graph-trace=node \
    --launch-manifest --finalize=exit-group -o "$out/baseline.pprof" -- \
    "$server" "${common[@]}" > "$out/capture.stdout" 2> "$out/capture.stderr"
cudaprof advise --format=json -limit 100 "$out/baseline.pprof" > "$out/baseline-advice.json"

parity_arm() {
    local arm=$1
    shift
    require_room
    "$server" "${common[@]}" "$@" > "$out/$arm.json" 2> "$out/$arm.stderr"
}

parity_arm A1
parity_arm B1 -self-opt-advice "$out/baseline-advice.json"
parity_arm B2 -self-opt-advice "$out/baseline-advice.json"
parity_arm A2 -self-opt-advice ''
require_idle
sha256sum --check "$out/input.sha256"
QWEN35_SELFOPT_RECEIPT="$out" "$tests" -test.v -test.count=1 \
    -test.run '^TestSelfOptLifecycleReceipt$' | tee "$out/lifecycle.log"
