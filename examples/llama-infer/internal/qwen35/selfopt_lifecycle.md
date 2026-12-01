# Qualifying the Qwen35 self-opt lifecycle

Qwen35's `-self-opt-advice` defaults to empty. An explicit report enables the
experimental GB10 B=1, block-FP8 CUDA graph path for ordinary decode. It needs
timed, observed advice for the owned FP8 projection and refuses compile-only
and sample-only evidence. The engine builds the fixed candidate set, checks
the emitted PTX with ptxsync and CheckSync, and vets the exact assembled
cubin before loading it. Detached canaries require finite, nonzero inputs
and bitwise parity. Admission requires a paired gain above 1.02× and no
losing block. Confirmation and periodic retests restore the incumbent if
those checks stop holding. The graph execution and its weight buffers stay
owned by the serving engine.

Wave 24 timing identified this GEMV as the dominant kernel on the pinned FP8
checkpoint. The measured candidates did not sustain a win over the roughly
7 tok/s incumbent. Those observations are consistent with a bandwidth-bound
projection. The lifecycle harness qualifies install and rollback without
making a sustained performance or bandwidth-saturation claim.

## Native procedure

Build the server and native test binary from the same pinned source. From
the examples module, use:

```sh
go build -o "$bin/qwen35-serve" ./llama-infer/cmd/qwen35-serve
go test -c -o "$bin/qwen35-selfopt.test" ./llama-infer/internal/qwen35
```

On GB10, prepare the pinned CUDA 13.5 runtime, `ptxas`, `cudavet`,
`cudaprof`, and CUPTI injection library. Record the commit, checkpoint
snapshot, device and toolchain in the receipt. Execute the runner through
the canonical `gpu-lock` and a lease wrapper that checks zero foreign CUDA
compute apps before and after the payload, including on failure. The runner
also checks memory and zero compute apps before each checkpoint load.

```sh
bash llama-infer/internal/qwen35/selfopt_lifecycle.sh \
  "$model_snapshot" "$bin/qwen35-serve" "$bin/qwen35-selfopt.test" \
  "$cupti_agent" "$new_receipt_directory"
```

The native graph test first uses a small GPU fixture to check zero-canary
refusal and bitwise restoration after forced swaps of the vetted images.
The runner then captures the real B=1 parity workload and retains ABBA
timing, logs and 64-token sequences with omitted, enabled, enabled, and
explicitly empty advice flags on the same binary. The parity command uses
the serving engine's graph. All four arms must agree on the prompt tokens
and generated tokens. Both disabled arms must leave self-opt unentered.

The validator requires at least one real admission followed by an
automatic rollback on a losing timing block in the pinned checkpoint
runs. Forced fixture swaps do not satisfy that requirement. An uncaptured
lifecycle is HOLD even if the fixture passed. Report cold decode rates
separately from lifecycle qualification. The runner does not measure
steady-state HTTP throughput or prove a performance win.

Saved artifacts can be checked without CUDA:

```sh
QWEN35_SELFOPT_RECEIPT="$receipt_directory" go test -count=1 -v \
  -run '^TestSelfOptLifecycleReceipt$' ./llama-infer/internal/qwen35
```
