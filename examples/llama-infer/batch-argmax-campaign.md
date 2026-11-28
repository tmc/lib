# BatchArgmax optimizer workload

Use the Linux llama-infer binary from the same checkout as serving. The
controlled workload uses two width-one launches with the serving launch
contract. The first input has a unique maximum at the final token. The second
ties that maximum with an earlier token. Both launches check the exact token.

```sh
llama-infer batch-argmax-campaign -oracle -vocab 128256
```

Prepare the stock module for the diagnostic pilot under one inherited GPU
lease, with the assigned physical GPU UUID as the only visible device.
Check the baseline CUBIN and PTX with cudavet and retain its gate receipt.

```sh
llama-infer batch-argmax-campaign -vocab "$VOCAB" \
  -prepare-dir "$WORK/pilot" -prepare-baseline-only
```

Run the stock module as the target of the approved single-pass diagnostic
capture. Forward the inherited process group to the target. The pilot uses
one audited CUBIN digest. The scored campaign uses both arm digests.

```sh
cudaprof capture "${diagnostic_capture_flags[@]}" --process-group=inherited \
  -o "$WORK/pilot.pprof" -- \
  llama-infer batch-argmax-campaign -vocab "$VOCAB" -cubin "$WORK/pilot/base.cubin" \
    -pilot-baseline-sha256 "$PILOT_BASE_SHA" -output-digest-file "$WORK/output.sha256"
cudaprof kernel trial -kernel BatchArgmax -arch "$ARCH" \
  -module-sha256 "$PILOT_BASE_SHA" "$WORK/pilot.pprof" > "$BASE_REPORT"
```

After the baseline diagnostic recommends raising occupancy, choose and
review the register cap. Emit the full replacement CUDA source without
opening a device. The one kernel-local qualifier lowers to a PTX register
cap. Review the emitted diff against the embedded production source.
[CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#maximum-number-of-registers-per-thread)

```sh
llama-infer batch-argmax-campaign -emit-candidate-source -max-registers "$REGISTERS" \
  > "$CANDIDATE_SOURCE"
```

Using the assigned physical GPU UUID as the only visible device and an
inherited GPU lease, prepare both native modules from the embedded full
serving source and the reviewed full replacement source:

```sh
llama-infer batch-argmax-campaign -vocab 128256 \
  -prepare-dir "$WORK/argmax" -candidate-source "$CANDIDATE_SOURCE"
```

A successful preparation retains the full source, NVRTC PTX and CUBIN for
both arms. Compare the repeated baseline PTX and CUBIN with the exact
pilot artifacts before reusing its diagnostic report. The receipt records the exact digests, compiler/device identity
and target. Use those same CUBINs in the campaign and review them against
the serving manifest. A failed preparation has no receipt.

For each arm the campaign command replaces only the CUBIN argument. Supply
the two independently reviewed bare SHA-256 digests to both commands and
the same output-digest path. Compare stdout against the oracle.

```sh
llama-infer batch-argmax-campaign -vocab 128256 \
  -cubin "$WORK/argmax/base.cubin" -artifact-sha256s "$BASE_SHA,$TARGET_SHA" \
  -output-digest-file "$WORK/output.sha256"
```

The workload emits two NVTX shape markers and, when requested by cudaprof,
binds a completion marker to the capture session and executable after CUDA
synchronization. Use counter-free timing capture, separate single-pass
diagnostics and the independent site verifier before planned evaluation.
Require `--process-group=inherited` for every timing and diagnostic capture.
The outer GPU lease owner controls process-group cleanup, and the workload
checks both ancestry and group membership. A capture in the default new
group refuses before CUDA work. Retain external process and lease closure.

Pass both original compiler artifacts and the compilation receipt to
`cudavet evaluate propose`. Its candidate PTX must normalize to the exact
register-only proposal. If the compiler changed any other parsed PTX
structure, stop and retain that refusal. Use the raw retained baseline PTX
in the baseline request and the raw retained target PTX and CUBIN in the
evaluation request.

```sh
cudavet evaluate propose -request "$BASE_REQUEST" -kernel-report "$BASE_REPORT" \
  -max-registers "$REGISTERS" -baseline-cubin "$WORK/argmax/base.cubin" \
  -compiled-candidate-ptx "$WORK/argmax/target.ptx" \
  -compiled-candidate-cubin "$WORK/argmax/target.cubin" \
  -compiler-receipt "$WORK/argmax/receipt.json" \
  -- -stamp-file "compiler_receipt=$WORK/argmax/receipt.json" "${campaign_args[@]}"
```

The campaign still verifies the exact loaded CUBIN and separately retained
diagnostic capture for each arm. Keep the reviewed production kernel receipt
for admission and qualify request continuity separately.

## Create the separate serving kernel receipt

With the same production-width vocabulary and verified artifacts, run
the receipt command under the externally inherited GPU lease on the
assigned device. Use an unprofiled process. Keep both output files.

```sh
llama-infer batch-argmax-receipt -vocab "$VOCAB" \
  -base "$WORK/argmax/base.cubin" -candidate "$WORK/argmax/target.cubin" \
  -artifact-sha256s "$BASE_SHA,$TARGET_SHA" -out-dir "$WORK/kernel-review"
```

The command checks both loaded artifacts against the exact serving launch
contract, verifies unique and tied maxima against the CPU oracle, and times
each arm on the same CUDA stream using randomized paired event intervals.
It returns nonzero on a refused prerequisite, mismatch, or failed timing
gate. The raw trials retain arm order, fixture index and observed intervals.
The kernel receipt binds those results to the CUBINs and ABI. Independent
review must check the raw trials and kernel receipt alongside the sealed
optimizer attempt before signing deployment authorization.

```sh
cudavet evaluate deployment-authorization "${ledger_seal[@]}" \
  -kernel-receipt "$WORK/kernel-review/kernelreceipt.json"
```

## Prepare the exact serving stage

Use the deployment reviewer’s canonical kernel receipt and compiler pins
on the same Linux architecture and with the compiler and CUDA toolkit
intended for serving. Use an approved toolchain and toolkit kept immutable
through preparation and serving rebuild. The direct input hashes cover the
compiler executable, primary CUDA header and link stub. The site reviewer
must also account for the compiler's helper programs, linker, and transitive
headers. This step compiles the production stage wrapper
twice, keeps both generations and compiler logs, and emits the digest only
when the shared-object bytes agree. It does not load either library.

```sh
llama-infer prepare-batch-argmax-stage \
  -kernel-receipt "$WORK/kernel-review/kernelreceipt.json" \
  -kernel-receipt-sha256 "$REVIEWED_KERNEL_RECEIPT_SHA" \
  -compiler "$REVIEWED_STAGE_CC" -compiler-sha256 "$REVIEWED_STAGE_CC_SHA" \
  -cuda-toolkit "$REVIEWED_CUDA_TOOLKIT" -build-dir "$STAGE_BUILD_DIRECTORY" \
  > "$WORK/stage-build.json"
```

Review the output and use its `vocab_size`, `stage_sha256`, `stage_compiler`,
`stage_build_directory`, and `cuda_toolkit` in the production v2 manifest.
Both pins use the `sha256:` prefix. Keep the same pinned kernel receipt and
an independently signed optimizer deployment authorization for that receipt.
The preparation JSON records direct compiler, CUDA header and link stub
inputs and exact stage bytes. Serving rebuilds the wrapper and rechecks the
digest and the ABI witness during admission.

## Compose the reviewed optimizer manifest

Use the independent deployment reviewer’s signature and trusted allowed
signers, along with independent pins for the exact stage build JSON and
reviewed full candidate CUDA source. The composer verifies their linkage
to the kernel receipt and writes the unsigned v2 manifest to stdout.

```sh
llama-infer prepare-batch-argmax-manifest \
  -stage-receipt "$WORK/stage-build.json" -stage-receipt-sha256 "$REVIEWED_STAGE_BUILD_SHA" \
  -candidate-source "$WORK/candidate.cu" -candidate-source-sha256 "$REVIEWED_SOURCE_SHA" \
  -kernel-receipt "$WORK/kernel-review/kernelreceipt.json" \
  -optimizer-authorization "$DEPLOYMENT_AUTHORIZATION" -optimizer-signature "$DEPLOYMENT_AUTHORIZATION.sig" \
  -optimizer-allowed-signers "$DEPLOYMENT_ALLOWED_SIGNERS" -optimizer-principal "$DEPLOYMENT_PRINCIPAL" \
  > "$WORK/manifest-v2.json"
```

Obtain the operator’s reviewed pin for those exact manifest bytes before
using them with `-serve-batch-argmax-manifest-sha256`. Serving independently
verifies the deployment signature and actual GPU, recompiles both pinned
artifacts, and applies its normal admission checks.

## Paired-load recipe

For a reviewed one-CTA BatchArgmax latency hotspot, emit the exact source
recipe with the regular CPU-only source emitter:

```sh
llama-infer batch-argmax-campaign -emit-candidate-source \
  -source-recipe batch-argmax-paired-load-v1 > candidate.cu
```

Compile the full source with the standard campaign preparation and supply
its paired compiler receipt. The recipe retains the 256-thread block,
four arguments and original block reduction. Its second load is guarded
by the vocabulary length. Host C++ tests exercise the exact scan bodies
and tie behavior. CPU disassembly establishes instruction shape.
Actual load overlap, token parity and performance require native evidence.

Before authorizing a source policy, independently replay the original raw
limiter and PC captures and verify both separately closed scopes. Set
the policy's `recipe` to `batch-argmax-paired-load-v1` and `site` to the
reviewed source file basename and line. Include bare SHA-256 fields
`baseline_source_sha256`, `baseline_ptx_sha256`,
`baseline_cubin_sha256`, `kernel_report_sha256`, `stall_map_sha256`
and `compiler_receipt_sha256`. The gate request must include the stock
PTX, CUBIN and the independently pinned stock NVRTC and disassembler
evidence.

```sh
cudavet evaluate propose -request stock-gate.json \
  -kernel-report baseline.report.json -stall-map baseline.stallmap.json \
  -baseline-source base.cu -source-policy paired-load-policy.json \
  -compiled-candidate-ptx target.ptx -compiled-candidate-cubin target.cubin \
  -compiler-receipt receipt.json -- [reviewed campaign arguments]
```

For evaluation, use the candidate PTX/CUBIN and independently pinned
paired compiler receipt and disassembler in the request. The signed
plan binds the source recipe and exact compiler output. Promotion also
requires independent site-window verification, exact output parity,
clean ABBA timing and separately replayed matched PC captures showing
consistently lower long-scoreboard share. The PC captures for different
variants, timing and range-counter captures have separate identities.

An independent reviewer can replay `cudaprof campaign-evidence` without
site flags to obtain a review-only bench. Run
`cudavet evaluate paired-evidence-digest BENCH` on those reviewed bytes.
The approved site verifier must authenticate the reviewed evidence and
emit a JSON object on stdout with schema `cudaprof-site-paired-load/v1`
and fields `campaign_sha256`, `plan_sha256`, `gpu_uuid` and
`paired_load_evidence_sha256`. It must source the last field from the
independently reviewed site receipt. Its exit status alone cannot
authorize this recipe. Use the approved verifier during final bench
export and evaluation. The projection excludes verifier and receipt
tags, so both exports must have the same review digest.
