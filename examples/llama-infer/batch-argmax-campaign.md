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
