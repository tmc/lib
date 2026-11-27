# BatchArgmax optimizer workload

Use the Linux llama-infer binary from the same checkout as serving. The
controlled workload uses two width-one launches with the serving launch
contract. The first input has a unique maximum at the final token. The second
ties that maximum with an earlier token. Both launches check the exact token.

```sh
llama-infer batch-argmax-campaign -oracle -vocab 128256
```

Using the assigned physical GPU UUID as the only visible device and an
inherited GPU lease, prepare both native modules from the embedded full
serving source and the reviewed full replacement source:

```sh
llama-infer batch-argmax-campaign -vocab 128256 \
  -prepare-dir "$WORK/argmax" -candidate-source "$CANDIDATE_SOURCE"
```

A successful preparation retains the full source, NVRTC PTX and CUBIN for
both arms. The receipt records the exact digests, compiler/device identity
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
The generated PTX used by the plan must be tied to the native CUBIN build.
Keep the separately reviewed production kernel receipt for admission and
qualify request continuity separately.
