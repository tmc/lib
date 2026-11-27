# Evaluate a retained hill-climb step

```sh
cudaprof hillclimb -cohort sm_121a -kernel my_kernel -launch launch.json \
  -base base.cubin -candidate candidate.cubin \
  -evidence step.json -ledger sm_121a.jsonl
```

Start with the workload's approved launch contract in `launch.json`. Stage 1
checks both CUBINs with the same kernel name and contract, and compares their
parameter descriptors. Stage 1 decodes the checked bytes with native ISA
tables or host nvdisasm. An invalid candidate or byte-identical pair stops here,
before opening `step.json`. A missing `-evidence` is also useful when checking
the static gate independently.

The Stage 2 input is a `cudaprof-hillclimb-evidence/v1` JSON object:

- `schema` is `cudaprof-hillclimb-evidence/v1` and `cohort` is the requested
  architecture.
- `receipt` is the full `kernelreceipt/v0` object. It identifies both CUBINs
  and the launch contract and must pass the standard static, device parity, and
  paired timing checks with the standard interleaved PCG64 timing protocol.
  The evaluator records the SHA-256 of the canonical
  receipt encoding so it can be joined to hot-swap admission.
- `abba_wall_ns` and `aa_wall_ns` supply 6–100 blocks each. A block contains
  `A1`, `B1`, `B2`, and `A2` wall times in nanoseconds, in execution order.
  From a retained `cudaprof campaign`, take `wall_ns` from the ordinary runs
  in each qualified block. The stored arm names C1, G1, G2 and C2 correspond
  to the four fields in that order. Use a separate same-protocol reference
  against reference campaign for the A/A noise floor. Keep the underlying
  outputs and campaign receipts with the evidence. The evaluator judges
  these wall measurements independently from the isolated timing in the kernel
  receipt.
- `base` and `candidate` each have a `cubin_sha256` string in
  `sha256:<64 lowercase hex digits>` form, `verdicts` containing 2–100
  repeated limiter verdict objects, and a `stallmap` containing a v1 stall
  map with the CUBIN digest, named kernel, device, and architecture. Use
  profiling runs of the checked binaries for the corresponding arm.

A promotion needs a wall-time win in both pairs of every A/B block, above the
A/A floor and passing the sign test. Repeated limiter verdicts must agree on a
bottleneck shift, with a decrease in the old limiter score beyond repeat noise.
The hottest baseline stall reason must also be less frequent as a share of
total candidate PC samples. Timing equality or insufficient evidence yields
`promoted: false` with a dead-end reason.

The command appends one JSON object and prints it on stdout for either verdict.
Keep a ledger per cohort. The evaluator launches no GPU work and its
`evaluator_gpu_seconds` measures its own cost. Device results in Stage 2 are
imported evidence. The evaluator checks content consistency without becoming
the authority for the capture, experiment, or serving activation.
