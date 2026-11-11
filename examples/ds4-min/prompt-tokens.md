# Checking a token-file workload

`ds4-min -prompt-tokens FILE` reads a JSON array of token IDs without chat
rendering or added special tokens. Parsing rejects empty arrays, nulls,
negative IDs, fractions, and trailing data. Argument parsing requires context
for the prompt and every requested token; after reading model metadata, the
command checks the IDs against the loaded tokenizer before opening the backend.

For the 2048-token fixture `testdata/oracle-workload-tokens2048.json` and two
generated tokens, `-ctx 2049` fails admission and `-ctx 2050` has exactly enough
capacity (TestPromptTokensConfigCapacity). Use the same context as the reference
run: changing context is a different workload configuration.

## Supplied logits expectations

`-expect-prefill-logits` and `-expect-final-logits` compare SHA-256 hashes of
finite float32 logits encoded as little-endian words. All float32 bits,
including signed zero, are preserved. There is no built-in expected hash or
tolerance. A mismatch returns an error and prints the measured hash. Malformed
or explicitly empty expectations are rejected during argument parsing.

```sh
# Run only under the current device owner's admission procedure.
./ds4-min -backend "$BACKEND" -model "$MODEL" -ctx 4096 \
  -prompt-tokens testdata/oracle-workload-tokens2048.json -tokens 2 \
  -expect-prefill-logits "$MEASURED_PREFILL_SHA256" \
  -expect-final-logits "$MEASURED_DECODE2_SHA256"
```

The prefill check runs after `session.Sync`. The final check runs after
generation and also requires exactly `-tokens` generated tokens, so an early
stop cannot satisfy final acceptance even if its logits match. Without the
final expectation, `-tokens` remains an upper limit and generation may stop
early.

With either check enabled, stderr records the resolved backend, model path,
context, requested count, prompt count and canonical token hash (little-endian
uint32 IDs), and each accepted token ID. The flags do not hash the model file or
establish device qualification. Keep the source revision, executable hash,
model hash, and profiler version with the expectations.

Do not substitute another workload's hashes for this 2048+2 run. The oracle
workload receipts `oracleWorkloadPrefillLogitsSHA256` and
`oracleWorkloadFinalLogitsSHA256` in oracle_workload_bench_test.go cover the
same 2048-token prefill but 128 further decodes (`oracleWorkloadDecode`), so
only the prefill hash is shared. Supply measured values from the matching
workload rather than changing constants after a mismatch.

The two decode positions, 2048 and 2049, precede the compressed indexer
transition at position 2051. A longer extension can test that boundary, but
needs its own final hash; it does not replace the two-token run.

## Capture and comparison

The Go `-cpuprofile`, `-trace`, and `-spans` flags can accompany the
expectations. Hashing and accepted-token logging add CPU work when checks are
enabled, so keep the flag set with the result and do not label these runs as
uninstrumented timing. Reported prefill and generation durations exclude their
trailing digest checks; generation includes accepted-token logging.

For Nsight, export SQLite and convert it with
[profile2trace](../x/cmd/profile2trace/README.md), which requires the
`-nsys-release`, `-nsys-build`, and `-nsys-clock` declarations. For a Metal
receipt, use its `-metal` input. Merging host and device sources requires
measured clock offsets; separate executions cannot be aligned into one capture
by matching their first interval.

Use `../x/cmd/profile2trace/check.sql` with the offline Perfetto trace processor
to compare source kernel counts with parsed slices and to inspect unfinished
slices and parser errors.
