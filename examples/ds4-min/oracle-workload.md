# Oracle workload measurement

`TestOracleWorkload` in oracle_workload_bench_test.go calls production
`EvalBatch` and `Eval` directly. It measures a fresh runtime's first 2048-token
prefill at context 65665, followed by exactly 128 greedy non-EOS decode steps.
It does not add a chat template, BOS, warm pass, text rendering or text output.

The normal ds4-min CLI is a different workload: it wraps the prompt, stops on
its stop-token set and times decoding and output. This harness excludes only the
model's EOS ID and resolves ties to the lowest ID. Its selector checks finite
values, which adds host-side validation inside the overall generation window.
First and steady token times exclude selection, as in ds4-bench. Prefill and
final full-logit hashing is outside the measured windows.

## Required inputs

Set:

- DS4_ORACLE_WORKLOAD_GATE=1
- DS4_MODEL
- DS4_ORACLE_WORKLOAD_BACKEND, cuda or metal
- DS4_ORACLE_WORKLOAD_PROMPT, the raw prompt text
- DS4_ORACLE_WORKLOAD_TOKENS, a JSON corpus of at least 2048 IDs
- DS4_ORACLE_WORKLOAD_DIR, a nonexistent output directory
- DS4_ORACLE_WORKLOAD_TOKENIZER_RECEIPT, the tokenizer discrepancy receipt

The first 2048 IDs must match the registered oracle token hash below.

The port is evaluated on the oracle's tokenization, which its own tokenizer
would not produce. This is a numerical workload measurement, not a claim that
the two front ends agree. The first tokenizer discrepancy is at token 904: the
pinned C tokenizer treats non-ASCII punctuation as letter-like.

The registered 2048-ID prefix SHA-256 is
`5fdf3b77e31c5cd253345ba1f8c4100e9f0b55eff30a1a5ed3029fb524c80380`
(`oracleWorkloadTokenHash`), over exactly 8192 bytes of little-endian uint32
IDs. It comes from the pristine b0a147a CPU token dump of promessi_sposi.txt.
All 21 recognized special markers and NUL are absent, so that dump follows the
benchmark's raw BPE path. The harness rejects a different prefix before runtime
creation and records the binary prefix, encoding, count and hash separately
from the original JSON file hash.

## Outputs

identity.json binds the host and backend, model and executable hashes, prompt,
corpus, context and lifecycle, the tokenizer discrepancy receipt path and hash,
and the EOS provenance (a vocabulary lookup in the bound model). result.json
holds the generated IDs, timing windows and full prefill and final float32
logit hashes. COMPLETE is written only after runtime Close succeeds and the
results are written.

Before interpreting rates, require COMPLETE, 2048 prefill tokens, 128 generated
IDs, positive finite durations and valid identities. A plain package PASS can
mean the test skipped; check that TestOracleWorkload actually ran, for example
with `go test -json`. One observation cannot establish statistical parity.

The measured port receipts are `oracleWorkloadPrefillLogitsSHA256` and
`oracleWorkloadFinalLogitsSHA256`. For the separate 2048+2 token-file check,
see [prompt-tokens.md](prompt-tokens.md).

Model-free controls (TestOracleWorkloadContract, TestOracleWorkloadFailures,
TestOracleWorkloadTokenEncoding) cover exact prefix, calls and positions, EOS
exclusion, ties, timing windows, invalid inputs, non-finite and wrong-length
logits, and runtime errors.

## Oracle reference measurements

Two single-repetition oracle references, with passing load checks before and
after. These are oracle measurements, not port results or evidence of parity.

| Backend and platform | Prefill tokens/s | Generation tokens/s |
| --- | ---: | ---: |
| CUDA, GB10 | 661.18 | 17.73 |
| Metal, M4 Max | 310.54 | 28.59 |

Both use 2048 prefill tokens, 128 generated tokens, context 65665 and prefill
capacity 4096. Both use b0a147a plus a compatibility patch, not pristine
b0a147a; the patched `ds4.c` hash is
`2403b881be7adbdb50f5901aabe2a08f35e7b34ed09f5b57f1b608843894393b`.
The backend implementations and binaries differ. The model hash is
`ca22ae2f838e14077c22bc1c1417b71b45b5e5a3687bd96c2ac6e17fdb6261c0` on both.

The Metal run had an additional input-capture patch and recorded the consumed
prefix with the registered hash. The CUDA input binding comes from a separate
token dump and source review, not a capture inside the timed process, so do
not describe the two input-binding methods as identical. One repetition per
backend establishes neither statistical significance nor a port-to-oracle
ratio.
