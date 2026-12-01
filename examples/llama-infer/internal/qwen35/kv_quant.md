# Qwen35 KV cache formats

The Qwen35 server defaults to `-kv-quant=bf16`. The opt-in FP4 formats
`nvfp4` and `mxfp4` require GB10 (sm_121a) and the 256-wide gated
attention layout. FP4 prompt prefill advances one token per occupied
slot at a time. Up to 16 slots can be resident, with decode processing
groups of at most eight.

Choose NVFP4 first when reducing KV memory for greedy serving. On the
GB10 Qwen3.8-27B-FP8 serving fixture it matched all 8 and all 16 BF16
greedy completions at the two tested concurrency levels. This result
is specific to the prompts and serving schedule used in the comparison.
In a separate logit probe with deterministic batching and a shared
BF16 token prefix, NVFP4 matched 7/8 and 15/16 prompts. The two BF16
prefill schedules also differed on one prompt in each group.

MXFP4 stores one power-of-two UE8M0 scale per 32 values. Treat it as a
lossy cache format when greedy token identity matters. It matched 6/8
and 12/16 BF16 completions in the live fixture. Common-prefix logit
replay of the four differing prompts gave BF16 winner margins from
0.153 to 0.642 and BF16-to-MXFP4 KL divergence from 0.00946 to 0.04163
nats. The replay also found additional differences under its batching
schedule.

| Concurrent clients | BF16 throughput | NVFP4 throughput | BF16 median TTFT | NVFP4 median TTFT |
| --- | ---: | ---: | ---: | ---: |
| 8 | 33.869 tok/s | 24.115 tok/s | 704 ms | 2,056 ms |
| 16 | 37.000 tok/s | 28.435 tok/s | 2,231 ms | 3,498 ms |

These are short-prompt HTTP measurements with 16 completion tokens
requested per client. The BF16 server admitted up to eight slots. The
NVFP4 server admitted eight or sixteen slots, respectively. Reserved
KV bytes per slot were 33,554,432 for BF16 and 9,437,184 for NVFP4,
a 71.875% reduction. The latency and throughput columns measure the
whole server, including prefill. In a separate 8,192-token page-kernel
benchmark, NVFP4 and MXFP4 decode attention ran 2.894× and 3.036× as
fast as BF16 at C8 and 2.091× and 2.384× at C16.
