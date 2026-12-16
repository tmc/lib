# logprobcheck

logprobcheck compares per-token log-probability records
(`logprob-evidence/v0`, package `github.com/tmc/lib/nvidia/x/nn/logprob`).
examples/llama-infer writes the records, and logprobcheck only reads them.

## Producing records

Serving: the bf16 or f16 serve step records each drawn token's logprob at
the step, from the step's own logits.

    llama-infer -path $MODEL -precision bf16 -serve -http :8080 \
        -serve-logprobs processed -serve-logprob-record recorded.jsonl

    curl -s localhost:8080/v1/completions -d '{"prompt":"...","max_tokens":48,
        "logprobs":1,"temperature":0.8,"top_k":50,"seed":1}'

`raw` is the softmax of the logits at T=1. `processed` is the distribution
the sampler drew from: the logits divided by T, restricted to the tokens
that pass top-k, top-p and min-p.

Reference: the recorded tokens are teacher-forced through the float64
forward pass. Nothing is regenerated.

    llama-infer -path $MODEL -logprob-rescore recorded.jsonl -logprob-out ref.jsonl \
        -logprob-rescore-workers 4

## Comparing

    logprobcheck rescore ref.jsonl recorded.jsonl        # tolerance + zero-diff, missing = fail
    logprobcheck firstdiv ref.jsonl recorded.jsonl       # first divergence and its pattern
    logprobcheck zerodiff a.jsonl b.jsonl                # exact bits
    logprobcheck split3 ref.jsonl prefill.jsonl recorded.jsonl
    logprobcheck calibrate -o gate.json aa-ref.jsonl aa-got.jsonl null1-ref.jsonl null1-got.jsonl ...
    logprobcheck rescore -gate gate.json ref.jsonl recorded.jsonl
    logprobcheck localize ref-trace.json got-trace.json
    logprobcheck tensor -shape 44,129280 -logits -receipt-out r.json ref.f32 cand.f32
    logprobcheck router -experts 384 -topk 6 -receipt-out r.json ref.log cand.log
    logprobcheck binflip -quant fp8e4m3fn -shape 1919,512 -eps 1e-5 ref.f32

The exit status is 0 on pass, 1 on fail (or 4 when `-exit-blocked` is set on
`tensor`, `router`, or `binflip`), and 2 on bad input. Records of
different token sequences, different prompt boundaries (prompt_len) or
different weights digests count as bad input. A position flagged
support-mismatch stays in the output, listed under flagged, but fails
every comparison (rescore reads "not qualified"), and calibrate and
power refuse it. Without -gate (or -threshold), rescore passes only bit-equal
records: any difference at all fails, which is the zero-diff reading,
not a tolerance. weights_unverified counts record pairs that do not
both carry a weights digest.

## Checklist

What each check rules out, and where it lives:

- Definition: raw and processed logprobs come from the sampler's own
  support and tie rule (`sample.LogProbsCPU`, tested against
  `SampleSeededCPU`).
- Recording: a logprob is recorded at the step for the drawn token. The
  device's reported support must match it (`TestServeLogprobs`). Paths
  that cannot record refuse; they never omit.
- Alignment: position p is scored from the logits of p-1. The off-by-one,
  raw/processed swap and padded-vocab mutants die against an independent
  oracle (`TestMutantsKilled`).
- Generator-internal: repeat, alone vs batched, prefill vs forced decode,
  continuing vs rebuilt cache, and multi-turn with a tool span
  (`TestServeSelfConsistency`).
- Generator vs reference: rescore against ref64. The gate's threshold
  comes from an A/A run and its allowed over-count from null replicates
  of the same N. Its power is measured with a planted weight-row error
  on prompts the gate was not calibrated on; `power` refuses a planted
  comparison whose prompt is a calibration input
  (`TestLogprobGateCalibration`).
- Sampling: frequencies against exact probabilities, and joint 2- and
  3-token frequencies (`TestSampleFreq*`).
- Cross-engine: teacher-force the recorded tokens through another
  engine's prefill logprobs (SGLang), and compare its spread against our
  A/A spread. Not built yet.
- Localization: compare per-block inputs and outputs, and blame a block
  only when its inputs match (`TestLocalizeRef64`). Per-block dumps from
  the CUDA serve step are not built yet.
