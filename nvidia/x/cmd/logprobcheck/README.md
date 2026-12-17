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

## Comparing tensor dumps

    logprobcheck tensor -tap-dir -rel-tol 0.001 -max-abs 0.05 ref/ cand/

Use matching `P<position>.L<layer>.<tap>.<dtype>` files. The DS4 names
`c_ffn_norm-0_pos31.bin` and `go-L00-ffn_norm-pos31.f32le` both identify
`P31.L0.ffn_norm.f32`. Compare the same set of taps on each side. Missing
and extra keys fail the comparison. Duplicate keys, malformed names and
incompatible shapes are input errors. A candidate `.forced` file is an
optional diagnostic alongside its ordinary counterpart. Router IDs in
`.i32` files are separate.

`passed` reports agreement on the observed taps. For `chain_verified`,
both dumps must also show that each layer's `out` equals the next layer's
`in`, from layer 0 through the last observed layer at each position.
Each position needs at least one such edge. Check `verified_edge_count`
against the model's expected count. A layer omitted from the end of both
dumps leaves no evidence that it was expected.

Use `-tap-map file.json` to replace the built-in DS4 filename mapping.
Canonical names still work. Each side maps filenames to logical keys.
For example, the following map pairs the layer outputs in two dumps.

    {
      "ref": {
        "c_hc_ffn_post-0_pos31.bin": {"position":31, "layer":0, "tap":"hc_ffn_post", "dtype":"f32"}
      },
      "cand": {
        "go-L00-layer_out_hc-pos31.f32le": {"position":31, "layer":0, "tap":"hc_ffn_post", "dtype":"f32le"}
      }
    }

To diagnose captures of different sizes, `-allow-partial` compares only
common keys. The exit status describes those comparisons. Even if all of
them match, `partial` is true and the receipt and `chain_verified` are
false. Check `matched_count` against the expected number of taps.

Without thresholds the tap comparison is exact. All supplied thresholds
must hold. Use positive `-rel-tol` for relative RMSE per position,
`-max-abs` for the largest absolute element error, and `-cos-min` for
the minimum of the row and aggregate cosines. For an elementwise gate
set `-atol` or `-rtol`. This gate applies even with logits or other
thresholds. The omitted component is zero. Use `-tap-cols`
to specify row width.

The report gives the first bad position for the first failing layer and
tap in model order. Unrecognized tap names follow the known taps in
lexical order. A nonzero error against an all-zero reference has an
undefined relative error (`null` in JSON) and fails any relative
threshold. `verified_edge_count` counts adjacent output/input pairs
verified on both sides. A comparison without such connections reports
`chain_verified=false`.

For flat logits, `tensor -logits -shape 128,129280 -max-abs 0.05` reports
`first_threshold_breach_row` separately from `first_argmax_change_row`.
The former can precede the first change in the selected token.

## Comparing selected experts

    logprobcheck router -id-dir -position 31 -layers 43 -experts 256 -topk 6 ref/ cand/

This reads the little-endian expert IDs in `c_ffn_moe_topk-0_pos31.i32`
and `go-L00-router_ids-pos31.i32` for layer 0 and the corresponding files
for each later layer. The position names the first row in each file.
A batch contains consecutive rows of `-topk` distinct IDs.

The report counts reordered selections separately from membership changes
and gives the first layer and position for each. Either kind of difference
fails the ID comparison. For a router receipt, use the ordinary `router`
command with full route logs. The ID files contain no weights or scores.
