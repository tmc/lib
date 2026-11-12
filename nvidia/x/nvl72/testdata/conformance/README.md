# MoE router conformance vectors

Exchangeable test vectors for the expert selection of
nvl72.ComputeRoutingPlan. Another router passes when, for every case, it
selects the case's experts, in order, with the case's combine weights.
Format version 1.

## Files

`manifest.json` lists every vector file with its op, case count and the
SHA-256 of its bytes. A reader checks each digest before using a file and
rejects files the manifest does not list.

`moe_route.json` is a JSON object:

    {"format": "nvl72-moe-router-conformance", "version": 1, "op": "moe_route", "cases": [CASE...]}

A case has `num_experts`, `num_groups`, `top_groups`, `top_k`, `scoring`
(`softmax_topk`, `sigmoid_bias_free` or `sinkhorn_knopp`), `logits`
([tokens][num_experts]) and optional `biases` ([num_experts], selection
only). `want.experts` is each token's selected experts in selection order
and `want.weights` their combine weights; or `want.error` is
`non_finite`. A float32 is the string `0x` followed by its eight hex
digits of IEEE 754 bits.

`provenance` says where `want` came from: `hand` (derived from the rules
below and checked against the implementation), `hand-experts` (experts by
hand, weights recorded from the implementation) or `implementation`
(recorded from the implementation to detect change).

## Rules

- Groups: experts are split into `num_groups` equal contiguous groups. A
  group scores the sum of its two best selection scores (its one score
  if it has a single expert). The `top_groups` best groups are allowed.
- Experts: the `top_k` best selection scores among allowed groups'
  experts, best first.
- Ties: of equal scores, the lower expert index wins; of equal group
  scores, the lower group index.
- Weights: the selected experts' unbiased scores (sigmoid for
  `sigmoid_bias_free`, softmax otherwise), divided by their sum.
- Non-finite input: a NaN or infinite logit or bias, in any token, is
  `non_finite` for the whole batch. NaN has no place in the ordering, so
  the router does not choose one. The kernel FusedMoERouter emits cannot
  return an error: it writes status word RouterStatusNonFinite and routes
  no token (every expert -1, every weight 0).

## Regenerating

The vectors are encoded by routerVectors in router_conformance_test.go:

    NVL72_CONFORMANCE_OUT=$PWD/testdata/conformance go test -run TestRouterVectorsCurrent .
