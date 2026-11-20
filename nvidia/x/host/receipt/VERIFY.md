# What `verify` asserts

This file specifies the decision made by `receipt.Verify` and
`cudabin verify`: its inputs, its outcomes, and what each outcome asserts.
The Lean model in `lean/` states this decision and proves the properties
listed under "Guarantees"; the trust statement in `lean/README.md` says which
of them are proved about the model, which are tested against the Go code, and
what neither covers.

## Inputs

- A receipt `r`, already parsed strictly (`Parse`: unknown fields and
  trailing tokens are setup errors, exit 2).
- The baseline and candidate binaries, as bytes.
- A runner, which re-executes a named check and returns, per check, one of:
  an observation, `ErrSkipCheck` (the check was not run), or an error.
  `cudabin verify -static` uses a runner that runs `static-contract` and
  skips `device-parity` and `paired-timing`. `cudabin verify` (re-timing
  mode, GPU and gpu-lock required) runs all three. `paired-quality` runs
  only when the runner also implements `QualityRunner` (`cudabin verify
  -base-scores F -cand-scores G`, in either mode); otherwise it is skipped.

## Outcomes

| Outcome | Exit | Meaning |
|---|---|---|
| `ERROR` | 2 | Setup or runner failure, or a check name with no runner. Nothing is asserted. |
| `DISAGREE` | 1 | At least one field below disagreed. |
| `AGREE` | 0 | Every field below agreed. Carries a status for correctness and for timing. |

Fields, in order. Re-execution (step 4) runs only if steps 1–3 all agree, so
a tampered binary is never launched.

1. `baseline.sha256`, `candidate.sha256`: the recorded digest equals
   `DigestBytes` of the supplied bytes.
2. `receipt.validate`: every rule in `Receipt.Validate` holds (README §1
   "Field Rules"; the timing and correctness consistency rules are below).
3. `checks[i].definition_digest`: for each check with a standard name, the
   recorded digest equals the canonical digest from the recorded parameters
   (README §2). Custom names are not compared here.
4. For each check in `r.checks`, in order: the runner's observation reproduces
   the recorded verdict (and, for `device-parity`, the recorded correctness
   metrics). A skipped check adds no field. A check name outside the three
   standard names is `ERROR`.

An AGREE report carries a status for timing and for correctness
(`VerifyReport.Timing`, `VerifyReport.Correctness`, and `timing`,
`correctness` in `-json`); a DISAGREE or ERROR carries none, since no claim
was reproduced:

| Status | `reproduced` | `unverified` | `not_claimed` |
|---|---|---|---|
| timing | `paired-timing` was re-run in this verify and its observed `ci95[0] >= threshold` agreed with the recorded verdict | the receipt has a timing section, but this verify did not re-time it | the receipt has no timing section |
| correctness | `device-parity` was re-run and agreed | the receipt has a correctness section, but it was not re-run | no correctness section |
| quality | `paired-quality` was re-run and its verdict, decided with the recorded `min_n` and `max_drop`, and its `n` agreed | the receipt has a quality section, but it was not re-run | no quality section (the status is then omitted) |

## The v1 rule

A speedup statement ("faster in isolation, not verified end to end", or
"verified end to end") is printed, and put in `VerifyReport.StatusNote`,
only when the outcome is AGREE, the timing status is `reproduced` and the
receipt verdict is `PASS`. Otherwise a PASS receipt's AGREE note is
`timing unverified (static)` when the runner skipped `paired-timing`, or
`timing unverified` otherwise; a PASS receipt with a quality section whose
timing was reproduced but whose quality was not reproduced has the note
`quality unverified`, and no speedup statement; one whose quality metric is a
proxy (`kl_mean`) and was reproduced has the speedup statement followed by
`; quality proxy only (kl_mean)`; a FAIL receipt's note is `rejected`; a
DISAGREE has no note.

`Validate` also requires the check that backs each claim: a timing section
needs a `paired-timing` check, and a correctness section needs a
`device-parity` check (v0 required only the converse). Without this rule a
re-timing verify of a receipt listing no `paired-timing` check re-timed
nothing and still printed a speedup.

So `verify -static` never asserts a timing claim. It asserts that the digests,
the schema and consistency rules, the gate definitions and the static contract
agree; that is all. A static AGREE stays exit 0.

Reason: no digest or signature covers the timing numbers. A receipt whose
timing was forged consistently (median 1.30, ci95 [1.28, 1.32], candidate
median adjusted) passes steps 1–3 and the static contract, so a static verify
cannot tell it from a genuine one (DECISIONS.md, 2026-11-19 FINDING). The
same holds for a re-timing verify of a receipt that lists no `paired-timing`
check: `Validate` did not require one, so nothing was re-timed.

## Shape assumptions

A launch contract may state what its kernel assumes about the problem shape:

```json
"launch": { ..., "assumes": [{ "param": "n", "multiple_of": 16 }] }
```

Triton kernels compiled with `tt.divisibility=16` on `n_elements` are
correct only when `n % 16 == 0`; this is where that goes. Rules:

- `param` is `"n"` (the only parameter defined so far) and `multiple_of > 0`.
- `Validate` checks that every tested `n` satisfies every assumption of both
  contracts: `correctness.input.n` and `timing.n`, when present.
- The report names them (`VerifyReport.Assumptions`, `assumptions` in
  `-json`, e.g. `"n % 16 == 0"`, baseline's first, duplicates removed), and
  the AGREE line ends `valid for n % 16 == 0`.

`verify` cannot tell that a kernel relies on an assumption the contract does
not state; only the tested `n` are run. `cudabin equiv` (kernel-equiv lane)
is the tool that refutes a kernel for general `n`.

## Quality

A `quality` section records the paired evaluation of a lossy candidate (README
§5). Its verdict is three-valued and is a function of recorded fields:

```
WITHHELD  if n < min_n
FAIL      if max_item_drop > 0 and tail.max > max_item_drop   (item outlier)
WITHHELD  if ci95[0] >= -max_drop and base_mean < min_base_mean  (reference below floor;
                                                                min_base_mean > 0)
WITHHELD  if ci95[0] >= -max_drop and planted_verdict = PASS     (no detection power)
PASS      if ci95[0] >= -max_drop
FAIL      if ci95[1] <  -max_drop
WITHHELD  otherwise
```

(intervals negated first for `kl_mean`). `planted_verdict` is the interval
rule on `power.planted_ci95`, the interval for a candidate `2 * max_drop`
worse than the baseline with the observed noise; Verify recomputes it from
the score files.

`min_n` must meet the floor: `min_n >= 100`, and `min_n * max_drop >= 3`
(exactly, on `max_drop`'s shortest decimal) for a bounded metric. Rules:

- Step 2: `Validate` checks the section's consistency (README §5) and that a
  `paired-quality` check is listed iff the section is present. The check's
  verdict is `PASS` iff `quality.verdict` is `PASS`, and the top-level verdict
  needs it.
- Step 3: `quality.eval_digest` equals `QualityEvalDigest` of
  `eval_set_sha256`, `scorer`, `metric` and `k`. The `paired-quality`
  definition digest is compared like the other standard digests.
- Step 4: `ScoreFiles` recomputes the section from the two score files. It is
  a setup error (exit 2) if their digests differ from the recorded ones.
  Agreement means the observed verdict and `n` match; like timing, the
  numbers need not.

Like timing, the quality numbers are covered by no digest unless the
score files are supplied. A consistent forgery (verdict, interval and mean
rewritten together) passes steps 1–3. With the score files it is caught,
because the statistics are recomputed from them. Without them the claim is
`unverified`.

## Consistency predicates

`timing` is consistent iff all of:

- `n > 0`, `warmup >= 0`, `rounds >= 10`, `bootstrap_resamples >= 100`,
  `order_randomization` not blank;
- `baseline_median_us`, `candidate_median_us`, `median_speedup`, `ci95[0]`,
  `ci95[1]`, `threshold` are each finite and `> 0`;
- `ci95[0] <= median_speedup <= ci95[1]`;
- `verdict == PASS` iff `ci95[0] >= threshold`;
- `device_name`, `driver_version` not blank, and no host path in them or in
  `detail`.

It does **not** relate `median_speedup` to `baseline_median_us /
candidate_median_us` (the median of ratios is not the ratio of medians), and
it cannot detect a consistent forgery.

`correctness` is consistent iff the field rules hold and `verdict == PASS`
iff the metrics meet the tolerance (`bit_exact`: `mismatches == 0`,
`max_ulp == 0`, `max_abs_diff == 0`; `ulp`: `mismatches == 0` and
`max_ulp <= tolerance.max_ulp`; `abs_rel` and `bound`: `mismatches == 0`).
A `bound` tolerance also requires its `bound` object to be well formed and
`bound.certified + bound.uncertified == input.n`, with
`mismatches <= bound.certified`; the other modes require `bound` to be absent.

Cross-section rules: a `paired-timing` check is listed iff there is a timing
section, and its verdict equals `timing.verdict`; likewise `device-parity`
and correctness; the top-level `verdict` is PASS iff every check,
correctness and timing passed (and end-to-end, when scoped).

## Guarantees

For the Lean model of the decision:

1. AGREE ⇒ each recorded binary digest equals the digest of the supplied bytes.
2. AGREE ⇒ each standard check's definition digest equals the canonical one.
3. AGREE ⇒ every validation predicate holds.
4. timing `reproduced` ⇒ the runner returned a timing observation in this
   verify, and its `ci95[0] >= threshold` agrees with the recorded verdict.
   In particular a runner that skips `paired-timing` (static mode) never
   yields `reproduced`, and no speedup statement is emitted.
5. Timing or correctness inconsistent (above) ⇒ not AGREE.
6. AGREE ⇒ a timing section is backed by a listed `paired-timing` check,
   a correctness section by `device-parity`, and every tested `n`
   satisfies every stated shape assumption.
7. Static mode cannot detect consistent timing forgery: changing timing
   numbers in any way that keeps them consistent and keeps the
   `paired-timing` definition digest leaves the static outcome unchanged.
8. The decision is a total, deterministic function of its inputs.

## Not covered

- That the timing numbers are true (hardware timing), unless re-timed, and
  even then only the verdict, on the verifying machine.
- What the cubin computes (cubin semantics); the static contract is a set of
  ELF and SASS facts, not a semantic check.
- Producer honesty or identity: there is no signature in v0.
- Shape assumptions a kernel relies on but its contract does not state.
- SHA-256, the canonical gate-digest encoding, and RFC 3339 parsing are inputs
  to the model, not modelled.

- Whether quality scores are true. Score files are tied to the receipt by
  digest and the statistics are recomputed from them, but the scores
  themselves are re-checked only by re-running the evaluation.
- Whether the evaluation set is representative of the workload the speedup
  is claimed for. `eval_digest` pins which set it was, not whether it fits.

## v0 → v1 behaviour changes

Receipts keep `format: "kernelreceipt/v0"`; a receipt without `assumes`
serializes byte for byte as before. What `cudabin verify` and
`receipt.Verify` users see changes as follows.

1. `verify -static` of a PASS receipt prints
   `verify: AGREE (receipt=PASS, timing unverified (static))` instead of
   `verify: AGREE (receipt=PASS, faster in isolation, not verified end to end)`.
   Exit code unchanged (0).
2. A re-timing `verify` prints the speedup note only if `paired-timing`
   actually ran. The note is unchanged when it did.
3. A new line after an AGREE verdict line: `claims: timing=<status> correctness=<status>`.
4. `-json` gains `timing`, `correctness` (statuses, AGREE only) and `assumptions`;
   `status_note` follows rule 1–2 and is empty after DISAGREE (v0 copied the
   receipt's note even then).
5. A receipt with a timing section but no `paired-timing` check, or a
   correctness section but no `device-parity` check, was accepted; it is now
   `DISAGREE` (`receipt.validate`), exit 1. (`cudabin receipt` never
   produced one.)
6. A receipt whose tested `n` violates a stated `assumes` is `DISAGREE`,
   exit 1. The AGREE line ends `valid for …` when a contract states
   assumptions.
7. `cudabin receipt -assume-n-multiple K` records `n % K == 0` in both
   contracts. Without the flag, output is unchanged.
8. An optional `quality` section with a `paired-quality` check (README §5).
   Receipts without one serialize, verify and print as before. With one:
   the claims line ends `quality=<status>`, `-json` gains `quality`, and a
   speedup statement needs the quality claim reproduced
   (`-base-scores`/`-cand-scores`); otherwise the note is
   `quality unverified`. A `kl_mean` section is a proxy: its speedup note
   ends `; quality proxy only (kl_mean)`.
