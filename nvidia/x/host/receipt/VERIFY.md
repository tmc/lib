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
  skips `device-parity`, `shape-assumptions` and `paired-timing`.
  `cudabin verify` (re-timing mode, GPU and gpu-lock required) runs all
  four, re-runs the probes (see "Shape assumptions"), and re-times in the
  receipt's recorded L2 mode and number of runs (see "L2 mode" and
  "Independent runs"). `paired-quality` runs only when the runner also
  implements `QualityRunner` (`cudabin verify -base-scores F -cand-scores
  G`, in either mode); otherwise it is skipped.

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
   metrics). For `paired-timing`, three more fields: `timing.l2`, the
   re-timing ran in the recorded L2 mode with the evidence that mode
   requires; `timing.persistence_reset`, the timer reset L2 persistence
   before every timed launch; and `timing.post_parity`, the re-timing
   parity-checked at least one timed candidate launch and every checked
   launch passed (in every run, for gate version 3); for gate version 3,
   `timing.runs`, the re-timing ran at least 3 independent runs. For
   `shape-assumptions`, `checks.shape-assumptions.verdict` (the verdict
   recomputed from the observed failing probes under the recorded
   contracts), and `assumptions_check.results.baseline` and `.candidate`
   (the observed failing probes equal the recorded ones exactly). A skipped
   check adds no field. A check name outside the four standard names is
   `ERROR`.

An AGREE report carries a status for timing and for correctness
(`VerifyReport.Timing`, `VerifyReport.Correctness`, and `timing`,
`correctness` in `-json`); a DISAGREE or ERROR carries none, since no claim
was reproduced:

| Status | `reproduced` | `unverified` | `not_claimed` |
|---|---|---|---|
| timing | `paired-timing` was re-run in this verify, in the recorded L2 mode with persistence reset and passing post-timing parity, and whether every observed run's `ci95[0] >= threshold` agreed with the recorded verdict | the receipt has a timing section, but this verify did not re-time it | the receipt has no timing section |
| correctness | `device-parity` was re-run and agreed | the receipt has a correctness section, but it was not re-run | no correctness section |
| quality | `paired-quality` was re-run and its verdict, decided with the recorded `min_n` and `max_drop`, and its `n` agreed | the receipt has a quality section, but it was not re-run | no quality section (the status is then omitted) |
| assumptions | `shape-assumptions` was re-run and its failing probes matched | the receipt has an `assumptions_check` section, but the probes were not re-run | no `assumptions_check` section |

The assumptions status is `VerifyReport.AssumptionsCheck` (`assumptions_check`
in `-json`); the claims line shows `assumptions=<status>` when the receipt
has the section. It is not yet in the Lean model's outcome, though the fields
it rests on are (`agree_probes_reproduced`).

## The v1 rule

A speedup statement is printed, and put in `VerifyReport.StatusNote`,
only when the outcome is AGREE, the timing status is `reproduced` and the
receipt verdict is `PASS`. Otherwise a PASS receipt's AGREE note is
`timing unverified (static)` when the runner skipped `paired-timing`, or
`timing unverified` otherwise; a PASS receipt with a quality section whose
timing was reproduced but whose quality was not reproduced has the note
`quality unverified`, and no speedup statement; one whose quality metric is a
proxy (`kl_mean`) and was reproduced has the speedup statement followed by
`; quality proxy only (kl_mean)`; a FAIL receipt's note is `rejected`; a
DISAGREE has no note. The statement is one of:

- `faster in isolation (warm L2, 1 run; between-run spread not measured), not verified end to end`
  (gate version 2; `flushed L2` for a flushed section);
- `faster in isolation (warm L2), 3 runs, medians 1.0452–1.0470, worst CI [1.0436, 1.0464], not verified end to end`
  (gate version 3: the run count, the smallest and largest run median, and
  the top-level, worst run's interval);
- `verified end to end`.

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

## Post-timing parity and scratch

A parity check before timing does not show that the timed launches computed
anything. `kernelcheck` before gate version 2 checked parity once, before
timing, and passed one 64-byte scratch buffer, kept across every launch, to
both kernels. A candidate could latch a flag in scratch on its parity launch
and return at once on every later launch; the interleaved baseline rewrote
`out` each round, so even a check of `out` after timing saw correct bytes.
On a GB10 at that commit (128f7972f9), `vecadd_once`
(`../../obs/diag/kernelcheck/testdata/falsewin`) got a PASS receipt with
median speedup 1.1441, 95% CI [1.1045, 1.1942], against plain vector add at
`n = 2^20`, warm.

The timer now:

- gives each side its own scratch buffer and zeroes it before every timed
  launch, outside the timed interval;
- parity-checks `max(4, rounds/8)` timed candidate launches, chosen
  uniformly at random from a `crypto/rand` seed (not from the receipt's
  `seed`, which the candidate's author knows), and compares `out` bit for
  bit with the reference after each of them. `out` is NaN-filled before
  every timed launch of both sides, outside the timed interval, so a checked
  launch looks to the kernel like any other and both sides see the same
  memory traffic;
- records `timing.post_parity: {checked, passed}`. If any checked launch
  fails, the candidate is wrong: the receipt is FAIL at `device-parity`,
  with the failed launch's metrics, and has no timing section.

`Validate` requires every timing section to record `persistence_reset` and
a `post_parity` with `1 <= checked <= rounds` and `passed == checked`. A
re-timing verify requires the same of its own observation. A latch that
survives scratch zeroing (in a module global, as `vecadd_once_global`) is
caught on each checked launch it skips; a kernel that skips only some
launches escapes with probability `(1 - f)^checked` for a skip fraction
`f` over the checked launches.

## L2 mode

`timing.l2` says how the timer treated the L2 cache. Both sides of every
pair are treated alike, and the order stays randomly interleaved.

| Mode | What the timer does before each timed launch | Recorded |
|---|---|---|
| `warm` (default; no `l2` field means warm) | resets L2 persistence | `persistence_reset: true` |
| `flushed` | resets L2 persistence, then writes a buffer of 4 × the L2 size, outside the timed interval | `l2: "flushed"`, `l2_bytes`, `l2_scrub_bytes`, `persistence_reset: true` |

The persistence reset is `cuCtxResetPersistingL2Cache` followed by holding
the persisting L2 limit at 0. The order matters: on a GB10, lowering the
limit alone left persisting lines resident across a write of 10 × the L2
size, and only the reset followed by a write evicted them. The timer's
stream has no access-policy window and its launches carry no launch
attributes, so a candidate cubin can mark lines persisting only with
in-kernel cache policy (`createpolicy ... L2::evict_last`), and with the
limit at 0 those lines did not survive the write.

`l2_bytes`, `l2_scrub_bytes` and `persistence_reset` are set by the timer,
never by `cudabin receipt` or another producer. `Validate` requires a
flushed section to record `l2_bytes > 0`, `l2_scrub_bytes >= 2 × l2_bytes`
and `persistence_reset`, and a warm section to record no scrub. A flushed
claim without that evidence is `DISAGREE`. A re-timing verify re-times in the
recorded mode; an observation in another mode, or without the evidence or
the reset, is `DISAGREE`. The `paired-timing` definition digest is gate
version 2 (`gate_version`, `persistence_reset` and `post_parity` parameters);
a flushed section's digest adds its L2 parameters, so a flushed claim on a
warm receipt fails step 3.

What warm timing supports: the relative speed of the two kernels when their
inputs are already in L2, which is the steady state of a kernel called in a
loop on the same buffers. It does not support a claim about a kernel whose
inputs come from DRAM. When `12n` bytes fit in L2 the gap is large. Vector
add on a GB10 (24 MiB L2), plain against plain, `gpu-lock`, 60 rounds:

| `n` | bytes moved | warm median | flushed median | flushed / warm |
|---|---|---|---|---|
| 2^20 | 12 MiB | 12.16 µs | 86.75 µs | 7.13 |
| 2^25 | 384 MiB | 1748.21 µs | 1777.44 µs | 1.02 |

The flushed median includes writing back the dirty lines the scrub left in
L2, so it is a cold-cache time, not a DRAM-bandwidth figure.

Warm mode, and flushed mode under a persisting pool without the reset, do
not isolate the sides from L2 state the other leaves behind. Both sides read
the same buffers, so lines one side marks persisting speed up the other side
as well: on a GB10, an `evict_last` candidate under an 18 MiB persisting pool
and with the reset removed lowered both medians by 12% (to 76.1 µs from
87.7 µs, flushed, `n = 2^20`), while the speedup interval stayed within the
interval measured with the reset ([0.9923, 1.0354] against
[0.9996, 1.0118]). The reset is what keeps flushed mode cold
(`TestPairedTimingL2Native`).

## Independent runs

A gate-version-2 section is one process's measurement, and its 95% interval
measures only noise within that process. The same `b256_w8` cubin with the
same seed, timed in two processes on one GB10, gave 1.0470 [1.0461, 1.0478]
and 1.0452 [1.0436, 1.0464]: the intervals do not overlap (milestone 1,
SLICE1.md §17.2).
`cudabin receipt` therefore times `-runs` R ≥ 3 independent runs (default
3), each in its own child process with its own device context, and records
gate version 3:

```json
"timing": { ..., "runs": [ {"seed": …, "baseline_median_us": …, "candidate_median_us": …,
  "median_speedup": …, "ci95": [lo, hi], "post_parity": {…}}, … ],
  "between_run": {"r": 3, "min_median": …, "max_median": …, "spread": …} }
```

- Run `i`'s order seed is draw `i` of `NewPCG(timing.seed)` (`RunSeeds`), so
  the seeds are distinct and fixed by the recorded seed.
- The top-level medians, `ci95` and `post_parity` are those of the worst
  run: the smallest `ci95[0]`, the first one on a tie (`WorstRun`).
- PASS requires the worst run's `ci95[0] >= threshold`, so every run's.
- `between_run` is recomputed from the runs: `min_median`, `max_median`,
  and `spread = max_median / min_median − 1`.
- Every run carries its own post-timing parity; a run whose checked launch
  fails makes the receipt FAIL at `device-parity`, as in gate version 2.

A re-timing verify of a gate-version-3 receipt re-times R runs (or
`-timing-runs` R ≥ 3) and requires every observed run to clear the
threshold; an observed run whose bound is NaN clears nothing. It adds
`info:` lines that never change the outcome: `drift: verify medians a–b
outside recorded range c–d` when the observed medians leave the recorded
range widened by its spread, and `runs identical: not independent (runs[j]
and runs[i])` when two recorded runs carry the same numbers.

A gate-version-2 receipt still verifies, and its note says it was one run.
The `paired-timing` definition digest of gate version 3 adds `runs`,
`run_seeds: pcg_draws` and `statistic: worst_run_ci95_lower` to the
version-2 parameters, so a version-3 claim cannot pose as version 2.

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

### The shape-assumptions check

A stated assumption narrows the claim, but nothing in the timing or the
parity at `n0` shows that a contract states all the assumptions its kernel
needs. `cudabin receipt` runs the `shape-assumptions` check
(`probe_parity_v1`) after device parity and before timing:

- The probes are `n0 − 1, n0 − 2, n0 − 3, n0 − 4, n0 − 8, n0 − 15, n0 + 1`,
  then `1, 3, 17, 1023, 4097`, positive values only, first occurrences, in
  that order (`ProbeSet`), where `n0 = correctness.input.n`.
- Each kernel runs bit-exact device parity at every probe, each probe in
  its own child process (a fault leaves a CUDA context unusable, so it is
  that probe's result, not an error for the rest). The inputs carry a guard
  tail of `max(1024, elems_per_program)` elements of `0x7fa5a5a5` (a NaN
  payload no input generator produces), and `out` a tail of `0x7fc00000`
  that must survive the launch. The pattern and tail length are in the
  check's definition digest, so a verifier that guards differently
  disagrees. A probe fails on
  any differing element, a write past `out[n-1]`, a launch or sync error,
  or a 2-minute timeout.
- `assumptions_check.results.{baseline,candidate}.failing` records the
  failing probes. The check passes iff every failing probe of each kernel
  violates an assumption that kernel's own contract states (not the other
  kernel's). Otherwise it fails with `unstated assumption: <role> fails at
  n=<k>`, the receipt is FAIL, and there is no timing section.

`Validate` recomputes the probe set from `n0` and the verdict from the
recorded failing lists, and requires each list to be a subsequence of the
probes. A gate-version-3 timing section requires an `assumptions_check`
section. A re-timing verify re-runs the probes and requires the failing lists
to match exactly (both kernels are bit exact, so failing at a given `n` is
deterministic). It reports, as `info:` lines, each stated assumption no
failing probe needed (`baseline: n % 16 == 0 stated but not required
(informational)`), or `assumptions stated, not checked` for a receipt with
assumptions and no check (gate version 2). A static verify of a receipt
with the check reports `assumptions unverified (static)` and
`assumptions=unverified` on the claims line.

The probes are a finite set: a kernel can still rely on a property they do
not exercise (for example `n % 4096 == 0` with every probe failing for
another reason, or a bound only near `2^31`). `cudabin equiv`
(kernel-equiv lane) is the tool that refutes a kernel for general `n`.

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

## Parity

A receipt with a `parity` section (README §8) is a refutation receipt. Its
correctness claim has two statuses besides `unverified` and `not_claimed`:

| Status | What this verify did |
|---|---|
| `unverified` | no bundle, or the bundle lacks blobs a full recompute needs (listed under `missing`), or the verifier has no embedded driver to check `driver_sha256` against |
| `recomputed` | recomputed every recorded metric, mask, discrimination flag, `exact`, comparative and `detection` value from the bundle's stored outputs, with no GPU, and every one agreed exactly. Nothing was re-run |
| `refuted` | also re-ran every oracle, the candidate and every control through its own driver, on the cases in `refutes`: every refuted case failed in some call under every oracle, every control passed it in every call, `comparative` held, every re-run oracle output was within `rerun_bound` and every fresh mask within `rerun_mask_rows`, and every port re-applied |

Only a re-run of a `FAIL` section with refuted cases gives `refuted`. A
re-run of a `WITHHELD` section gives at most `recomputed`.

Steps, in VERIFY order (SLICE1 §10):

- Step 1: the program, original, oracle-program and driver digests. A
  ported subject's `sha256` is checked by re-applying its port to the
  original (`subjects.<id>.port`); an unported one must be in the bundle.
  The driver must equal the verifier's embedded driver
  (`subjects.<id>.driver`).
- Step 2: `Validate` (SLICE1 §9). Step 3: the gate digest, version 2.
- Step 3b: every case whose input blobs are present is re-derived:
  normative transforms (`inputs.<case>.<tensor>`) and invariants
  (`inputs.<case>.invariants[i]`).
- Recompute: when every stored output is present, the recorded results are
  recomputed (`parity.cases.<id>...`, `parity.verdict`, `parity.counts`,
  `parity.detection.e_min.<case>`).
- Step 4: with a `ParityRunner` (plain verify), the re-run checks above:
  `parity.refutes.<case>`, `parity.controls.<id>.<case>`,
  `oracles.<id>.<case>.<output>` (`rerun_bound`), `parity.masks.<mask>.<case>`,
  `parity.comparative.<case>`, `parity.cases.<id>.excluded.<region>`.

Errors (exit 2), never a FAIL: a crash, timeout, missing output or runtime
mismatch on re-run, a NaN tie margin (named by case and element), a present
blob or environment file whose bytes do not match its digest, and a re-run
without the input blobs of a refuted case.

The AGREE line of a `FAIL` receipt states the status, not a speedup:
`refuted on <device>: N cases` or `parity recomputed from stored outputs
(not re-run)`, followed by `scope: <claim_scope.statement>`. The report
derives the claim assessment, always qualified by the parity device:
`contract_failed_here (on NVIDIA GB10)`. A receipt never adjudicates a claim
on another device class. `detection:` lines give each detection case's
`e_min`, or `no detection power` when no planted error up to `max_e` is
seen.

`-static` on a minimal bundle (no oracle outputs) gives `unverified` and
names the missing blobs. Plain verify on the same bundle can still give
`refuted`, because the fresh outputs decide.

## Consistency predicates

`timing` is consistent iff all of:

- `n > 0`, `warmup >= 0`, `rounds >= 10`, `bootstrap_resamples >= 100`,
  `order_randomization` not blank;
- `baseline_median_us`, `candidate_median_us`, `median_speedup`, `ci95[0]`,
  `ci95[1]`, `threshold` are each finite and `> 0`;
- `ci95[0] <= median_speedup <= ci95[1]`;
- `verdict == PASS` iff `ci95[0] >= threshold`;
- `device_name`, `driver_version` not blank, and no host path in them or in
  `detail`;
- `l2` is empty, `warm` or `flushed`, and `l2_bytes >= 0`; a warm section
  has `l2_scrub_bytes == 0`; a flushed section has `l2_bytes > 0`,
  `l2_scrub_bytes >= 2 × l2_bytes` and `persistence_reset`;
- `persistence_reset` is set, and `post_parity` is present with
  `1 <= checked <= rounds` and `passed == checked`;
- with `runs` (gate version 3): at least 3 runs, distinct seeds equal to
  `RunSeeds(seed, R)`, each run's medians and bounds finite and positive,
  its interval bracketing its median and its `post_parity` valid; the
  top-level medians, `ci95` and `post_parity` equal the worst run's; and
  `between_run` equals `SummarizeRuns(runs)`. Without `runs`, no
  `between_run`.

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

`assumptions_check` is consistent iff `method` is `probe_parity_v1`, there is
a correctness section and `n0 == correctness.input.n`, `probes ==
ProbeSet(n0)`, each failing list is a subsequence of the probes, no host
path is in `detail`, and `verdict` is the one the rule above gives.

Cross-section rules: a `paired-timing` check is listed iff there is a timing
section, and its verdict equals `timing.verdict`; likewise `device-parity`
and correctness, and `shape-assumptions` and `assumptions_check`; a
gate-version-3 timing section requires `assumptions_check`; the top-level
`verdict` is PASS iff every check, correctness, timing and the
assumptions check passed (and end-to-end, when scoped).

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
9. AGREE and a flushed timing section ⇒ it records `l2_bytes > 0`,
   `l2_scrub_bytes >= 2 × l2_bytes` and `persistence_reset`.
10. timing `reproduced` ⇒ the re-timing ran in the recorded L2 mode, carried
    that mode's evidence, and reset L2 persistence.
11. A speedup note names an L2 mode only if the timing was re-run in this
    verify in that mode: "faster in isolation (flushed L2)" ⇒ re-timed
    flushed.
12. AGREE and a timing section ⇒ it records the persistence reset and
    between 1 and `rounds` parity-checked timed candidate launches, all
    passed.
13. timing `reproduced` ⇒ this verify's re-timing parity-checked at least
    one timed candidate launch and every checked launch passed, in every
    run.
14. AGREE and a gate-version-3 section ⇒ at least 3 runs with distinct
    seeds, each consistent, and the top-level numbers are those of a run no
    run is below (`agree_runs_consistent`).
15. AGREE on a PASS receipt ⇒ every run's `ci95[0] >= threshold`, not only
    the reported one (`pass_needs_all_runs`).
16. timing `reproduced` on a PASS section ⇒ every run of this verify's
    re-timing cleared the threshold (`retimed_all_runs_clear`), and a
    gate-version-3 claim was re-timed in at least 3 runs
    (`retimed_v3_runs`).
17. AGREE and a passing `assumptions_check` ⇒ every probe size a kernel
    failed violates an assumption its own contract states
    (`failing_probe_violates_stated`); on a PASS receipt the check passed
    (`pass_needs_assumptions_pass`); a gate-version-3 section has the check
    (`agree_v3_has_assumptions`).
18. AGREE with the probes re-run ⇒ each kernel failed at exactly the
    recorded probe sizes (`agree_probes_reproduced`).
19. assumptions `reproduced` ⇒ this verify re-ran the probes and matched
    the recorded failing sizes (`asm_reproduced_means_probed`); a runner
    that skips them never yields `reproduced`
    (`asm_skip_never_reproduced`); `assumptions unverified (static)` is
    printed only when the check was skipped, and `assumptions stated, not
    checked` only for a receipt with stated assumptions and no
    `assumptions_check`.

Tested, not modelled: no outcome, claim status or note depends on a
recorded `tool_sha256` (`TestVerifyIgnoresToolDigest`, and the tie re-runs
every case with forged digests).

## Not covered

- That the timing numbers are true (hardware timing), unless re-timed, and
  even then only the verdict, on the verifying machine.
- What the cubin computes (cubin semantics); the static contract is a set of
  ELF and SASS facts, not a semantic check.
- Producer honesty or identity: there is no signature in v0.
- Shape assumptions a kernel relies on but its contract does not state,
  when no probe size exposes them (see "Shape assumptions"), and any
  assumption of a receipt with no `assumptions_check` (gate version 2).
- That runs in separate processes on one machine are independent of what
  they share: the device, its clocks and thermal state, and the driver.
- In warm mode, in-kernel L2 policy (`evict_last`, `evict_first`,
  `L2::cache_hint` loads and stores, `prefetch.L2`, `applypriority`,
  `discard.L2`): its effect on L2-resident timing is part of what warm mode
  measures, and it can help or hurt the other side, which reads the same
  buffers.
- A candidate that computes wrongly only on timed launches the checks do
  not pick, beyond the `(1 - f)^checked` escape probability above; and side
  effects outside `out` and scratch (a candidate that writes the input
  buffers or other memory).
- That a timer recording `flushed` really scrubbed, or recording
  `post_parity` really checked: the evidence fields are the timer's word.
  (kernelcheck's own timer is tested on a GB10: see
  [L2 mode](#l2-mode).) Re-timing checks the verdict in flushed mode on the
  verifying machine; static mode checks only that the evidence is present.
- Caches and state other than L2: L1, TLBs, instruction caches and clocks
  are not reset between launches.
- Persistence set by host code outside kernelcheck, such as a leaderboard
  harness's `cudaLimitPersistingL2CacheSize` pool or stream access-policy
  windows: kernelcheck runs cubins, not the harness, so receipts say nothing
  about timings taken under such a harness.
- SHA-256, the canonical gate-digest encoding, and RFC 3339 parsing are inputs
  to the model, not modelled.

- For parity receipts (SLICE1 §0): which kernels a program ran per case
  (`code_path_recorded: false`), the leaderboard's process model (slice 1
  runs one process per case), and that `-static`'s pinned outputs came from
  the programs: a forged tie margin or relabelled outputs recompute
  consistently, which is why `-static` gives only `recomputed`. The runtime
  (Python, torch, the CUDA toolkit) is the verifier's; the receipt pins its
  versions. A `PASS` parity verdict on a program is not claimable in slice 1,
  because a program can hide a call to a reference.

- Whether quality scores are true. Score files are tied to the receipt by
  digest and the statistics are recomputed from them, but the scores
  themselves are re-checked only by re-running the evaluation.
- Whether the evaluation set is representative of the workload the speedup
  is claimed for. `eval_digest` pins which set it was, not whether it fits.

## v0 → v1 behaviour changes

Receipts keep `format: "kernelreceipt/v0"`; a receipt without `assumes`,
`l2` or `post_parity` serializes byte for byte as before. A receipt with a
timing section written before gate version 2 (item 12) no longer
verifies. What `cudabin verify` and `receipt.Verify` users see changes as
follows.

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
9. Timing sections gain `l2`, `l2_bytes`, `l2_scrub_bytes` and
   `persistence_reset` (all omitted when zero, so older receipts parse and
   serialize as before and read as warm). `cudabin receipt -l2 flushed`
   times with a flushed L2; the default is `warm`. The timer now resets L2
   persistence before every timed launch in both modes, and new receipts
   record `persistence_reset: true`.
10. The speedup note names the mode: `faster in isolation (warm L2), not
    verified end to end` or `faster in isolation (flushed L2), not verified
    end to end`, in `cudabin receipt`'s summary line, `Receipt.StatusNote`
    and `verify`'s AGREE line. Never just "faster".
11. A re-timing `verify` reports `timing.l2` and `timing.persistence_reset`
    fields and re-times in the recorded mode; a re-timing in another mode,
    or without the reset, is `DISAGREE`.
12. Every timing section must record `persistence_reset: true` and
    `post_parity` with `1 <= checked <= rounds` and `passed == checked`.
    Receipts written before this change have neither, so any receipt with a
    timing section, PASS or FAIL, is now `DISAGREE` (`receipt.validate`),
    exit 1, statically and when re-timed; reissue it with `cudabin
    receipt`. Receipts with no timing section (rejected before timing) are
    unaffected. The `paired-timing` definition digest changed with them
    (gate version 2).
13. `cudabin receipt` gives each kernel its own scratch, zeroed before every
    timed launch, and parity-checks randomly chosen timed candidate
    launches; a candidate that fails one gets a FAIL receipt at
    `device-parity` with no timing section. A re-timing `verify` reports a
    `timing.post_parity` field.
14. Optional slice-1 sections (`inputs`, `oracles`, `oracle_agreement`,
    `controls`, `claim_scope`, `claim`, `parity`), program subjects
    (`kind: "program"`), an optional `baseline`, and correctness statuses
    `recomputed` and `refuted`. Receipts without them serialize, verify and
    print as before. `cudabin verify` gains `-blobs` and `-env`.
15. Speedup notes say how many runs back them. A gate-version-2 receipt's
    note is `faster in isolation (warm L2, 1 run; between-run spread not
    measured), not verified end to end`; a gate-version-3 receipt's names
    the run count, the run medians' range and the worst interval. Code that
    matched the old note text must change.
16. `cudabin receipt` times `-runs` R independent runs (default 3, at least
    3) in child processes and writes gate version 3: `timing.runs`,
    `timing.between_run`, and top-level numbers from the worst run. A
    re-timing `verify` of such a receipt re-times R runs (`-timing-runs`
    overrides, at least 3) and reports a `timing.runs` field.
17. `cudabin receipt` runs the `shape-assumptions` check and records
    `assumptions_check`; an unstated assumption gives a FAIL receipt with no
    timing section. `-assume-n-multiple K` now states the assumption before
    the probes run, so they are judged against it.
18. A re-timing `verify` re-runs the probes and reports
    `checks.shape-assumptions.verdict` and `assumptions_check.results.*`
    fields; the claims line gains `assumptions=<status>` when the receipt
    has the section.
19. AGREE output gains `info:` lines (`info` in `-json`): stated
    assumptions not required, assumptions not checked, run drift, and
    identical runs. They never change the outcome or the exit code.
20. A re-timing `verify` requires every observed run to clear the
    threshold; before, a single observation's bound was compared.
21. The report gains `verifier: {tool, tool_sha256}`, the digest of the
    verifying executable, and one `info:` line per distinct recorded
    `tool_sha256`: `checks[i].tool_sha256 sha256:… recorded by producer, not
    checked; this verify ran cudabin sha256:…`, or `… matches this verifier
    (not a check)`. A recorded tool digest is the producer's word; no
    outcome, claim status or note depends on it.
