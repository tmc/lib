# receipt/lean

A Lean 4 model of the decision `receipt.Verify` makes (and so
`cudabin verify`), with proofs of what an AGREE asserts. The project uses
only Lean core (no Mathlib). Toolchain: `leanprover/lean4:v4.35.0`.

The theorems are about a hand-written Lean model, not about the Go code.
Every claim below is **MODELED + TESTED**: proved about the model, and tied
to the Go code by a differential test. Nothing here is PROVED in the sense
of a proof about the Go source itself.

The specification the model follows is [../VERIFY.md](../VERIFY.md).

## Files

| File | Contents |
|---|---|
| `ReceiptModel/F64.lean` | Exact IEEE 754 binary64 values, decoded from `math.Float64bits`; Go's `<`, `<=`, `==` with NaN and ±0 |
| `ReceiptModel/F64Order.lean` | Transitivity of `lt` and `le`, by comparing finite values at a common exponent |
| `ReceiptModel/Str.lean` | `unicode.IsSpace`/`strings.TrimSpace`, `ContainsAny`, `Contains`, host-path markers, `ValidDigest` |
| `ReceiptModel/Types.lean` | The receipt, field for field, and the model's inputs |
| `ReceiptModel/Validate.lean` | `valid`: `Receipt.Validate` returns nil |
| `ReceiptModel/Verify.lean` | `verify`: `receipt.Verify`; `note`: `VerifyReport.StatusNote` |
| `ReceiptModel/Proofs.lean` | The theorems |
| `ReceiptModel/Pins.lean` | `#guard_msgs` pins on each cited theorem's statement and axioms |
| `Main.lean` | `receiptmodel`: reads JSON cases, prints the model's decision |
| `testdata/cases.golden` | The model's decisions on the fixed 1000-case corpus |
| `testdata/cases.sha256` | Digest of that corpus, which `../lean_tie_test.go` regenerates |
| `mutations.tsv` | Mutations of the model; each must break a proof |
| `go-mutants.tsv` | Mutations of the Go code; each must fail a Go test |
| `gpu-mutants.tsv` | Mutations of kernelcheck's paired-timing L2 guard; each must fail `TestPairedTimingL2Native` on a GB10 |

## Model boundary

Inputs the model takes as given, not modelled:

- SHA-256 of the supplied binaries (`DigestBytes`);
- the canonical gate-definition digests (JSON encoding plus SHA-256);
- whether `created_at` parses as RFC 3339 with a zero offset (`time.Parse`);
- for a `bound` tolerance, the per-element comparison: the model checks the
  bound's fields and that the verdict follows from `mismatches`, and trusts
  `mismatches` as it does for `abs_rel`. The f64 compare and its
  `(1 + 2⁻⁴⁰)` slack are in Go, tested at the boundary (errbound's
  `TestCertifyBoundary`) and tied element by element between kernelcheck
  and `errbound.Certify` (`TestCheckOutputsMatchesCertify`), not proved;
- the runner: for each check, an observation, a skip, or an error. The
  static-contract observation is abstracted to its verdict plus one bit for
  "every vendor-extension fact compared equal". A timing observation is its
  `ci95[0]`, its L2 mode, `l2_bytes`, `l2_scrub_bytes` and
  `persistence_reset`, its post-timing parity, and, per independent run,
  that run's `ci95[0]` and post-timing parity, as the timer reported them; a
  probe observation is each kernel's list of failing probe sizes. Whether
  the timer or the probes did what they reported is not modelled (see
  `gpu-mutants.tsv`);
- two pieces of gate-version-3 arithmetic, trusted Go facts: whether every
  run's seed is draw `i` of `NewPCG(seed)` (`seeds_derived`), and whether
  `between_run.spread` equals `max/min − 1` computed in float64
  (`spread_exact`). The tie computes both in Go, as it computes SHA-256;
  each is TESTED by `TestV3Validate` and Go mutants G22 and G27, not
  modelled. The model recomputes the rest of `between_run` (`r`,
  `min_median`, `max_median`) and rejects equal seeds;
- that the runs were independent (M23): the model rejects equal seeds, and
  nothing more can be checked from a receipt. Independence is TESTED only
  (`TestRunSeedsDistinct`, the `runs identical` info line, G21);
- the numbers in a gate-version-3 speedup note: the model's `Note` carries
  the note's kind, L2 mode and run count, and the tie compares that key
  with the one Go's note was built from; Go unit tests
  (`TestV3StatusNote`) check the numbers.

Everything else `Verify` and `Validate` decide is recomputed in the model
from raw field values: every structural rule, the timing and correctness
consistency rules, gate-digest selection, the early stop, re-execution, the
claim statuses (`Claims`: timing, correctness and assumptions), the note,
and the assumptions line.

## Claims

All theorems are in `ReceiptModel/Proofs.lean`. "AGREE" means
`verify i = .agree …`.

| Claim | Theorem | Label |
|---|---|---|
| AGREE ⇒ both recorded binary digests equal the digests of the supplied bytes | `agree_binary_digests` | MODELED + TESTED |
| AGREE ⇒ every standard check carries the canonical definition digest | `agree_gate_digests` | MODELED + TESTED |
| AGREE ⇒ every `Validate` rule holds | `agree_valid` | MODELED + TESTED |
| AGREE ⇒ the timing section satisfies the consistency predicate `TimingSpec` (CI brackets the median, all values finite and positive, verdict = `ci95[0] >= threshold`, …) | `agree_timing_consistent` | MODELED + TESTED |
| AGREE ⇒ the correctness section satisfies `CorrectnessSpec` | `agree_correctness_consistent` | MODELED + TESTED |
| AGREE ⇒ each claim is backed by its listed check (the v0 hole) | `agree_claims_have_checks` | MODELED + TESTED |
| AGREE ⇒ every tested `n` satisfies every stated shape assumption | `agree_assumptions` | MODELED + TESTED |
| An inconsistent timing or correctness section never AGREEs | `inconsistent_timing_rejected`, `inconsistent_correctness_rejected` | MODELED + TESTED |
| Timing `reproduced` ⇒ the runner returned a timing observation in this verify, `paired-timing` is listed, and whether every observed run's `ci95[0] >= threshold` matches the recorded verdict | `reproduced_means_retimed` | MODELED + TESTED |
| A runner that skips `paired-timing` (static mode) never yields `reproduced` | `skip_never_reproduced` | MODELED + TESTED |
| A speedup note is emitted only with AGREE and timing `reproduced` | `speedup_note_needs_reproduced` | MODELED + TESTED |
| AGREE and a flushed timing section ⇒ it records `l2_bytes > 0`, `l2_scrub_bytes >= 2 × l2_bytes` and `persistence_reset` | `agree_flushed_evidence` | MODELED + TESTED |
| Timing `reproduced` ⇒ the re-timing ran in the recorded L2 mode, with that mode's evidence, and reset persistence | `retimed_in_recorded_mode` | MODELED + TESTED |
| A note "faster in isolation (m L2)" ⇒ this verify re-timed in mode m, and m is the recorded mode | `faster_note_names_retimed_mode` | MODELED + TESTED |
| AGREE and a timing section ⇒ it records the persistence reset and `1 <= post_parity.checked <= rounds` parity-checked timed candidate launches, all passed | `agree_post_parity` | MODELED + TESTED |
| Timing `reproduced` ⇒ this verify's re-timing parity-checked at least one timed candidate launch and every checked launch passed, in every run | `retimed_post_parity` | MODELED + TESTED |
| AGREE and a gate-version-3 section ⇒ at least 3 runs with distinct seeds, each consistent, and the top-level numbers are those of a run no run is below (`RunsSpec`) | `agree_runs_consistent` | MODELED + TESTED |
| AGREE on a PASS receipt ⇒ every run's `ci95[0] >= threshold`, not only the reported run's | `pass_needs_all_runs` | MODELED + TESTED |
| Timing `reproduced` on a PASS section ⇒ every observed run cleared the threshold (a NaN bound clears nothing) | `retimed_all_runs_clear` | MODELED + TESTED |
| Timing `reproduced` for a gate-version-3 section ⇒ this verify re-timed in at least 3 runs | `retimed_v3_runs` | MODELED + TESTED |
| AGREE and a passing `assumptions_check` ⇒ every probe size a kernel failed violates an assumption that kernel's own contract states | `failing_probe_violates_stated` | MODELED + TESTED |
| AGREE on a PASS receipt ⇒ its `assumptions_check`, if any, passed; a gate-version-3 section has one | `pass_needs_assumptions_pass`, `agree_v3_has_assumptions` | MODELED + TESTED |
| AGREE with the probes re-run ⇒ each kernel failed at exactly the recorded probe sizes | `agree_probes_reproduced` | MODELED + TESTED |
| Assumptions `reproduced` ⇒ this verify re-ran the probes and each kernel failed at exactly the recorded sizes | `asm_reproduced_means_probed` | MODELED + TESTED |
| A runner that skips the probes (static mode) never yields assumptions `reproduced` | `asm_skip_never_reproduced` | MODELED + TESTED |
| "assumptions unverified (static)" is printed only after an AGREE whose shape-assumptions check was skipped; "assumptions stated, not checked" only when the contracts state assumptions and there is no `assumptions_check` (gate version 2) | `asm_static_line_means_skipped`, `asm_stated_line_means_unchecked` | MODELED + TESTED |
| Static mode is blind to consistent timing forgery: swapping in any other consistent timing section with the same verdict, `n` and gate version leaves the outcome unchanged | `static_blind_to_consistent_timing` | MODELED + TESTED |
| `verify` is total and deterministic | `verify_total`, `verify_deterministic` | MODELED (by construction: no `partial`, `unsafe` or axioms); the Go side is TESTED by `FuzzVerify` |

Checker rows covered (lean-code-verification): accept-spec (all AGREE ⇒ …
rows), reject (the `inconsistent_*` rows, and the Go tamper tests),
totality (above). Completeness (an honest receipt with agreeing
observations AGREEs) is not proved; it is TESTED by the Go tests and the
differential corpus, which contains agreeing cases with flushed and gate-version-3 notes.

`agree_valid` states the rules as `valid i.r i.createdAtOK = true`, where
`valid` mirrors the Go code; the readable predicates (`TimingSpec`,
`CorrectnessSpec`, the check and assumption theorems) restate the rules that
matter most. The remaining structural rules (for example "checks is not
empty") are fenced only by `valid` itself and the differential test: the
model mutation that drops "checks is not empty" breaks no theorem.

## Trust base

From a whole-project axiom audit (`lean-audit.sh`, which builds every module
and computes each theorem's transitive axioms as `#print axioms` does), 112
theorems:

```text
lean-audit: PASS
 102 Classical.choice,Quot.sound,propext
   6 Quot.sound,propext
   4 propext
```

So the kernel plus `propext`, `Classical.choice` and `Quot.sound`. No
`sorry`, no user axioms, no `native_decide` or `bv_decide`, no
`implemented_by`, no heartbeat raises. Floats are decoded to exact integers,
so no `Float` operation (which the kernel cannot evaluate) is trusted.
`Pins.lean` fails the build if a cited theorem's statement or axiom list
changes. `.lean-audit/statements.lock` records every theorem's statement;
`lean-audit.sh -lock .lean-audit/statements.lock ReceiptModel` fails if one
changes or disappears. The lock changed once on 2026-11-19, for the L2
mode: `speedup_note_needs_reproduced` was restated because the note became
a `Note` value naming the mode (its hypothesis was two literal strings), and
five theorems were added; the post-timing parity theorems (`postOk_spec`,
`agree_post_parity`, `retimed_post_parity`) were then added without
changing a locked statement. It changed again, once, on 2026-11-20, for gate version 3, the
shape-assumptions check and `Claims`. `Outcome.agree` and `.disagree` now
carry a `Claims` structure (timing, correctness and assumptions statuses)
in place of two positional statuses, so a later claim is a new field and
restates nothing. 42 theorems were added (the claims table from
`agree_runs_consistent` on, their lemmas, `F64Order.lean`), and 23 were
restated:

- every theorem that names an outcome, because of `Claims`:
  `agree_assumptions`, `agree_binary_digests`, `agree_claims_have_checks`,
  `agree_correctness_consistent`, `agree_flushed_evidence`,
  `agree_gate_digests`, `agree_post_parity`, `agree_timing_consistent`,
  `agree_valid`, `inconsistent_correctness_rejected`,
  `inconsistent_timing_rejected`, `verify_agree_pre`; the reproduced-timing
  theorems take `cl.timing = .reproduced` as a hypothesis
  (`reproduced_means_retimed`, `retimed_in_recorded_mode`,
  `retimed_post_parity`), and `skip_never_reproduced` and
  `speedup_note_needs_reproduced` state it as a conclusion;
- `reproduced_means_retimed` now compares every observed run's bound
  (`obsClears`), and `retimed_post_parity` covers every run;
- `speedup_note_needs_reproduced` and `faster_note_names_retimed_mode` take
  the run count the note now carries (`Note.faster m k`);
- `static_blind_to_consistent_timing` and `valid_timing_swap` gained the
  hypothesis that the swapped section has the same gate version (a
  version-3 section requires `assumptions_check`, so swapping version 2 for
  3 can change validity);
- `digest_timing_swap`, `step_timing_swap` and `run_timing_swap` changed
  only because the receipt, the inputs and the verify state gained fields.

`agree_timing_consistent` keeps its conclusion, `TimingSpec t`; `TimingSpec`
gained `runs_rule` for gate version 3.

The executable `receiptmodel` is compiled by the Lean compiler; the
differential test trusts that compilation, the proofs do not.

## Ties

| Tie | Mutation shown to fail it |
|---|---|
| `TestLeanGolden` (`../lean_tie_test.go`): regenerates 1000 cases from a fixed seed (honest receipts, adversarial mutations at boundaries: NaN, ±Inf, ±0, subnormals, Unicode spaces, host paths, swapped binaries, dropped/duplicated/renamed checks, consistent timing forgery, shape assumptions, gate-version-3 runs (too few, equal or underived seeds, best run at top level, one run below threshold, forged between_run), probe results (unstated assumptions kept PASS, wrong probe set or n0, failing lists out of order), bound tolerances; runners that agree, disagree, skip, error or return nil), checks their digest, and compares `Verify`'s decision (outcome, the timing, correctness and assumptions statuses, every field's agreement, the note's key and, where it has no float, its text, the stated assumptions, the assumptions line) to `testdata/cases.golden`; each case is compared again with every well-formed `tool_sha256` replaced by a random digest. Runs without Lean. | every row of `go-mutants.tsv` |
| `TestLeanLive`, opt-in with `RECEIPT_LEAN_LIVE=1`: builds the model with `lake`, runs 20000 fresh random cases through `receiptmodel`, compares. | every row of `go-mutants.tsv`; and the model mutation "drop the `..` check on source_hint" (no proof covers it), caught on the first run |
| Proof mutations, `mutations.tsv` | all 33 rows break a proof |
| Pins | adding a hypothesis to `static_blind_to_consistent_timing`, and an axiom to `speedup_note_needs_reproduced`, each fail `Pins.lean` |

`go-mutants.tsv` (all killed):

| Mutant | Caught by |
|---|---|
| G1 skip the candidate digest check | TestLeanGolden, TestLeanLive, TestVerifyTamperMatrix, TestVerifyCLITamperAndExitCodes |
| G2 accept a CI that does not bracket the median | TestLeanGolden, TestLeanLive, TestValidateRejectsInvalidReceipts |
| G3 static mode prints a speedup | TestLeanGolden, TestLeanLive, TestVerifyTamperMatrix, TestVerifyCLITamperAndExitCodes |
| G4 ignore a missing timing device name | TestValidateRejectsInvalidReceipts, TestLeanLive |
| G5 accept a timing section with no `paired-timing` check (v0 rule) | TestLeanGolden, TestLeanLive, TestValidateRejectsInvalidReceipts, TestVerifyCLITamperAndExitCodes |
| G6 accept a correctness section with no `device-parity` check (v0 rule) | the same four |
| G7 skip the shape-assumption check | TestLeanGolden, TestLeanLive, TestValidateRejectsInvalidReceipts, TestVerifyCLITamperAndExitCodes |
| G8 count a skipped timing check as re-run | TestLeanGolden, TestLeanLive, TestVerifyTamperMatrix, TestVerifyCLITamperAndExitCodes |
| G9 skip the baseline digest check | TestLeanGolden, TestLeanLive, TestVerifyTamperMatrix |
| G10 report claim statuses after a DISAGREE | TestLeanGolden, TestLeanLive, TestVerifyTamperMatrix |
| G11 accept a re-timing in another L2 mode (producer claims flushed, timer ran warm) | TestLeanGolden, TestVerifyTamperMatrix |
| G12 accept a flushed section whose scrub is smaller than twice the L2 | TestLeanGolden, TestValidateRejectsInvalidReceipts, TestVerifyTamperMatrix |
| G13 drop the `l2` parameter from the flushed paired-timing digest | TestLeanGolden, TestPairedTimingGateDigestPinned |
| G14 accept a re-timing without the persistence reset | TestLeanGolden, TestVerifyTamperMatrix |
| G15 drop the L2 mode from the speedup note | TestLeanGolden, TestStatusNote, TestVerifyTamperMatrix, the examples |
| G16 accept a timing section with no `post_parity` | TestLeanGolden, TestVerifyCLITamperAndExitCodes |
| G17 accept a `post_parity` with a failed checked launch | TestLeanGolden, TestValidateRejectsInvalidReceipts, TestVerifyCLITamperAndExitCodes |
| G18 ignore the re-timing's own post-timing parity | TestLeanGolden, TestVerifyTamperMatrix |
| G19 drop `post_parity` from the paired-timing digest | TestLeanGolden, TestPairedTimingGateDigestPinned |
| G20 accept a timing section without `persistence_reset` | TestLeanGolden, TestValidateRejectsInvalidReceipts |
| G21 (M23) accept equal run seeds | TestV3Validate |
| G22 accept run seeds not drawn from the timing seed | TestV3Validate |
| G23 (M25) accept two runs | TestV3Validate |
| G24 (M24) accept top-level numbers that are not the worst run's | TestLeanGolden, TestV3Validate |
| G25 take the first run as the worst | TestLeanGolden, TestV3Validate, TestVerifyV3 |
| G26 break a worst-run tie toward the last run | TestLeanGolden, TestWorstRun |
| G27 accept a forged `between_run` | TestLeanGolden, TestV3Validate |
| G28 accept a run whose CI does not bracket its median | TestLeanGolden, TestV3Validate |
| G29 accept a run whose post-timing parity failed | TestV3Validate |
| G30 verify checks only the first re-timed run | TestLeanGolden, TestVerifyV3 |
| G31 verify passes if any re-timed run clears the threshold | TestLeanGolden, TestVerifyV3 |
| G43 a re-timing whose run 2 has a NaN bound agrees | TestLeanGolden, TestVerifyV3 |
| G32 verify checks only the first run's post-timing parity | TestVerifyV3 |
| G33 verify accepts fewer than 3 re-timed runs | TestLeanGolden, TestVerifyV3 |
| G34 judge failing probes against both contracts' assumptions | TestAssumptionsVerdictPerArtifact |
| G35 accept an `assumptions_check` verdict the results contradict | TestAssumptionsValidate |
| G36 accept a probe set other than `ProbeSet(n0)` | TestAssumptionsValidate |
| G37 accept `n0` other than `correctness.input.n` | TestLeanGolden, TestAssumptionsValidate |
| G38 accept failing probes that are not a subsequence of the probes | TestAssumptionsValidate |
| G39 accept a gate-version-3 section without `assumptions_check` | TestV3Validate |
| G41 verify takes the recorded shape-assumptions verdict | TestLeanGolden (only the tie) |
| G42 verify ignores the candidate's re-run probe results | TestLeanGolden, TestVerifyAssumptions |
| G44 drop the `assumptions unverified (static)` line | TestLeanGolden |
| G45 report assumptions `reproduced` without re-running the probes | TestLeanGolden, TestVerifyAssumptions |
| G46 a gate-version-3 note key without its run count | TestLeanGolden |
| G47 the shape-assumptions digest names another input guard | TestShapeAssumptionsGateDigestPinned, TestLeanGolden |
| G48 (M27) upgrade the timing status when the recorded tool digest matches the verifier's | TestVerifyIgnoresToolDigest |
| G49 (M28) DISAGREE when a recorded tool digest differs from the verifier's | TestVerifyIgnoresToolDigest (M26), TestLeanGolden, TestVerifyTamperMatrix and three more |
| G50 report every tool digest as matching the verifier | TestVerifyToolInfo |

G40 (top-level PASS ignores a failed `assumptions_check`) was dropped as
equivalent: the `shape-assumptions` check mirrors the section's verdict and
a PASS needs every check to pass.

`gpu-mutants.tsv`, on a GB10 under gpu-lock (`CUDA_KERNELCHECK_NATIVE=1
go test -run 'TestPairedTimingL2Native|TestFalseWinsNative'
./x/obs/diag/kernelcheck`). All killed; each is TESTED on that one device,
in one run:

| Mutant | First failure |
|---|---|
| K1 skip the persistence reset | a persisting pool plus an `evict_last` kernel ran both sides warm under flushed timing: baseline 80.43 µs vs cold 86.75 µs |
| K2 hold the persisting limit at 0 without `cuCtxResetPersistingL2Cache` | the same: baseline 80.61 µs vs cold 86.62 µs |
| K3 flushed mode without the scrub | flushed baseline 12.86 µs not slower than warm 13.30 µs at `n = 2^20` |
| K4 verify re-times in warm mode whatever the receipt records | live verify of a flushed receipt disagrees |
| K5 do not zero scratch before each launch | `vecadd_once` latches: post-timing parity 5 of 5 checked launches fail |
| K6 count every post-timing check as passed | `vecadd_once_global` gets a PASS receipt |

K2 survived an earlier version of the test that checked only the
candidate's median; the test now requires both sides cold.

The same test, at commit 128f7972f9 (before separate scratch and
post-timing parity), gives `vecadd_once` a PASS receipt: median speedup
1.1441, 95% CI [1.1045, 1.1942].

Bound-mode mutants (receipt-contract's M37–M41 and four of the receipt
rules), all killed; the kernelcheck rows are outside the model, so only Go
tests catch them:

| Mutant | Caught by |
|---|---|
| M37 compare against `float32(ref)` | TestCheckOutputsBound (kernelcheck) |
| M38 PASS with nothing certified, in kernelcheck | TestCheckOutputsBoundErrors (kernelcheck) |
| M38 accept `certified == 0` in Validate | TestToleranceBound, TestLeanGolden, TestLeanLive |
| M39 drop the `(1 + 2⁻⁴⁰)` slack | TestCheckOutputsBound (kernelcheck) |
| M40 accept a forged `err_sha256` | TestCheckOutputsBoundErrors (kernelcheck) |
| M41 count a NaN result as a pass | TestCheckOutputsBound (kernelcheck) |
| B1 skip `certified + uncertified == n` | TestToleranceBound, TestLeanGolden, TestLeanLive |
| B2 allow `mismatches > certified` | TestToleranceBound, TestLeanGolden, TestLeanLive |
| B3 bound mode always passes | TestToleranceBound, TestLeanGolden, TestLeanLive |
| B4 accept a negative `uncertified` | TestToleranceBound, TestLeanGolden, TestLeanLive |

## Not covered

- **Hardware timing truth.** A re-timing verify reproduces a verdict on the
  verifying machine; nothing here says the numbers are true, and a static
  verify says nothing about timing at all (`static_blind_to_consistent_timing`
  proves it cannot).
- **Cubin semantics.** The static contract is a set of ELF and SASS facts,
  compared as one bit here. Whether the kernel computes the right thing for
  untested inputs is `cudabin equiv`'s job.
- **Producer honesty and identity.** There is no signature.
- **Unstated shape assumptions beyond the probes.** The shape-assumptions
  check finds an unstated assumption only at the probe sizes
  (`../VERIFY.md`, "Shape assumptions"); a gate-version-2 receipt has no
  check at all.
- **What the probes did.** A probe observation is the runner's list of
  failing sizes. That kernelcheck's probes run in separate processes with
  guarded tails is not modelled; `TestShapeAssumptionsNative` and the
  `gpu-mutants.tsv` rows K9 and K10 test it on a GB10 and have not yet run.
- **Independence of the runs.** Separate processes share the device, its
  clocks and the driver; the model takes the runs as given. That each run
  used the order seed it records is the timer's word: a timer that reused
  one seed would produce a receipt no check here can tell apart.
- **What the timer did.** The L2 and `post_parity` fields of a timing
  observation are the timer's report. That kernelcheck's timer scrubs,
  resets, zeroes scratch and checks parity after timing is TESTED on a GB10
  by `TestPairedTimingL2Native`, `TestFalseWinsNative` and
  `gpu-mutants.tsv`, not modelled.
  In warm mode, in-kernel L2 policy in either kernel is part of what is
  measured (`../VERIFY.md`, "L2 mode").
- SHA-256, the gate-digest encoding, RFC 3339 parsing and the runner's own
  measurements, which are inputs to the model.
- The CLI's file resolution and printing (`verifycmd`), beyond the tests.
- That the model matches Go outside the sampled cases (the label is TESTED,
  not PROVED).

## Reproduce

```sh
cd nvidia/x/host/receipt/lean
lake build            # model, proofs, receiptmodel, and Pins.lean, which
                      # checks each cited theorem's statement and axioms
cd .. && go test -run 'TestLean|FuzzVerify' .   # golden tie, no Lean needed
RECEIPT_LEAN_LIVE=1 go test -run TestLeanLive . # live tie: runs lake build
```

Regenerate the golden after an intended change to the model or the
generator:

```sh
go test -run TestLeanGolden -write-lean-corpus=$DIR/cases.jsonl .
(cd lean && lake exe receiptmodel <$DIR/cases.jsonl >testdata/cases.golden)
```
