import ReceiptModel.Validate

/-!
# `receipt.Verify`

`verify i` mirrors verify.go: digest fields, `receipt.validate`, standard gate
definition digests, an early stop if any of those disagree, then re-execution
of each listed check through the runner. Field names match the Go
`FieldResult.Field` values, except that every vendor-extension comparison is
collapsed into one `static.facts` field.
-/

namespace ReceiptModel

/-- What this verify established about one claim (timing or correctness). -/
inductive Status where
  /-- The check was re-run in this verify (and, under AGREE, agreed). -/
  | reproduced
  /-- The receipt lists the check, but the runner skipped it. -/
  | skipped
  /-- The receipt has the section but the check did not run: it is not
  listed, or verify stopped before re-execution. -/
  | notRun
  /-- The receipt has no such section. -/
  | notClaimed
  deriving Repr, DecidableEq, Inhabited

abbrev Fields := List (String × Bool)

/-- What a verify established about each claim of the receipt
(`VerifyReport.Timing`, `.Correctness` and `.AssumptionsCheck`). New claims
are new fields: theorems name the fields they use, so adding one restates
nothing. -/
structure Claims where
  timing : Status
  corr : Status
  asm : Status
  deriving Repr, DecidableEq, Inhabited

inductive Outcome where
  /-- Exit 2: runner error or a check with no runner. -/
  | error
  | disagree (fs : Fields) (c : Claims)
  | agree (fs : Fields) (c : Claims)
  deriving Repr, DecidableEq, Inhabited

/-- `ExpectedCheckDigest`: the canonical digest for a standard check name,
`none` for a custom name or when the section it is computed from is absent. -/
def expectedDigest (i : Inputs) (name : String) : Option String :=
  if name == "static-contract" then some i.gate.static
  else if name == "device-parity" then
    if i.r.correctness.isSome then some i.gate.parity else none
  else if name == "shape-assumptions" then
    if i.r.assumptionsCheck.isSome then some i.gate.assumptions else none
  else if name == "paired-timing" then
    if i.r.timing.isSome then some i.gate.timing else none
  else none

def digestFieldsFrom (i : Inputs) : Nat → List Check → Fields
  | _, [] => []
  | k, c :: cs =>
    (match expectedDigest i c.name with
     | some d => [(s!"checks[{k}].definition_digest", c.definitionDigest == d)]
     | none => []) ++ digestFieldsFrom i (k + 1) cs

def digestFields (i : Inputs) : Fields := digestFieldsFrom i 0 i.r.checks

/-- Steps 1–3. -/
def preFields (i : Inputs) : Fields :=
  [("baseline.sha256", i.r.baseline.sha256 == i.baseDigest),
   ("candidate.sha256", i.r.candidate.sha256 == i.candDigest),
   ("receipt.validate", valid i.r i.createdAtOK)] ++ digestFields i

/-- State threaded through step 4: fields so far, and which of
`device-parity` and `paired-timing` the runner actually ran. -/
structure St where
  fs : Fields
  corrRan : Bool
  timRan : Bool
  asmRan : Bool

def corrFields (i : Inputs) (c : Check) (o : CorrObs) : Fields :=
  [("checks.device-parity.verdict", o.verdict == c.verdict)] ++
  match i.r.correctness with
  | none => []
  | some rc =>
    [("correctness.verdict", o.verdict == rc.verdict),
     ("correctness.mismatches", o.mismatches == rc.mismatches)] ++
    (if rc.tolerance.mode == "bit_exact" then
      [("correctness.max_ulp", o.maxULP == rc.maxULP),
       ("correctness.max_abs_diff", F64.eq o.maxAbsDiff rc.maxAbsDiff)]
     else [])

/-- `obsClears`: every observed run's CI lower bound, or the single run's
when there are no runs, is at least `thr`. -/
def obsClears (thr : F64) (o : TimObs) : Bool :=
  if o.runs.isEmpty then F64.le thr o.ci0 else o.runs.all (F64.le thr ·.ci0)

/-- The verdict a re-timing observation implies: every observed run's CI
lower bound clears the recorded threshold. -/
def obsTimingVerdict (i : Inputs) (o : TimObs) : String :=
  match i.r.timing with
  | some t => if obsClears t.threshold o then pass else fail
  | none => fail

/-- One post-timing parity record of a re-timing: at least one timed
candidate launch checked, and all passed. -/
def postObsOk1 : Option PostParity → Bool
  | some q => 0 < q.checked && q.passed == q.checked
  | none => false

/-- `obsPostParity`: every observed run's record is good, or the single
run's when there are no runs. -/
def postObsOk (o : TimObs) : Bool :=
  if o.runs.isEmpty then postObsOk1 o.postParity
  else o.runs.all (postObsOk1 ·.postParity)

def timFields (i : Inputs) (c : Check) (o : TimObs) : Fields :=
  [("checks.paired-timing.verdict", obsTimingVerdict i o == c.verdict)] ++
  match i.r.timing with
  | none => []
  | some t =>
    [("timing.verdict", obsTimingVerdict i o == t.verdict),
     ("timing.l2", l2Mode o.l2 == l2Mode t.l2 &&
        l2Ok (l2Mode o.l2) o.l2Bytes o.l2ScrubBytes o.persistenceReset),
     ("timing.persistence_reset", o.persistenceReset),
     ("timing.post_parity", postObsOk o)] ++
    (if t.runs.isEmpty then [] else [("timing.runs", decide (3 ≤ o.runs.length))])

def asmFields (i : Inputs) (c : Check) (o : AsmObs) : Fields :=
  [("checks.shape-assumptions.verdict", asmVerdict i.r o.baseFailing o.candFailing == c.verdict)] ++
  match i.r.assumptionsCheck with
  | none => []
  | some a =>
    [("assumptions_check.results.baseline", o.baseFailing == a.baseFailing),
     ("assumptions_check.results.candidate", o.candFailing == a.candFailing)]

/-- Re-execute one check. `none` is an ERROR. -/
def step (i : Inputs) (s : St) (c : Check) : Option St :=
  if c.name == "static-contract" then
    match i.static with
    | .skip => some s
    | .err => none
    | .obs o =>
      some { s with fs := s.fs ++ [("checks.static-contract.verdict", o.verdict == c.verdict)] ++
        (if i.r.nvidia.isSome then [("static.facts", o.factsAgree)] else []) }
  else if c.name == "device-parity" then
    match i.parity with
    | .skip => some s
    | .err => none
    | .obs o => some { s with fs := s.fs ++ corrFields i c o, corrRan := true }
  else if c.name == "shape-assumptions" then
    match i.assumptions with
    | .skip => some s
    | .err => none
    | .obs o => some { s with fs := s.fs ++ asmFields i c o, asmRan := true }
  else if c.name == "paired-timing" then
    match i.timing with
    | .skip => some s
    | .err => none
    | .obs o => some { s with fs := s.fs ++ timFields i c o, timRan := true }
  else none

def runChecks (i : Inputs) : List Check → St → Option St
  | [], s => some s
  | c :: cs, s => (step i s c).bind (runChecks i cs)

def allAgree (fs : Fields) : Bool := fs.all (·.2)

def listed (r : Receipt) (name : String) : Bool := r.checks.any (·.name == name)

/-- The status of a claim, from whether its section exists, whether its
check is listed, and whether it ran. -/
def status (present listedCheck ran : Bool) : Status :=
  if !present then .notClaimed
  else if ran then .reproduced
  else if listedCheck then .skipped
  else .notRun

/-- The claims' statuses once the checks ran with result `s`. -/
def claims (r : Receipt) (s : St) : Claims :=
  { timing := status r.timing.isSome (listed r "paired-timing") s.timRan
    corr := status r.correctness.isSome (listed r "device-parity") s.corrRan
    asm := status r.assumptionsCheck.isSome (listed r "shape-assumptions") s.asmRan }

def verify (i : Inputs) : Outcome :=
  let pre := preFields i
  if !allAgree pre then
    .disagree pre
      { timing := status i.r.timing.isSome false false
        corr := status i.r.correctness.isSome false false
        asm := status i.r.assumptionsCheck.isSome false false }
  else
    match runChecks i i.r.checks ⟨pre, false, false, false⟩ with
    | none => .error
    | some s => if allAgree s.fs then .agree s.fs (claims i.r s) else .disagree s.fs (claims i.r s)

/-- The qualification `cudabin verify` prints after AGREE
(`VerifyReport.StatusNote`). -/
inductive Note where
  | none
  | rejected
  /-- "faster in isolation (<mode> L2, 1 run; …), not verified end to end"
  for a version-2 section; with `runs` for version 3, whose medians and
  worst CI the model does not format. -/
  | faster (mode : String) (runs : Nat)
  | endToEnd
  | unverifiedStatic
  | unverified
  deriving Repr, DecidableEq, Inhabited

def Note.str : Note → String
  | .none => ""
  | .rejected => "rejected"
  | .faster m 0 => s!"faster in isolation ({m} L2, 1 run; between-run spread not measured), not verified end to end"
  | .faster m r => s!"faster in isolation ({m} L2), {r} runs, medians *, worst CI *, not verified end to end"
  | .endToEnd => "verified end to end"
  | .unverifiedStatic => "timing unverified (static)"
  | .unverified => "timing unverified"

/-- The timing section's L2 mode; warm when there is no section, as
`(*Timing).L2Mode` does for a nil section. -/
def timingMode (r : Receipt) : String :=
  match r.timing with
  | some t => l2Mode t.l2
  | none => "warm"

/-- Only a reproduced timing claim on a PASS receipt yields a speedup
statement, and it names the recorded L2 mode. -/
def note (r : Receipt) : Outcome → Note
  | .agree _ c =>
    if r.verdict != pass then .rejected
    else match c.timing with
      | .reproduced => if r.endToEnd.isNone then .faster (timingMode r) ((r.timing.map (·.runs.length)).getD 0) else .endToEnd
      | .skipped => .unverifiedStatic
      | _ => .unverified
  | _ => .none

/-- The assumptions line `cudabin verify` prints after AGREE (an entry of
`VerifyReport.Info`): stated but with no shape-assumptions section (a
gate-version-2 receipt), or a section this verify skipped (static mode). -/
def asmLine (r : Receipt) : Outcome → String
  | .agree _ c =>
    match c.asm with
    | .notClaimed =>
      if (r.baseline.launch.assumes ++ r.candidate.launch.assumes).isEmpty then ""
      else "assumptions stated, not checked"
    | .skipped => "assumptions unverified (static)"
    | _ => ""
  | _ => ""

end ReceiptModel
