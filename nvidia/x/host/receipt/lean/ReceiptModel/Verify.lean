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

inductive Outcome where
  /-- Exit 2: runner error or a check with no runner. -/
  | error
  | disagree (fs : Fields) (timing corr : Status)
  | agree (fs : Fields) (timing corr : Status)
  deriving Repr, DecidableEq, Inhabited

/-- `ExpectedCheckDigest`: the canonical digest for a standard check name,
`none` for a custom name or when the section it is computed from is absent. -/
def expectedDigest (i : Inputs) (name : String) : Option String :=
  if name == "static-contract" then some i.gate.static
  else if name == "device-parity" then
    if i.r.correctness.isSome then some i.gate.parity else none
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

/-- The verdict a re-timing observation implies: the observed CI lower
bound clears the recorded threshold. -/
def obsTimingVerdict (i : Inputs) (o : TimObs) : String :=
  match i.r.timing with
  | some t => if F64.le t.threshold o.ci0 then pass else fail
  | none => fail

/-- The re-timing parity-checked at least one timed candidate launch, and
all checked launches passed. -/
def postObsOk : Option PostParity → Bool
  | some q => 0 < q.checked && q.passed == q.checked
  | none => false

def timFields (i : Inputs) (c : Check) (o : TimObs) : Fields :=
  [("checks.paired-timing.verdict", obsTimingVerdict i o == c.verdict)] ++
  match i.r.timing with
  | none => []
  | some t =>
    [("timing.verdict", obsTimingVerdict i o == t.verdict),
     ("timing.l2", l2Mode o.l2 == l2Mode t.l2 &&
        l2Ok (l2Mode o.l2) o.l2Bytes o.l2ScrubBytes o.persistenceReset),
     ("timing.persistence_reset", o.persistenceReset),
     ("timing.post_parity", postObsOk o.postParity)]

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

def verify (i : Inputs) : Outcome :=
  let pre := preFields i
  if !allAgree pre then
    .disagree pre
      (status i.r.timing.isSome false false)
      (status i.r.correctness.isSome false false)
  else
    match runChecks i i.r.checks ⟨pre, false, false⟩ with
    | none => .error
    | some s =>
      let ts := status i.r.timing.isSome (listed i.r "paired-timing") s.timRan
      let cs := status i.r.correctness.isSome (listed i.r "device-parity") s.corrRan
      if allAgree s.fs then .agree s.fs ts cs else .disagree s.fs ts cs

/-- The qualification `cudabin verify` prints after AGREE
(`VerifyReport.StatusNote`). -/
inductive Note where
  | none
  | rejected
  /-- "faster in isolation (<mode> L2), not verified end to end" -/
  | faster (mode : String)
  | endToEnd
  | unverifiedStatic
  | unverified
  deriving Repr, DecidableEq, Inhabited

def Note.str : Note → String
  | .none => ""
  | .rejected => "rejected"
  | .faster m => s!"faster in isolation ({m} L2), not verified end to end"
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
  | .agree _ .reproduced _ =>
    if r.verdict != pass then .rejected
    else if r.endToEnd.isNone then .faster (timingMode r)
    else .endToEnd
  | .agree _ .skipped _ =>
    if r.verdict != pass then .rejected else .unverifiedStatic
  | .agree _ _ _ =>
    if r.verdict != pass then .rejected else .unverified
  | _ => .none

end ReceiptModel
