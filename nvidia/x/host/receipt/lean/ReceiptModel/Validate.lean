import ReceiptModel.Types
import ReceiptModel.Str

/-!
# `Receipt.Validate`

`valid r createdAtOK` is `true` iff validate.go's `Validate` returns nil.
Each definition below mirrors one Go function; the order of the conjuncts
does not matter, because `Verify` records only whether `Validate` failed,
not which rule failed.
-/

namespace ReceiptModel
open Str

def pass : String := "PASS"
def fail : String := "FAIL"

def verdictValid (v : String) : Bool := v == pass || v == fail

/-- `isPowerOfTwo`. -/
def pow2 (n : Int) : Bool := 0 < n && (n.toNat &&& (n.toNat - 1)) == 0

def allPos (l : List Int) : Bool := l.all (fun d => 0 < d)

def GridRule.ok (g : GridRule) : Bool :=
  let zeroDims := g.dims.all (· == 0)
  if g.mode == "ceil_div_1d" then
    0 < g.elemsPerProgram && zeroDims && g.tileM == 0 && g.tileN == 0
  else if g.mode == "fixed" then
    allPos g.dims && g.elemsPerProgram == 0 && g.tileM == 0 && g.tileN == 0
  else if g.mode == "tile_2d" then
    0 < g.tileM && 0 < g.tileN && g.elemsPerProgram == 0 && zeroDims
  else false

def ArgSpec.ok (a : ArgSpec) : Bool :=
  (a.kind == "global_ptr" || a.kind == "scalar" || a.kind == "tensor_map") &&
  0 ≤ a.sizeBytes &&
  (a.alignBytes == 0 || pow2 a.alignBytes) &&
  !hasHostPath a.name

def LaunchContract.ok (lc : LaunchContract) : Bool :=
  lc.grid.ok && allPos lc.block &&
  (match lc.cluster with | some c => allPos c | none => true) &&
  0 ≤ lc.paramOffset &&
  lc.args.all ArgSpec.ok &&
  lc.assumes.all (fun (p, m) => p == "n" && 0 < m)

def KernelArtifact.ok (ka : KernelArtifact) : Bool :=
  validDigest ka.sha256 &&
  (ka.sourceHint == "" ||
    !(containsAny ka.sourceHint ['/', '\\'] || ka.sourceHint == "." ||
      ka.sourceHint == ".." || contains ka.sourceHint "..")) &&
  !(blank ka.kernel || containsAny ka.kernel [' ', '\t', '\r', '\n']) &&
  ka.launch.ok

/-- `boundFormats`: the dtype vocabulary, plus tf32. -/
def boundFormats : List String :=
  ["f64", "f32", "f16", "bf16", "f8e4m3", "f8e5m2", "f6e3m2", "f6e2m3", "f4e2m1",
   "i64", "i32", "i16", "i8", "u64", "u32", "u16", "u8", "bool", "tf32"]

/-- `BoundRef.validate`. -/
def BoundRef.ok (b : BoundRef) : Bool :=
  let p := b.precision
  validDigest b.refSHA256 && validDigest b.errSHA256 &&
  !blank b.source && !blank b.algorithm &&
  [p.input, p.operand, p.compute, p.accumulate, p.output].all (boundFormats.contains ·) &&
  p.mathUnits.finitePos &&
  0 < b.certified && 0 ≤ b.uncertified &&
  b.maxLooseness.finitePos && F64.le b.maxLooseness F64.one &&
  b.looseness.finiteNonNeg && F64.le b.looseness b.maxLooseness

def Tolerance.ok (t : Tolerance) : Bool :=
  if t.mode == "bit_exact" then
    (match t.maxULP with | some u => u == 0 | none => true) &&
    t.atol.isNone && t.rtol.isNone && t.bound.isNone
  else if t.mode == "ulp" then
    t.maxULP.isSome && t.atol.isNone && t.rtol.isNone && t.bound.isNone
  else if t.mode == "abs_rel" then
    (match t.atol, t.rtol with
     | some a, some r => a.finiteNonNeg && r.finiteNonNeg
     | _, _ => false) &&
    t.maxULP.isNone && t.bound.isNone
  else if t.mode == "bound" then
    t.maxULP.isNone && t.atol.isNone && t.rtol.isNone &&
    (match t.bound with | some b => b.ok | none => false)
  else false

/-- The verdict the correctness metrics imply (the `wantPass` switch). -/
def Correctness.wantPass (c : Correctness) : Bool :=
  if c.tolerance.mode == "bit_exact" then
    c.mismatches == 0 && c.maxULP == 0 && F64.eq c.maxAbsDiff F64.zero
  else if c.tolerance.mode == "ulp" then
    c.mismatches == 0 && (match c.tolerance.maxULP with
      | some m => decide (c.maxULP ≤ m) | none => false)
  else if c.tolerance.mode == "abs_rel" then
    c.mismatches == 0
  else if c.tolerance.mode == "bound" then
    c.mismatches == 0
  else false

def Correctness.ok (c : Correctness) : Bool :=
  !blank c.workload && !blank c.reference && !blank c.generator &&
  0 < c.n && !blank c.dtype && allPos c.dims &&
  c.tolerance.ok && c.maxAbsDiff.finiteNonNeg &&
  0 ≤ c.mismatches && c.mismatches ≤ c.n &&
  (match c.tolerance.bound with
   | some b => b.certified + b.uncertified == c.n && c.mismatches ≤ b.certified
   | none => true) &&
  verdictValid c.verdict && !hasHostPath c.detail &&
  (c.verdict == (if c.wantPass then pass else fail))

/-- `Timing.L2Mode`: an empty mode means warm. -/
def l2Mode (s : String) : String := if s == "" then "warm" else s

/-- `Timing.validateL2`: a warm section records no scrub; a flushed one
records the L2 size, a scrub of at least twice that, and the persistence
reset; any other mode is invalid. -/
def l2Ok (mode : String) (l2Bytes scrub : Int) (reset : Bool) : Bool :=
  0 ≤ l2Bytes &&
  (if mode == "warm" then scrub == 0
   else if mode == "flushed" then 0 < l2Bytes && 2 * l2Bytes ≤ scrub && reset
   else false)

/-- `(*PostParity).validate`: between 1 and `rounds` timed candidate launches
were checked, and all passed. -/
def postOk (p : Option PostParity) (rounds : Int) : Bool :=
  match p with
  | some q => 0 < q.checked && q.checked ≤ rounds && q.passed == q.checked
  | none => false

/-- The version-2 consistency of one run (`validateRuns`' per-run loop). -/
def TimingRun.ok (rounds : Int) (x : TimingRun) : Bool :=
  x.baselineMedianUs.finitePos && x.candidateMedianUs.finitePos &&
  x.medianSpeedup.finitePos && x.ci0.finitePos && x.ci1.finitePos &&
  !(F64.lt x.medianSpeedup x.ci0 || F64.lt x.ci1 x.medianSpeedup) &&
  postOk x.postParity rounds

/-- `WorstRun`: the first run with the smallest CI95 lower bound. -/
def worstRun : List TimingRun → Option TimingRun
  | [] => none
  | x :: xs => some (xs.foldl (fun w y => if F64.lt y.ci0 w.ci0 then y else w) x)

def seedsDistinct : List TimingRun → Bool
  | [] => true
  | x :: xs => xs.all (·.seed != x.seed) && seedsDistinct xs

/-- The smallest and largest run median (`SummarizeRuns`). -/
def minMedian : List TimingRun → Option F64
  | [] => none
  | x :: xs => some (xs.foldl (fun m y => if F64.lt y.medianSpeedup m then y.medianSpeedup else m) x.medianSpeedup)

def maxMedian : List TimingRun → Option F64
  | [] => none
  | x :: xs => some (xs.foldl (fun m y => if F64.lt m y.medianSpeedup then y.medianSpeedup else m) x.medianSpeedup)

def optEq : Option F64 → F64 → Bool
  | some a, b => F64.eq a b
  | none, _ => false

/-- The top-level numbers are the worst run's. -/
def topIsWorst (t : Timing) : Bool :=
  match worstRun t.runs with
  | some w =>
    F64.eq t.baselineMedianUs w.baselineMedianUs && F64.eq t.candidateMedianUs w.candidateMedianUs &&
    F64.eq t.medianSpeedup w.medianSpeedup && F64.eq t.ci0 w.ci0 && F64.eq t.ci1 w.ci1 &&
    t.postParity == w.postParity
  | none => false

def betweenOk (t : Timing) : Bool :=
  match t.betweenRun with
  | some b => b.r == t.runs.length && optEq (minMedian t.runs) b.minMedian &&
      optEq (maxMedian t.runs) b.maxMedian && t.spreadExact
  | none => false

/-- `Timing.validateRuns`: a gate-version-3 section has at least three runs
with distinct, derived seeds, each consistent, the worst run's numbers at
top level, and a recomputed between_run; a version-2 section has no
between_run. -/
def runsOk (t : Timing) : Bool :=
  if t.runs.isEmpty then t.betweenRun.isNone
  else 3 ≤ t.runs.length && seedsDistinct t.runs && t.seedsDerived &&
    t.runs.all (TimingRun.ok t.rounds) && topIsWorst t && betweenOk t

/-- `Timing.validate`: the statistic-consistency predicate. -/
def Timing.ok (t : Timing) : Bool :=
  0 < t.n && 0 ≤ t.warmup && 10 ≤ t.rounds &&
  !blank t.orderRandomization && 100 ≤ t.bootstrapResamples &&
  t.baselineMedianUs.finitePos && t.candidateMedianUs.finitePos &&
  t.medianSpeedup.finitePos && t.ci0.finitePos && t.ci1.finitePos &&
  !(F64.lt t.medianSpeedup t.ci0 || F64.lt t.ci1 t.medianSpeedup) &&
  t.threshold.finitePos &&
  !blank t.deviceName && !blank t.driverVersion &&
  !hasHostPath t.deviceName && !hasHostPath t.driverVersion &&
  !hasHostPath t.detail &&
  verdictValid t.verdict &&
  (t.verdict == (if F64.le t.threshold t.ci0 then pass else fail)) &&
  l2Ok (l2Mode t.l2) t.l2Bytes t.l2ScrubBytes t.persistenceReset &&
  t.persistenceReset && postOk t.postParity t.rounds && runsOk t

/-- `ProbeSet`: n0−1, n0−2, n0−3, n0−4, n0−8, n0−15, n0+1, 1, 3, 17, 1023
and 4097, positive values only, first occurrences, in that order. -/
def probeSet (n0 : Int) : List Int :=
  ([n0 - 1, n0 - 2, n0 - 3, n0 - 4, n0 - 8, n0 - 15, n0 + 1, 1, 3, 17, 1023, 4097].filter (0 < ·)).foldl
    (fun acc v => if acc.contains v then acc else acc ++ [v]) []

/-- `violates`: n breaks some stated assumption. -/
def violates (as : List (String × Int)) (n : Int) : Bool :=
  as.any fun (_, m) => 0 < m && n % m != 0

/-- `AssumptionsVerdict`: PASS iff every failing probe of each artifact
violates an assumption that artifact's own contract states. -/
def asmVerdict (r : Receipt) (bf cf : List Int) : String :=
  if bf.all (violates r.baseline.launch.assumes) && cf.all (violates r.candidate.launch.assumes)
  then pass else fail

/-- `isSubsequence`. -/
def isSubseq : List Int → List Int → Bool
  | [], _ => true
  | _ :: _, [] => false
  | x :: xs, y :: ys => if x == y then isSubseq xs ys else isSubseq (x :: xs) ys

def maxInt64 : Int := 9223372036854775807

/-- `(*AssumptionsCheck).validate`. -/
def AssumptionsCheck.ok (a : AssumptionsCheck) (r : Receipt) : Bool :=
  a.method == "probe_parity_v1" &&
  (match r.correctness with | some c => a.n0 == c.n | none => false) &&
  0 < a.n0 && a.n0 < maxInt64 &&
  a.probes == probeSet a.n0 &&
  isSubseq a.baseFailing a.probes && isSubseq a.candFailing a.probes &&
  verdictValid a.verdict && !hasHostPath a.detail &&
  a.verdict == asmVerdict r a.baseFailing a.candFailing

def EndToEnd.ok (e : EndToEnd) : Bool :=
  !blank e.workload &&
  e.baselineGoodput.finiteNonNeg && e.candidateGoodput.finiteNonNeg &&
  verdictValid e.verdict && !hasHostPath e.detail

def TMADescriptor.ok (d : TMADescriptor) : Bool :=
  0 ≤ d.paramOrdinal && 0 < d.rank && 0 ≤ d.elemBytes && allPos d.boxDims

def KernelFacts.ok (k : KernelFacts) : Bool :=
  0 ≤ k.registers && 0 ≤ k.paramBytes && 0 ≤ k.paramCount && 0 ≤ k.sharedBytes &&
  k.reqNTID.all (0 ≤ ·) &&
  k.requiredAlign.all (fun a => a == 0 || pow2 a) &&
  !hasHostPath k.misalignedControl &&
  k.tma.all TMADescriptor.ok

def KernelFacts.complete (k : KernelFacts) : Bool :=
  k.launchOK && k.encodingsVerified && k.contractComplete

def NVIDIAExt.ok (nv : NVIDIAExt) (overall : String) : Bool :=
  !blank nv.smTarget &&
  !hasHostPath nv.cudaDriverVersion && !hasHostPath nv.toolkitVersion &&
  nv.baseline.ok && nv.candidate.ok &&
  (overall != pass || (nv.baseline.complete && nv.candidate.complete))

def Check.ok (c : Check) : Bool :=
  !blank c.name && validDigest c.definitionDigest &&
  !(blank c.tool || containsAny c.tool ['/', '\\']) &&
  validDigest c.toolSHA256 && verdictValid c.verdict &&
  !hasHostPath c.detail

/-- The verdict of the first check with this name (names are distinct when
the receipt is valid). -/
def checkVerdict (cs : List Check) (name : String) : Option String :=
  (cs.find? (·.name == name)).map (·.verdict)

def namesDistinct (cs : List Check) : Bool :=
  let rec go : List Check → List String → Bool
    | [], _ => true
    | c :: t, seen => !seen.contains c.name && go t (c.name :: seen)
  go cs []

/-- The section-versus-check rules: a `device-parity` check needs a
correctness section and agrees with its verdict; likewise `paired-timing`
and timing. -/
def sectionsAgree (r : Receipt) : Bool :=
  (match r.correctness, checkVerdict r.checks "device-parity" with
   | some c, some v => v == c.verdict
   | some _, none => false  -- correctness without device-parity
   | none, some _ => false  -- device-parity without correctness
   | none, none => true) &&
  (match r.timing, checkVerdict r.checks "paired-timing" with
   | some t, some v => v == t.verdict
   | some _, none => false  -- timing without paired-timing
   | none, some _ => false  -- paired-timing without timing
   | none, none => true) &&
  (match r.assumptionsCheck, checkVerdict r.checks "shape-assumptions" with
   | some a, some v => v == a.verdict
   | some _, none => false  -- assumptions_check without shape-assumptions
   | none, some _ => false  -- shape-assumptions without assumptions_check
   | none, none =>          -- gate version 3 needs the check
     !(r.timing.any (!·.runs.isEmpty)))

def scopeAgrees (r : Receipt) : Bool :=
  (r.scope != "isolated_kernel" || r.endToEnd.isNone) &&
  (r.scope != "end_to_end" || r.endToEnd.isSome)

/-- `validateAssumptions`: every tested n satisfies every stated
assumption of both contracts. -/
def assumptionsHold (r : Receipt) : Bool :=
  let tested := (r.correctness.map (·.n)).toList ++ (r.timing.map (·.n)).toList
  (r.baseline.launch.assumes ++ r.candidate.launch.assumes).all fun (_, m) =>
    tested.all fun n => n % m == 0

/-- `hasCompletePass`. -/
def completePass (r : Receipt) : Bool :=
  r.checks.all (·.verdict == pass) &&
  (match r.correctness with | some c => c.verdict == pass | none => false) &&
  (match r.timing with
   | some t => t.verdict == pass && F64.le t.threshold t.ci0
   | none => false) &&
  (match r.assumptionsCheck with | some a => a.verdict == pass | none => true) &&
  (r.scope != "end_to_end" ||
    match r.endToEnd with | some e => e.verdict == pass | none => false)

/-- `Receipt.Validate` returns nil. -/
def valid (r : Receipt) (createdAtOK : Bool) : Bool :=
  r.format == "kernelreceipt/v0" && createdAtOK &&
  verdictValid r.verdict &&
  (r.scope == "isolated_kernel" || r.scope == "end_to_end") &&
  r.baseline.ok && r.candidate.ok &&
  !r.checks.isEmpty && r.checks.all Check.ok && namesDistinct r.checks &&
  (match r.correctness with | some c => c.ok | none => true) &&
  (match r.timing with | some t => t.ok | none => true) &&
  (match r.assumptionsCheck with | some a => a.ok r | none => true) &&
  sectionsAgree r && scopeAgrees r && assumptionsHold r &&
  (match r.endToEnd with | some e => e.ok | none => true) &&
  (match r.nvidia with | some nv => nv.ok r.verdict | none => true) &&
  (r.verdict == pass) == completePass r

end ReceiptModel
