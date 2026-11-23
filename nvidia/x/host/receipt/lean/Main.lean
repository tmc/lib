import ReceiptModel
import Lean.Data.Json

/-!
# receiptmodel

Reads one JSON case per line on standard input (written by
`../lean_tie_test.go`) and prints the model's decision for each, one line per
case:

    outcome <TAB> timing <TAB> correctness <TAB> assumptions_check <TAB> fields <TAB> note key <TAB> note text <TAB> assumptions <TAB> assumptions line

The note key is the `Note` (`faster <mode> <runs>`, `rejected`, …); the
note text is `VerifyReport.StatusNote`, printed except for a
gate-version-3 speedup note, whose numbers the model does not format.

An empty column prints as `-`. `fields` is `name:0|1` joined by commas. Statuses are printed only after
AGREE, as `receipt.Verify` reports them. Floats arrive as `math.Float64bits`
integers.
-/

open Lean ReceiptModel

abbrev P := Except String

def jstr (j : Json) (k : String) : P String := do (← j.getObjVal? k).getStr?
def jint (j : Json) (k : String) : P Int := do (← j.getObjVal? k).getInt?
def jbool (j : Json) (k : String) : P Bool := do (← j.getObjVal? k).getBool?
def jf64 (j : Json) (k : String) : P F64 := do return F64.ofBits (← (← j.getObjVal? k).getNat?)
def jarr (j : Json) (k : String) : P (List Json) := do
  match ← j.getObjVal? k with
  | .null => return []
  | v => return (← v.getArr?).toList
def jints (j : Json) (k : String) : P (List Int) := do (← jarr j k).mapM (·.getInt?)
def jopt (j : Json) (k : String) (f : Json → P α) : P (Option α) := do
  match j.getObjVal? k with
  | .ok .null | .error _ => return none
  | .ok v => return some (← f v)

def grid (j : Json) : P GridRule :=
  return { mode := ← jstr j "mode", elemsPerProgram := ← jint j "elems_per_program",
           dims := ← jints j "dims", tileM := ← jint j "tile_m", tileN := ← jint j "tile_n" }

def argSpec (j : Json) : P ArgSpec :=
  return { name := ← jstr j "name", kind := ← jstr j "kind",
           sizeBytes := ← jint j "size_bytes", alignBytes := ← jint j "align_bytes" }

def launch (j : Json) : P LaunchContract :=
  return { grid := ← grid (← j.getObjVal? "grid"), block := ← jints j "block",
           cluster := ← jopt j "cluster" (fun v => do (← v.getArr?).toList.mapM (·.getInt?)),
           paramOffset := ← jint j "param_offset", args := ← (← jarr j "args").mapM argSpec,
           assumes := ← (← jarr j "assumes").mapM fun a => return (← jstr a "param", ← jint a "multiple_of") }

def artifact (j : Json) : P KernelArtifact :=
  return { sha256 := ← jstr j "sha256", sourceHint := ← jstr j "source_hint",
           kernel := ← jstr j "kernel", launch := ← launch (← j.getObjVal? "launch") }

def check (j : Json) : P Check :=
  return { name := ← jstr j "name", definitionDigest := ← jstr j "definition_digest",
           tool := ← jstr j "tool", toolSHA256 := ← jstr j "tool_sha256",
           verdict := ← jstr j "verdict", detail := ← jstr j "detail" }

def boundPrecision (j : Json) : P BoundPrecision :=
  return { name := ← jstr j "name", input := ← jstr j "input", operand := ← jstr j "operand",
           compute := ← jstr j "compute", accumulate := ← jstr j "accumulate",
           output := ← jstr j "output", mathUnits := ← jf64 j "math_units", ftz := ← jbool j "ftz" }

def boundRef (j : Json) : P BoundRef :=
  return { source := ← jstr j "source", algorithm := ← jstr j "algorithm",
           precision := ← boundPrecision (← j.getObjVal? "precision"),
           refSHA256 := ← jstr j "ref_sha256", errSHA256 := ← jstr j "err_sha256",
           certified := ← jint j "certified", uncertified := ← jint j "uncertified",
           looseness := ← jf64 j "looseness", maxLooseness := ← jf64 j "max_looseness" }

def tolerance (j : Json) : P Tolerance :=
  return { mode := ← jstr j "mode", maxULP := ← jopt j "max_ulp" (·.getInt?),
           atol := ← jopt j "atol" (fun v => return F64.ofBits (← v.getNat?)),
           rtol := ← jopt j "rtol" (fun v => return F64.ofBits (← v.getNat?)),
           bound := ← jopt j "bound" boundRef }

def correctness (j : Json) : P Correctness :=
  return { workload := ← jstr j "workload", reference := ← jstr j "reference",
           generator := ← jstr j "generator", n := ← jint j "n", dtype := ← jstr j "dtype",
           dims := ← jints j "dims", tolerance := ← tolerance (← j.getObjVal? "tolerance"),
           maxAbsDiff := ← jf64 j "max_abs_diff", maxULP := ← jint j "max_ulp",
           mismatches := ← jint j "mismatches", verdict := ← jstr j "verdict",
           detail := ← jstr j "detail" }

def postParity (j : Json) : P PostParity :=
  return { checked := ← jint j "checked", passed := ← jint j "passed" }

def timingRun (j : Json) : P TimingRun :=
  return { seed := ← jint j "seed", baselineMedianUs := ← jf64 j "baseline_median_us",
           candidateMedianUs := ← jf64 j "candidate_median_us",
           medianSpeedup := ← jf64 j "median_speedup", ci0 := ← jf64 j "ci0", ci1 := ← jf64 j "ci1",
           postParity := ← jopt j "post_parity" postParity }

def betweenRun (j : Json) : P BetweenRun :=
  return { r := ← jint j "r", minMedian := ← jf64 j "min_median",
           maxMedian := ← jf64 j "max_median", spread := ← jf64 j "spread" }

def assumptionsCheck (j : Json) : P AssumptionsCheck :=
  return { method := ← jstr j "method", n0 := ← jint j "n0", probes := ← jints j "probes",
           baseFailing := ← jints j "base_failing", candFailing := ← jints j "cand_failing",
           verdict := ← jstr j "verdict", detail := ← jstr j "detail" }

def timing (j : Json) : P Timing :=
  return { n := ← jint j "n", warmup := ← jint j "warmup", rounds := ← jint j "rounds",
           orderRandomization := ← jstr j "order_randomization",
           bootstrapResamples := ← jint j "bootstrap_resamples",
           baselineMedianUs := ← jf64 j "baseline_median_us",
           candidateMedianUs := ← jf64 j "candidate_median_us",
           medianSpeedup := ← jf64 j "median_speedup", ci0 := ← jf64 j "ci0", ci1 := ← jf64 j "ci1",
           threshold := ← jf64 j "threshold", deviceName := ← jstr j "device_name",
           driverVersion := ← jstr j "driver_version", l2 := ← jstr j "l2",
           l2Bytes := ← jint j "l2_bytes", l2ScrubBytes := ← jint j "l2_scrub_bytes",
           persistenceReset := ← jbool j "persistence_reset",
           postParity := ← jopt j "post_parity" postParity,
           runs := ← (← jarr j "runs").mapM timingRun,
           betweenRun := ← jopt j "between_run" betweenRun,
           seedsDerived := ← jbool j "seeds_derived", spreadExact := ← jbool j "spread_exact",
           verdict := ← jstr j "verdict", detail := ← jstr j "detail" }

def endToEnd (j : Json) : P EndToEnd :=
  return { workload := ← jstr j "workload", baselineGoodput := ← jf64 j "baseline_goodput",
           candidateGoodput := ← jf64 j "candidate_goodput", verdict := ← jstr j "verdict",
           detail := ← jstr j "detail" }

def tma (j : Json) : P TMADescriptor :=
  return { paramOrdinal := ← jint j "param_ordinal", rank := ← jint j "rank",
           boxDims := ← jints j "box_dims", elemBytes := ← jint j "elem_bytes" }

def facts (j : Json) : P KernelFacts :=
  return { registers := ← jint j "registers", paramBytes := ← jint j "param_bytes",
           paramCount := ← jint j "param_count", sharedBytes := ← jint j "shared_bytes",
           reqNTID := ← jints j "req_ntid", requiredAlign := ← jints j "required_align",
           encodingsVerified := ← jbool j "encodings_verified",
           contractComplete := ← jbool j "contract_complete", launchOK := ← jbool j "launch_ok",
           misalignedControl := ← jstr j "misaligned_control", tma := ← (← jarr j "tma").mapM tma }

def nvidia (j : Json) : P NVIDIAExt :=
  return { smTarget := ← jstr j "sm_target", cudaDriverVersion := ← jstr j "cuda_driver_version",
           toolkitVersion := ← jstr j "toolkit_version",
           baseline := ← facts (← j.getObjVal? "baseline"),
           candidate := ← facts (← j.getObjVal? "candidate") }

def receipt (j : Json) : P Receipt :=
  return { format := ← jstr j "format", createdAt := ← jstr j "created_at",
           verdict := ← jstr j "verdict", scope := ← jstr j "scope",
           baseline := ← artifact (← j.getObjVal? "baseline"),
           candidate := ← artifact (← j.getObjVal? "candidate"),
           checks := ← (← jarr j "checks").mapM check,
           correctness := ← jopt j "correctness" correctness,
           timing := ← jopt j "timing" timing,
           assumptionsCheck := ← jopt j "assumptions_check" assumptionsCheck,
           endToEnd := ← jopt j "end_to_end" endToEnd,
           nvidia := ← jopt j "nvidia" nvidia }

def run (j : Json) (f : Json → P α) : P (Run α) := do
  match ← jstr j "kind" with
  | "obs" => return .obs (← f j)
  | "skip" => return .skip
  | "err" => return .err
  | k => throw s!"bad run kind {k}"

def inputs (j : Json) : P Inputs := do
  let g ← j.getObjVal? "gate"
  return { r := ← receipt (← j.getObjVal? "r"),
           baseDigest := ← jstr j "base_digest", candDigest := ← jstr j "cand_digest",
           createdAtOK := ← jbool j "created_at_ok",
           gate := { static := ← jstr g "static", parity := ← jstr g "parity",
                     timing := ← jstr g "timing", assumptions := ← jstr g "assumptions" },
           static := ← run (← j.getObjVal? "static") fun o =>
             return { verdict := ← jstr o "verdict", factsAgree := ← jbool o "facts_agree" },
           parity := ← run (← j.getObjVal? "parity") fun o =>
             return { verdict := ← jstr o "verdict", mismatches := ← jint o "mismatches",
                      maxULP := ← jint o "max_ulp", maxAbsDiff := ← jf64 o "max_abs_diff" },
           timing := ← run (← j.getObjVal? "timing") fun o =>
             return { ci0 := ← jf64 o "ci0", l2 := ← jstr o "l2", l2Bytes := ← jint o "l2_bytes",
                      l2ScrubBytes := ← jint o "l2_scrub_bytes",
                      persistenceReset := ← jbool o "persistence_reset",
                      postParity := ← jopt o "post_parity" postParity,
                      runs := ← (← jarr o "runs").mapM fun x =>
                        return { ci0 := ← jf64 x "ci0", postParity := ← jopt x "post_parity" postParity } },
           assumptions := ← run (← j.getObjVal? "assumptions") fun o =>
             return { baseFailing := ← jints o "base_failing", candFailing := ← jints o "cand_failing" } }

def ReceiptModel.Status.str : Status → String
  | .reproduced => "reproduced"
  | .skipped | .notRun => "unverified"
  | .notClaimed => "not_claimed"

def ReceiptModel.Note.key : Note → String
  | .none => ""
  | .rejected => "rejected"
  | .faster m k => s!"faster {m} {k}"
  | .endToEnd => "end_to_end"
  | .unverifiedStatic => "unverified_static"
  | .unverified => "unverified"

def ReceiptModel.Note.text : Note → String
  | .faster _ (_ + 1) => ""
  | n => n.str

def fieldsStr (fs : Fields) : String :=
  ",".intercalate (fs.map fun (n, b) => n ++ ":" ++ (if b then "1" else "0"))

/-- `Receipt.Assumptions`: baseline's first, duplicates removed. -/
def assumptions (r : Receipt) : String :=
  let all := (r.baseline.launch.assumes ++ r.candidate.launch.assumes).map
    fun (p, m) => s!"{p} % {m} == 0"
  ";".intercalate (all.foldl (fun acc s => if acc.contains s then acc else acc ++ [s]) [])

/-- Columns joined by tabs; an empty column prints as `-`. -/
def row (cols : List String) : String :=
  "\t".intercalate (cols.map fun c => if c.isEmpty then "-" else c)

def render (i : Inputs) : String :=
  let o := verify i
  match o with
  | .error => row ["error", "", "", "", "", "", "", "", ""]
  | .disagree fs _ => row ["disagree", "", "", "", fieldsStr fs, (note i.r o).key, (note i.r o).text, assumptions i.r,
      asmLine i.r o]
  | .agree fs c => row ["agree", c.timing.str, c.corr.str, c.asm.str, fieldsStr fs, (note i.r o).key, (note i.r o).text,
      assumptions i.r, asmLine i.r o]

partial def loop (h : IO.FS.Stream) (out : IO.FS.Stream) : IO UInt32 := do
  let line ← h.getLine
  if line.isEmpty then return 0
  let line := line.trimAsciiEnd.toString
  if line.isEmpty then loop h out else
  match Json.parse line >>= inputs with
  | .ok i => out.putStrLn (render i); loop h out
  | .error e => IO.eprintln s!"receiptmodel: {e}"; return 2

def main : IO UInt32 := do
  loop (← IO.getStdin) (← IO.getStdout)
