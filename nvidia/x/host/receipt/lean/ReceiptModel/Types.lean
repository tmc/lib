import ReceiptModel.F64

/-!
# The receipt, as `Verify` sees it

One structure per Go struct in receipt.go, field for field. Go integers of
every width are `Int` (JSON decoding bounds them; nothing below does
arithmetic that could overflow in Go). Go enum strings stay `String`, so a
value outside the enum is representable, as it is in Go. Optional Go pointers
are `Option`.
-/

namespace ReceiptModel

structure GridRule where
  mode : String
  elemsPerProgram : Int
  dims : List Int        -- [3]uint32
  tileM : Int
  tileN : Int
  deriving Repr, Inhabited

structure ArgSpec where
  name : String
  kind : String
  sizeBytes : Int
  alignBytes : Int
  deriving Repr, Inhabited

structure LaunchContract where
  grid : GridRule
  block : List Int       -- [3]uint32
  cluster : Option (List Int)
  paramOffset : Int
  args : List ArgSpec
  /-- `assumes`: (param, multiple_of) pairs. -/
  assumes : List (String × Int)
  deriving Repr, Inhabited

structure KernelArtifact where
  sha256 : String
  sourceHint : String
  kernel : String
  launch : LaunchContract
  deriving Repr, Inhabited

structure Check where
  name : String
  definitionDigest : String
  tool : String
  toolSHA256 : String
  verdict : String
  detail : String
  deriving Repr, Inhabited

structure BoundPrecision where
  name : String
  input : String
  operand : String
  compute : String
  accumulate : String
  output : String
  mathUnits : F64
  ftz : Bool
  deriving Repr, Inhabited

structure BoundRef where
  source : String
  algorithm : String
  precision : BoundPrecision
  refSHA256 : String
  errSHA256 : String
  certified : Int
  uncertified : Int
  looseness : F64
  maxLooseness : F64
  deriving Repr, Inhabited

structure Tolerance where
  mode : String
  maxULP : Option Int
  atol : Option F64
  rtol : Option F64
  bound : Option BoundRef
  deriving Repr, Inhabited

structure Correctness where
  workload : String
  reference : String
  generator : String
  n : Int
  dtype : String
  dims : List Int
  tolerance : Tolerance
  maxAbsDiff : F64
  maxULP : Int
  mismatches : Int
  verdict : String
  detail : String
  deriving Repr, Inhabited

/-- `PostParity`: parity checks of timed candidate launches. -/
structure PostParity where
  checked : Int
  passed : Int
  deriving Repr, Inhabited, DecidableEq

/-- `TimingRun`: one independent run of a gate-version-3 timing section. -/
structure TimingRun where
  seed : Int
  baselineMedianUs : F64
  candidateMedianUs : F64
  medianSpeedup : F64
  ci0 : F64
  ci1 : F64
  postParity : Option PostParity
  deriving Repr, Inhabited

/-- `BetweenRun`: the spread of run medians. -/
structure BetweenRun where
  r : Int
  minMedian : F64
  maxMedian : F64
  spread : F64
  deriving Repr, Inhabited

structure Timing where
  n : Int
  warmup : Int
  rounds : Int
  orderRandomization : String
  bootstrapResamples : Int
  baselineMedianUs : F64
  candidateMedianUs : F64
  medianSpeedup : F64
  ci0 : F64
  ci1 : F64
  threshold : F64
  deviceName : String
  driverVersion : String
  /-- `l2`; empty means warm. -/
  l2 : String
  l2Bytes : Int
  l2ScrubBytes : Int
  persistenceReset : Bool
  postParity : Option PostParity
  /-- Gate version 3: the independent runs; empty in version 2. -/
  runs : List TimingRun
  betweenRun : Option BetweenRun
  /-- Arithmetic the model takes from Go, as it takes SHA-256: every run's
  seed is draw i of `NewPCG(seed)` (`RunSeeds`), and `between_run.spread`
  equals `max/min − 1` computed in float64. Both are `true` for a version-2
  section. -/
  seedsDerived : Bool
  spreadExact : Bool
  verdict : String
  detail : String
  deriving Repr, Inhabited

/-- `AssumptionsCheck`: which probes each artifact failed. -/
structure AssumptionsCheck where
  method : String
  n0 : Int
  probes : List Int
  baseFailing : List Int
  candFailing : List Int
  verdict : String
  detail : String
  deriving Repr, Inhabited

structure EndToEnd where
  workload : String
  baselineGoodput : F64
  candidateGoodput : F64
  verdict : String
  detail : String
  deriving Repr, Inhabited

structure TMADescriptor where
  paramOrdinal : Int
  rank : Int
  boxDims : List Int
  elemBytes : Int
  deriving Repr, Inhabited

structure KernelFacts where
  registers : Int
  paramBytes : Int
  paramCount : Int
  sharedBytes : Int
  reqNTID : List Int
  requiredAlign : List Int
  encodingsVerified : Bool
  contractComplete : Bool
  launchOK : Bool
  misalignedControl : String
  tma : List TMADescriptor
  deriving Repr, Inhabited

structure NVIDIAExt where
  smTarget : String
  cudaDriverVersion : String
  toolkitVersion : String
  baseline : KernelFacts
  candidate : KernelFacts
  deriving Repr, Inhabited

structure Receipt where
  format : String
  createdAt : String
  verdict : String
  scope : String
  baseline : KernelArtifact
  candidate : KernelArtifact
  checks : List Check
  correctness : Option Correctness
  timing : Option Timing
  assumptionsCheck : Option AssumptionsCheck
  endToEnd : Option EndToEnd
  nvidia : Option NVIDIAExt
  deriving Repr, Inhabited

/-! ## Inputs that are not modelled

`Verify` also depends on values the model takes as given:
SHA-256 of the supplied binaries, the canonical gate-definition digests
(JSON encoding plus SHA-256), whether `created_at` parses as RFC 3339 with a
zero offset, and the runner's per-check result. -/

/-- The canonical gate digests computed from the receipt's own parameters
(`StaticContractGateDigest`, `DeviceParityGateDigest`,
`PairedTimingGateDigest`). `parity` and `timing` are meaningful only when
the receipt has the section they are computed from; otherwise the model
ignores them, as `ExpectedCheckDigest` does. -/
structure GateDigests where
  static : String
  parity : String
  timing : String
  assumptions : String
  deriving Repr, Inhabited

/-- What a runner returns for one check. `err` covers both a Go error and a
nil observation. -/
inductive Run (α : Type) where
  | obs (o : α)
  | skip
  | err
  deriving Repr, Inhabited

/-- The static-contract observation, abstracted: its verdict, and whether
every vendor-extension fact compared equal (`compareNVIDIAExtension`; `false`
also when the runner returned no facts). -/
structure StaticObs where
  verdict : String
  factsAgree : Bool
  deriving Repr, Inhabited

structure CorrObs where
  verdict : String
  mismatches : Int
  maxULP : Int
  maxAbsDiff : F64
  deriving Repr, Inhabited

/-- One run of a re-timing: its CI lower bound and post-timing parity. -/
structure RunObs where
  ci0 : F64
  postParity : Option PostParity
  deriving Repr, Inhabited

structure TimObs where
  ci0 : F64
  l2 : String
  l2Bytes : Int
  l2ScrubBytes : Int
  persistenceReset : Bool
  postParity : Option PostParity
  /-- The re-timing's independent runs; empty for a single run. -/
  runs : List RunObs
  deriving Repr, Inhabited

/-- The probes each artifact failed when this verify re-ran them. -/
structure AsmObs where
  baseFailing : List Int
  candFailing : List Int
  deriving Repr, Inhabited

structure Inputs where
  r : Receipt
  /-- `DigestBytes` of the supplied baseline and candidate bytes. -/
  baseDigest : String
  candDigest : String
  /-- `created_at` parses as RFC 3339 and has a zero UTC offset. -/
  createdAtOK : Bool
  gate : GateDigests
  static : Run StaticObs
  parity : Run CorrObs
  timing : Run TimObs
  assumptions : Run AsmObs
  deriving Repr, Inhabited

end ReceiptModel
