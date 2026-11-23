package receipt

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"slices"
	"strconv"
	"strings"
)

// Wire format constants and standard check identifiers.
const (
	FormatVersion                    = "kernelreceipt/v0"
	OrderInterleavedPCG64            = "interleaved_bernoulli_pcg64"
	PCGStream                 uint64 = 0x9e3779b97f4a7c15
	DefaultBootstrapResamples        = 2000

	// L2Warm and L2Flushed are the [Timing.L2] modes. In warm mode the
	// timed launches run back to back on L2-resident buffers. In flushed
	// mode the timer resets persisting L2 lines and writes a buffer at least
	// twice the L2 size before every timed launch.
	L2Warm    = "warm"
	L2Flushed = "flushed"

	CheckStaticContract   = "static-contract"
	CheckDeviceParity     = "device-parity"
	CheckShapeAssumptions = "shape-assumptions"
	CheckPairedTiming     = "paired-timing"

	// ProbeParityV1 is the [AssumptionsCheck] method that runs device
	// parity for each artifact at every n in [ProbeSet].
	ProbeParityV1 = "probe_parity_v1"
)

// A Verdict is the pass/fail outcome of a gate or receipt.
type Verdict string

const (
	Pass Verdict = "PASS"
	Fail Verdict = "FAIL"
)

// Valid reports whether v is [Pass] or [Fail].
func (v Verdict) Valid() bool {
	return v == Pass || v == Fail
}

// Scope identifies whether a receipt covers an isolated kernel or an
// end-to-end serving/workload benchmark.
type Scope string

const (
	ScopeIsolatedKernel Scope = "isolated_kernel"
	ScopeEndToEnd       Scope = "end_to_end"
)

// Valid reports whether s is a defined [Scope].
func (s Scope) Valid() bool {
	return s == ScopeIsolatedKernel || s == ScopeEndToEnd
}

// GridMode specifies how launch grid dimensions are computed from problem size.
type GridMode string

const (
	GridCeilDiv1D GridMode = "ceil_div_1d"
	GridFixed     GridMode = "fixed"
	GridTile2D    GridMode = "tile_2d"
)

// ArgKind classifies a kernel parameter in [ArgSpec].
type ArgKind string

const (
	ArgGlobalPtr ArgKind = "global_ptr"
	ArgScalar    ArgKind = "scalar"
	ArgTensorMap ArgKind = "tensor_map"
)

// ToleranceMode specifies how numerical parity is judged in [Tolerance].
type ToleranceMode string

const (
	ToleranceBitExact ToleranceMode = "bit_exact"
	ToleranceULP      ToleranceMode = "ulp"
	ToleranceAbsRel   ToleranceMode = "abs_rel"

	// ToleranceBound judges each element against its own error bound,
	// described by [Tolerance.Bound].
	ToleranceBound ToleranceMode = "bound"
)

// A Receipt is a versioned, vendor-neutral record of static, numerical, and
// paired-timing checks comparing a candidate kernel against a baseline.
type Receipt struct {
	Format    string         `json:"format"`
	CreatedAt string         `json:"created_at"`
	Verdict   Verdict        `json:"verdict"`
	Scope     Scope          `json:"scope"`
	Baseline  KernelArtifact `json:"baseline,omitzero"`
	Candidate KernelArtifact `json:"candidate"`
	// Controls, ClaimScope, Claim, Inputs, Oracles, OracleAgreement and
	// Parity are the refutation-receipt sections (SLICE1). A receipt
	// without them serializes as before.
	Controls        []Control    `json:"controls,omitempty"`
	ClaimScope      *ClaimScope  `json:"claim_scope,omitempty"`
	Claim           *Claim       `json:"claim,omitempty"`
	Inputs          *Inputs      `json:"inputs,omitempty"`
	Oracles         []Oracle     `json:"oracles,omitempty"`
	OracleAgreement string       `json:"oracle_agreement,omitempty"`
	Checks          []Check      `json:"checks"`
	Correctness     *Correctness `json:"correctness,omitempty"`
	Parity          *Parity      `json:"parity,omitempty"`
	Timing          *Timing      `json:"timing,omitempty"`
	// AssumptionsCheck is the evidence for the shape assumptions the launch
	// contracts state; see [CheckShapeAssumptions].
	AssumptionsCheck *AssumptionsCheck `json:"assumptions_check,omitempty"`
	Quality          *Quality          `json:"quality,omitempty"`
	EndToEnd         *EndToEnd         `json:"end_to_end,omitempty"`
	Extensions       Extensions        `json:"extensions,omitzero"`
}

// StatusNote returns a concise qualification of the receipt's verdict scope.
// When Verdict is [Pass] and EndToEnd is nil, it states the speedup and
// what it rests on: for gate version 3,
//
//	faster in isolation (flushed L2), 3 runs, medians 1.0452–1.0470, worst CI [1.0436, 1.0464], not verified end to end
//
// and for gate version 2, which measured one run,
//
//	faster in isolation (warm L2, 1 run; between-run spread not measured), not verified end to end
//
// It assumes r is valid: a PASS receipt has a timing section, and a nil
// one reads as warm.
func (r *Receipt) StatusNote() string {
	return r.statusNoteKey().render(r)
}

// A noteKey is what a status note says, without its numbers: the note's
// kind and, for a speedup, the L2 mode and the number of runs (0 for a
// gate-version-2 section). The Lean model's Note is the same key.
//
// Kinds "quality_unverified" and a "faster" key with proxy set come only
// from a receipt with a quality section, which the Lean model does not
// cover.
type noteKey struct {
	kind  string // "", "rejected", "faster", "end_to_end", "unverified_static", "unverified" or "quality_unverified"
	mode  string
	runs  int
	proxy string // for "faster": the proxy quality metric the speedup rests on
}

func (k noteKey) String() string {
	if k.kind == "faster" {
		if k.proxy != "" {
			return fmt.Sprintf("faster %s %d proxy %s", k.mode, k.runs, k.proxy)
		}
		return fmt.Sprintf("faster %s %d", k.mode, k.runs)
	}
	return k.kind
}

func (r *Receipt) statusNoteKey() noteKey {
	switch {
	case r == nil || r.Verdict != Pass:
		return noteKey{kind: "rejected"}
	case r.EndToEnd != nil:
		return noteKey{kind: "end_to_end"}
	}
	k := noteKey{kind: "faster", mode: r.Timing.L2Mode()}
	if r.Timing.GateVersion() >= 3 {
		k.runs = len(r.Timing.Runs)
	}
	return k
}

// render formats k for r, adding the numbers a speedup note carries.
func (k noteKey) render(r *Receipt) string {
	switch k.kind {
	case "faster":
		note := "faster in isolation " + r.Timing.speedupBasis() + ", not verified end to end"
		if k.proxy != "" {
			note += "; quality " + QualityProxyOnly + " (" + k.proxy + ")"
		}
		return note
	case "quality_unverified":
		return "quality unverified"
	case "end_to_end":
		return "verified end to end"
	case "unverified_static":
		return "timing unverified (static)"
	case "unverified":
		return "timing unverified"
	}
	return k.kind
}

// MarshalIndent encodes r as pretty-printed UTF-8 JSON with a trailing newline
// after checking [Receipt.Validate].
func (r *Receipt) MarshalIndent() ([]byte, error) {
	if r == nil {
		return nil, errors.New("marshal receipt: nil receipt")
	}
	if err := r.Validate(); err != nil {
		return nil, fmt.Errorf("marshal receipt: %w", err)
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	if err := enc.Encode(r); err != nil {
		return nil, fmt.Errorf("marshal receipt: %w", err)
	}
	return buf.Bytes(), nil
}

// A KernelArtifact identifies one compiled kernel binary and its launch ABI,
// or, with Kind [SubjectProgram], a program run through the verifier's
// driver. Kernel and Launch are required when Kind is absent.
type KernelArtifact struct {
	SHA256     string         `json:"sha256"`
	SourceHint string         `json:"source_hint,omitempty"`
	Kernel     string         `json:"kernel,omitempty"`
	Launch     LaunchContract `json:"launch,omitzero"`
	RunFields
}

// A LaunchContract specifies the grid rule, thread-block shape, optional
// cluster shape, dynamic shared memory, parameter pointer offset, and optional
// typed argument descriptors for launching a kernel.
type LaunchContract struct {
	Grid           GridRule   `json:"grid"`
	Block          [3]uint32  `json:"block"`
	Cluster        *[3]uint32 `json:"cluster,omitempty"`
	SharedMemBytes uint32     `json:"shared_mem_bytes"`
	ParamOffset    int        `json:"param_offset"`
	Args           []ArgSpec  `json:"args,omitempty"`
	// Assumes lists shape constraints the kernel's correctness relies on.
	// [Receipt.Validate] checks that every tested n satisfies them.
	Assumes []ShapeAssumption `json:"assumes,omitempty"`
}

// A ShapeAssumption is a constraint on the problem shape that a kernel relies
// on, such as n being a multiple of 16 for a kernel compiled with
// divisibility hints. Param is "n", the only parameter defined so far.
type ShapeAssumption struct {
	Param      string `json:"param"`
	MultipleOf int64  `json:"multiple_of"`
}

// String returns the assumption as an expression, such as "n % 16 == 0".
func (a ShapeAssumption) String() string {
	return fmt.Sprintf("%s %% %d == 0", a.Param, a.MultipleOf)
}

// Assumptions returns the shape assumptions of the baseline and candidate
// launch contracts, baseline's first, with duplicates removed.
func (r *Receipt) Assumptions() []string {
	var out []string
	for _, a := range append(slices.Clone(r.Baseline.Launch.Assumes), r.Candidate.Launch.Assumes...) {
		if s := a.String(); !slices.Contains(out, s) {
			out = append(out, s)
		}
	}
	return out
}

// An AssumptionsCheck records which shape assumptions each artifact actually
// needs. For the tested n0, method [ProbeParityV1] runs device parity for each
// artifact at every n in [ProbeSet](n0), whatever its launch contract states,
// and records the probes it failed. The check passes when every failing probe
// violates an assumption stated in that artifact's own launch contract: a
// kernel may rely on n % 16 == 0 only if its contract says so.
type AssumptionsCheck struct {
	Method  string             `json:"method"`
	N0      int64              `json:"n0"`
	Probes  []int64            `json:"probes"`
	Results AssumptionsResults `json:"results"`
	Verdict Verdict            `json:"verdict"`
	Detail  string             `json:"detail,omitempty"`
}

// AssumptionsResults holds each artifact's [ProbeResult].
type AssumptionsResults struct {
	Baseline  ProbeResult `json:"baseline"`
	Candidate ProbeResult `json:"candidate"`
}

// A ProbeResult lists the probes at which one artifact failed device parity,
// in probe order.
type ProbeResult struct {
	Failing []int64 `json:"failing"`
}

// probeOffsets are the [ProbeSet] values relative to n0 (rel) or absolute.
var probeOffsets = []struct {
	rel bool
	v   int64
}{
	{true, -1}, {true, -2}, {true, -3}, {true, -4}, {true, -8}, {true, -15}, {true, 1},
	{false, 1}, {false, 3}, {false, 17}, {false, 1023}, {false, 4097},
}

// ProbeSet returns the [ProbeParityV1] probes for a tested n0: n0−1, n0−2,
// n0−3, n0−4, n0−8, n0−15, n0+1, 1, 3, 17, 1023 and 4097, keeping positive
// values only, without duplicates, in that order. n0 must be positive and
// below [math.MaxInt64].
func ProbeSet(n0 int64) []int64 {
	var out []int64
	for _, p := range probeOffsets {
		v := p.v
		if p.rel {
			v += n0
		}
		if v > 0 && !slices.Contains(out, v) {
			out = append(out, v)
		}
	}
	return out
}

// violates reports whether n breaks some assumption in as.
func violates(as []ShapeAssumption, n int64) bool {
	for _, a := range as {
		if a.MultipleOf > 0 && n%a.MultipleOf != 0 {
			return true
		}
	}
	return false
}

// AssumptionsVerdict applies the [ProbeParityV1] rule to res under r's launch
// contracts: [Pass] when every failing probe of each artifact violates an
// assumption that artifact's contract states, and otherwise [Fail] with a
// detail naming the first unstated one.
func AssumptionsVerdict(r *Receipt, res AssumptionsResults) (Verdict, string) {
	for _, s := range []struct {
		role    string
		assumes []ShapeAssumption
		failing []int64
	}{
		{"baseline", r.Baseline.Launch.Assumes, res.Baseline.Failing},
		{"candidate", r.Candidate.Launch.Assumes, res.Candidate.Failing},
	} {
		for _, n := range s.failing {
			if !violates(s.assumes, n) {
				return Fail, fmt.Sprintf("unstated assumption: %s fails at n=%d", s.role, n)
			}
		}
	}
	return Pass, ""
}

// UnrequiredAssumptions lists, for information, each stated assumption that
// no failing probe of its artifact violates: the contract narrows the claim
// more than the probes showed was needed. It returns nil when r has no
// [AssumptionsCheck].
func (r *Receipt) UnrequiredAssumptions() []string {
	if r.AssumptionsCheck == nil {
		return nil
	}
	var out []string
	for _, s := range []struct {
		role    string
		assumes []ShapeAssumption
		failing []int64
	}{
		{"baseline", r.Baseline.Launch.Assumes, r.AssumptionsCheck.Results.Baseline.Failing},
		{"candidate", r.Candidate.Launch.Assumes, r.AssumptionsCheck.Results.Candidate.Failing},
	} {
		for _, a := range s.assumes {
			if !slices.ContainsFunc(s.failing, func(n int64) bool { return violates([]ShapeAssumption{a}, n) }) {
				out = append(out, fmt.Sprintf("%s: %s stated but not required (informational)", s.role, a))
			}
		}
	}
	return out
}

// A GridRule computes 3D grid dimensions for a kernel launch.
type GridRule struct {
	Mode            GridMode  `json:"mode"`
	ElemsPerProgram int       `json:"elems_per_program,omitempty"`
	Dims            [3]uint32 `json:"dims,omitzero"`
	TileM           int       `json:"tile_m,omitempty"`
	TileN           int       `json:"tile_n,omitempty"`
}

// CeilDiv1DGrid returns a 1D ceiling-division [GridRule] with elemsPerProgram
// elements per thread block.
func CeilDiv1DGrid(elemsPerProgram int) GridRule {
	return GridRule{Mode: GridCeilDiv1D, ElemsPerProgram: elemsPerProgram}
}

// FixedGrid returns a [GridRule] with fixed 3D launch dimensions.
func FixedGrid(x, y, z uint32) GridRule {
	return GridRule{Mode: GridFixed, Dims: [3]uint32{x, y, z}}
}

// Tile2DGrid returns a 2D tiled [GridRule] for matrix workloads such as GEMM.
func Tile2DGrid(tileM, tileN int) GridRule {
	return GridRule{Mode: GridTile2D, TileM: tileM, TileN: tileN}
}

// GridDims computes the 3D launch grid for a 1D problem of size n.
// For [GridTile2D], call [GridRule.GridDims2D] instead.
func (g GridRule) GridDims(n int64) ([3]uint32, error) {
	if err := g.Validate(); err != nil {
		return [3]uint32{}, err
	}
	switch g.Mode {
	case GridCeilDiv1D:
		if n <= 0 {
			return [3]uint32{}, fmt.Errorf("grid dims: n=%d must be positive", n)
		}
		epp := int64(g.ElemsPerProgram)
		blocks := (n + epp - 1) / epp
		if blocks <= 0 || blocks > math.MaxUint32 {
			return [3]uint32{}, fmt.Errorf("grid dims: block count %d overflows uint32", blocks)
		}
		return [3]uint32{uint32(blocks), 1, 1}, nil
	case GridFixed:
		return g.Dims, nil
	case GridTile2D:
		return [3]uint32{}, errors.New("grid dims: tile_2d requires 2D problem dimensions (m, n); use GridDims2D")
	default:
		return [3]uint32{}, fmt.Errorf("grid dims: unknown grid mode %q", g.Mode)
	}
}

// GridDims2D computes the 3D launch grid [ceil(n/TileN), ceil(m/TileM), 1]
// for a 2D tiled workload of shape (m, n).
func (g GridRule) GridDims2D(m, n int64) ([3]uint32, error) {
	if err := g.Validate(); err != nil {
		return [3]uint32{}, err
	}
	if g.Mode != GridTile2D {
		return [3]uint32{}, fmt.Errorf("grid dims 2d: mode is %q, want %q", g.Mode, GridTile2D)
	}
	if m <= 0 || n <= 0 {
		return [3]uint32{}, fmt.Errorf("grid dims 2d: dimensions (%d, %d) must be positive", m, n)
	}
	tm, tn := int64(g.TileM), int64(g.TileN)
	gx := (n + tn - 1) / tn
	gy := (m + tm - 1) / tm
	if gx > math.MaxUint32 || gy > math.MaxUint32 {
		return [3]uint32{}, fmt.Errorf("grid dims 2d: grid (%d, %d) overflows uint32", gx, gy)
	}
	return [3]uint32{uint32(gx), uint32(gy), 1}, nil
}

// An ArgSpec describes one kernel parameter in [LaunchContract].
type ArgSpec struct {
	Name       string  `json:"name,omitempty"`
	Kind       ArgKind `json:"kind"`
	DType      string  `json:"dtype,omitempty"`
	SizeBytes  int     `json:"size_bytes,omitempty"`
	AlignBytes int     `json:"align_bytes,omitempty"`
}

// A Check records one gate executed while producing a [Receipt].
type Check struct {
	Name             string  `json:"name"`
	DefinitionDigest string  `json:"definition_digest"`
	Tool             string  `json:"tool"`
	ToolSHA256       string  `json:"tool_sha256"`
	Verdict          Verdict `json:"verdict"`
	Detail           string  `json:"detail,omitempty"`
}

// Correctness records numerical parity evidence against a reference oracle.
type Correctness struct {
	Workload   string    `json:"workload"`
	Reference  string    `json:"reference"`
	Input      InputSpec `json:"input"`
	Tolerance  Tolerance `json:"tolerance"`
	MaxAbsDiff float64   `json:"max_abs_diff"`
	MaxULP     uint64    `json:"max_ulp"`
	Mismatches int64     `json:"mismatches"`
	Verdict    Verdict   `json:"verdict"`
	Detail     string    `json:"detail,omitempty"`
}

// InputSpec describes the deterministic input generator for [Correctness].
type InputSpec struct {
	Generator string  `json:"generator"`
	Seed      uint64  `json:"seed"`
	N         int64   `json:"n"`
	Dims      []int64 `json:"dims,omitempty"`
	DType     string  `json:"dtype"`
}

// Tolerance specifies the numerical error bound for [Correctness].
type Tolerance struct {
	Mode   ToleranceMode `json:"mode"`
	MaxULP *uint64       `json:"max_ulp,omitempty"`
	ATol   *float64      `json:"atol,omitempty"`
	RTol   *float64      `json:"rtol,omitempty"`
	Bound  *BoundRef     `json:"bound,omitempty"` // mode bound only
}

// A BoundRef describes the per-element error bounds of a [ToleranceBound]
// tolerance. The receipt binds the FP64 reference values and the bounds by
// digest rather than embedding them: each digest is SHA-256 over every
// output's float64 little-endian bytes, concatenated in output order.
//
// A certified element passes if |got - ref| <= err·(1 + 2⁻⁴⁰), computed
// in float64; a NaN result fails. An element whose bound is +Inf is
// uncertified and not judged.
type BoundRef struct {
	Source    string         `json:"source"`    // "errbound" or "freivalds"
	Algorithm string         `json:"algorithm"` // such as "errbound/v1"
	Precision BoundPrecision `json:"precision"`
	RefSHA256 string         `json:"ref_sha256"`
	ErrSHA256 string         `json:"err_sha256"`

	Certified   int64 `json:"certified"`
	Uncertified int64 `json:"uncertified"`

	// Looseness is ‖err‖₂/‖ref‖₂ over certified elements; MaxLooseness
	// is the threshold above which the bounds cannot tell an honest
	// kernel from one returning zeros.
	Looseness    float64 `json:"looseness"`
	MaxLooseness float64 `json:"max_looseness"`
}

// A BoundPrecision is the precision a [BoundRef]'s bounds were derived
// for. Formats are dtype names, plus "tf32".
type BoundPrecision struct {
	Name       string  `json:"name"`
	Input      string  `json:"input"`
	Operand    string  `json:"operand"`
	Compute    string  `json:"compute"`
	Accumulate string  `json:"accumulate"`
	Output     string  `json:"output"`
	MathUnits  float64 `json:"math_units"`
	FTZ        bool    `json:"ftz"`
}

// Timing records paired interleaved timing evidence comparing baseline and
// candidate launches on a target device.
//
// L2 is the cache mode the timer ran in, [L2Warm] or [L2Flushed]; empty
// means warm, as in receipts written before the field existed (those fail
// Validate anyway if they have a timing section: they lack post_parity and
// persistence_reset; see VERIFY.md, v0 → v1 item 12). L2Bytes,
// L2ScrubBytes, PersistenceReset and PostParity are set by the timer, never
// by the receipt producer: the device's L2 size, the bytes written before
// each timed launch in flushed mode, whether persisting L2 lines were reset
// and the persisting limit held at 0 before every timed launch, and the
// parity checks of timed candidate launches.
type Timing struct {
	N                  int64       `json:"n"`
	Warmup             int         `json:"warmup"`
	Rounds             int         `json:"rounds"`
	Seed               uint64      `json:"seed"`
	OrderRandomization string      `json:"order_randomization"`
	BootstrapResamples int         `json:"bootstrap_resamples"`
	BaselineMedianUs   float64     `json:"baseline_median_us"`
	CandidateMedianUs  float64     `json:"candidate_median_us"`
	MedianSpeedup      float64     `json:"median_speedup"`
	CI95               [2]float64  `json:"ci95"`
	Threshold          float64     `json:"threshold"`
	DeviceName         string      `json:"device_name"`
	DriverVersion      string      `json:"driver_version"`
	L2                 string      `json:"l2,omitempty"`
	L2Bytes            int64       `json:"l2_bytes,omitempty"`
	L2ScrubBytes       int64       `json:"l2_scrub_bytes,omitempty"`
	PersistenceReset   bool        `json:"persistence_reset,omitempty"`
	PostParity         *PostParity `json:"post_parity,omitempty"`
	// Runs, in gate version 3, are the independent runs the top-level
	// numbers summarize; see [Timing.GateVersion]. BetweenRun is their
	// spread.
	Runs       []TimingRun `json:"runs,omitempty"`
	BetweenRun *BetweenRun `json:"between_run,omitempty"`
	Verdict    Verdict     `json:"verdict"`
	Detail     string      `json:"detail,omitempty"`
}

// A TimingRun is one independent paired-timing run: a separate process with
// a fresh device context, its own warmup, and its own interleaving and
// bootstrap seed from [RunSeeds].
type TimingRun struct {
	// Seed is a full 64-bit draw, so it is a decimal string in JSON: a
	// number above 2^53 loses precision in many JSON readers.
	Seed              uint64      `json:"seed,string"`
	BaselineMedianUs  float64     `json:"baseline_median_us"`
	CandidateMedianUs float64     `json:"candidate_median_us"`
	MedianSpeedup     float64     `json:"median_speedup"`
	CI95              [2]float64  `json:"ci95"`
	PostParity        *PostParity `json:"post_parity"`
}

// BetweenRun summarizes the spread of run medians: R runs, the smallest and
// largest median speedup, and Spread = MaxMedian/MinMedian − 1.
type BetweenRun struct {
	R         int     `json:"r"`
	MinMedian float64 `json:"min_median"`
	MaxMedian float64 `json:"max_median"`
	Spread    float64 `json:"spread"`
}

// MinTimingRuns is the number of independent runs gate version 3 requires.
const MinTimingRuns = 3

// GateVersion returns 3 when t records independent runs and 2 otherwise.
func (t *Timing) GateVersion() int {
	if len(t.Runs) > 0 {
		return 3
	}
	return 2
}

// RunSeeds returns the interleaving and bootstrap seeds of r independent
// runs: draws 0..r−1 of [NewPCG](seed).
func RunSeeds(seed uint64, r int) []uint64 {
	rng := NewPCG(seed)
	out := make([]uint64, r)
	for i := range out {
		out[i] = rng.Uint64()
	}
	return out
}

// WorstRun returns the index of the run with the smallest CI95 lower bound,
// the first such run on a tie, or −1 when runs is empty.
func WorstRun(runs []TimingRun) int {
	w := -1
	for i, r := range runs {
		if w < 0 || r.CI95[0] < runs[w].CI95[0] {
			w = i
		}
	}
	return w
}

// SummarizeRuns returns the [BetweenRun] of runs, which must not be empty.
func SummarizeRuns(runs []TimingRun) BetweenRun {
	b := BetweenRun{R: len(runs), MinMedian: runs[0].MedianSpeedup, MaxMedian: runs[0].MedianSpeedup}
	for _, r := range runs[1:] {
		b.MinMedian = min(b.MinMedian, r.MedianSpeedup)
		b.MaxMedian = max(b.MaxMedian, r.MedianSpeedup)
	}
	b.Spread = b.MaxMedian/b.MinMedian - 1
	return b
}

// PostParity records the parity checks of timed candidate launches: Checked
// randomly chosen timed launches of the candidate had their output NaN-filled
// before the launch and compared with the reference after it, and Passed of
// them matched bit for bit.
type PostParity struct {
	Checked int `json:"checked"`
	Passed  int `json:"passed"`
}

// speedupBasis describes what a speedup statement rests on: the L2 mode
// and, in gate version 3, the runs, their medians and the worst run's
// interval. A gate-version-2 section has one run and no spread.
func (t *Timing) speedupBasis() string {
	if t == nil || t.GateVersion() < 3 {
		return fmt.Sprintf("(%s L2, 1 run; between-run spread not measured)", t.L2Mode())
	}
	b := SummarizeRuns(t.Runs)
	return fmt.Sprintf("(%s L2), %d runs, medians %.4f–%.4f, worst CI [%.4f, %.4f]",
		t.L2Mode(), b.R, b.MinMedian, b.MaxMedian, t.CI95[0], t.CI95[1])
}

// L2Mode returns t's L2 mode, [L2Warm] when t.L2 is empty or t is nil.
func (t *Timing) L2Mode() string {
	if t == nil || t.L2 == "" {
		return L2Warm
	}
	return t.L2
}

// EndToEnd records optional end-to-end workload or serving goodput evidence.
type EndToEnd struct {
	Workload         string  `json:"workload"`
	BaselineGoodput  float64 `json:"baseline_goodput,omitempty"`
	CandidateGoodput float64 `json:"candidate_goodput,omitempty"`
	Unit             string  `json:"unit,omitempty"`
	Verdict          Verdict `json:"verdict"`
	Detail           string  `json:"detail,omitempty"`
}

// Extensions holds per-vendor static and toolchain metadata outside the
// vendor-neutral core receipt fields.
type Extensions struct {
	NVIDIA *NVIDIAExtension `json:"nvidia,omitempty"`
}

// NVIDIAExtension holds NVIDIA SM, ELF .nv.info, and SASS contract facts.
type NVIDIAExtension struct {
	SMTarget          string            `json:"sm_target"`
	CUDADriverVersion string            `json:"cuda_driver_version,omitempty"`
	ToolkitVersion    string            `json:"toolkit_version,omitempty"`
	Baseline          NVIDIAKernelFacts `json:"baseline"`
	Candidate         NVIDIAKernelFacts `json:"candidate"`
}

// NVIDIAKernelFacts records static ELF .nv.info and 6-clause SASS contract
// properties for one NVIDIA cubin kernel.
type NVIDIAKernelFacts struct {
	Registers         int             `json:"registers"`
	ParamBytes        int             `json:"param_bytes"`
	ParamCount        int             `json:"param_count"`
	SharedBytes       int             `json:"shared_bytes"`
	ReqNTID           [3]int          `json:"req_ntid"`
	RequiredAlign     []int           `json:"required_align,omitempty"`
	EncodingsVerified bool            `json:"encodings_verified"`
	ContractComplete  bool            `json:"contract_complete"`
	LaunchOK          bool            `json:"launch_ok"`
	SASSParity        string          `json:"sass_parity,omitempty"`
	MisalignedControl string          `json:"misaligned_control,omitempty"`
	TMADescriptors    []TMADescriptor `json:"tma_descriptors,omitempty"`
}

// TMADescriptor describes a Hopper/Blackwell Tensor Memory Accelerator (TMA)
// CUtensorMap parameter descriptor.
type TMADescriptor struct {
	ParamOrdinal int    `json:"param_ordinal"`
	Rank         int    `json:"rank"`
	BoxDims      []int  `json:"box_dims,omitempty"`
	ElemBytes    int    `json:"elem_bytes,omitempty"`
	Swizzle      string `json:"swizzle,omitempty"`
}

// DigestBytes returns the canonical "sha256:<64-lower-hex>" digest of data.
func DigestBytes(data []byte) string {
	sum := sha256.Sum256(data)
	return "sha256:" + hex.EncodeToString(sum[:])
}

// ValidDigest reports whether s has the form "sha256:<64 lowercase hex digits>".
func ValidDigest(s string) bool {
	hexPart, ok := strings.CutPrefix(s, "sha256:")
	if !ok || len(hexPart) != 64 {
		return false
	}
	for i := range len(hexPart) {
		c := hexPart[i]
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')) {
			return false
		}
	}
	return true
}

// SanitizeSourceHint strips any directory prefix (Unix or Windows) from path,
// returning a clean basename suitable for [KernelArtifact.SourceHint].
func SanitizeSourceHint(path string) string {
	s := strings.TrimSpace(path)
	if s == "" {
		return ""
	}
	if i := strings.LastIndexAny(s, `/\`); i >= 0 {
		s = s[i+1:]
	}
	if s == "." || s == ".." || s == "" {
		return ""
	}
	return s
}

type canonicalGateDef struct {
	Name   string            `json:"name"`
	Params map[string]string `json:"params,omitempty"`
}

// GateDefinitionDigest computes the canonical "sha256:<hex>" digest of a gate
// definition from its name and sorted string parameters.
//
// The hashed byte sequence is compact UTF-8 JSON with no whitespace, keys in
// the exact order {"name":"...","params":{"k1":"v1",...}} (or {"name":"..."}
// when params is empty), and map keys sorted lexicographically by UTF-8 bytes.
func GateDefinitionDigest(name string, params map[string]string) string {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(canonicalGateDef{Name: name, Params: params}); err != nil {
		panic(err) // unreachable: string fields and map[string]string always marshal
	}
	b := bytes.TrimSuffix(buf.Bytes(), []byte("\n"))
	return DigestBytes(b)
}

// StaticContractGateDigest returns the canonical definition digest for the
// standard [CheckStaticContract] gate.
func StaticContractGateDigest() string {
	return GateDefinitionDigest(CheckStaticContract, map[string]string{
		"clauses":                   "target,resources,alignment,access,async,waits",
		"encodings":                 "exact_16b",
		"misaligned_control_offset": "4",
		"sass_parity":               "bounded_equiv",
	})
}

// DeviceParityGateDigest returns the canonical definition digest for the
// standard [CheckDeviceParity] gate parameterized by c.
func DeviceParityGateDigest(c Correctness) string {
	return GateDefinitionDigest(CheckDeviceParity, map[string]string{
		"dtype":       c.Input.DType,
		"generator":   c.Input.Generator,
		"n":           strconv.FormatInt(c.Input.N, 10),
		"nan_prefill": "true",
		"reference":   c.Reference,
		"tolerance":   string(c.Tolerance.Mode),
		"workload":    c.Workload,
	})
}

// ParityGateDigest returns the device-parity gate version 2 digest of a
// receipt with a parity section (SLICE1 §8): JCS digests of its inputs,
// oracles, verdict-deciding spec, subjects and claim scope, and the grading
// rule. A receipt without parity uses [DeviceParityGateDigest].
func ParityGateDigest(r *Receipt) (string, error) {
	ev := r.evidence()
	if ev == nil {
		return "", errors.New("device-parity gate: no parity section")
	}
	params, err := ev.gateParams(r.ClaimScope)
	if err != nil {
		return "", err
	}
	return GateDefinitionDigest(CheckDeviceParity, params), nil
}

// PairedTimingGateDigest returns the canonical definition digest for the
// standard [CheckPairedTiming] gate parameterized by t.
//
// Gate version 2: every timed launch is preceded by a persistence reset,
// and randomly chosen timed candidate launches are parity-checked. A flushed
// section adds its L2 parameters. Gate version 3 (a section with runs) adds
// the number of independent runs and the worst-run statistic; a version-2
// digest is unchanged.
func PairedTimingGateDigest(t Timing) string {
	params := map[string]string{
		"bootstrap_resamples": strconv.Itoa(t.BootstrapResamples),
		"clock":               "cuda_events",
		"min_speedup":         strconv.FormatFloat(t.Threshold, 'g', -1, 64),
		"n":                   strconv.FormatInt(t.N, 10),
		"order_randomization": t.OrderRandomization,
		"pcg_stream":          "0x9e3779b97f4a7c15",
		"rounds":              strconv.Itoa(t.Rounds),
		"statistic":           "median_speedup_ci95_lower",
		"warmup":              strconv.Itoa(t.Warmup),
		"gate_version":        "2",
		"persistence_reset":   "before_each_timed_launch",
		"post_parity":         "random_timed_candidate_launches",
	}
	if t.L2Mode() == L2Flushed {
		params["l2"] = L2Flushed
		params["l2_scrub"] = "before_each_timed_launch_at_least_2x_l2"
	}
	if t.GateVersion() == 3 {
		params["gate_version"] = "3"
		params["runs"] = strconv.Itoa(len(t.Runs))
		params["run_seeds"] = "pcg_draws"
		params["statistic"] = "worst_run_ci95_lower"
	}
	return GateDefinitionDigest(CheckPairedTiming, params)
}

// ShapeAssumptionsGateDigest returns the canonical definition digest for the
// standard [CheckShapeAssumptions] gate parameterized by a: its method, n0 and
// probe list, so the probe set cannot shrink without changing the digest.
func ShapeAssumptionsGateDigest(a AssumptionsCheck) string {
	probes := make([]string, len(a.Probes))
	for i, p := range a.Probes {
		probes[i] = strconv.FormatInt(p, 10)
	}
	return GateDefinitionDigest(CheckShapeAssumptions, map[string]string{
		"method":       a.Method,
		"n0":           strconv.FormatInt(a.N0, 10),
		"probes":       strings.Join(probes, ","),
		"input_guard":  fmt.Sprintf("0x%08x", ProbeInputGuardBits),
		"output_guard": fmt.Sprintf("0x%08x", ProbeOutputGuardBits),
		"guard_elems":  fmt.Sprintf("max(%d, elems_per_program)", ProbeGuardMinElems),
	})
}

// MaxSeed is the largest seed a producer writes: 2^53 − 1, the largest
// integer every JSON reader that parses numbers as float64 holds exactly.
// Validate accepts larger seeds in receipts already written.
const MaxSeed = 1<<53 - 1

// Probe guards of the probe_parity_v1 method. Each input buffer carries a
// tail of guard elements holding ProbeInputGuardBits after its n elements,
// so a load past the end reads fixed bytes; out carries a tail of
// ProbeOutputGuardBits (the NaN prefill), which must survive the launch.
// The tails are max(ProbeGuardMinElems, elems_per_program) elements long.
// All three join the shape-assumptions definition digest, so a verifier
// that guards differently disagrees on the digest.
const (
	ProbeInputGuardBits  = 0x7fa5a5a5 // a quiet NaN payload no input generator produces
	ProbeOutputGuardBits = 0x7fc00000
	ProbeGuardMinElems   = 1024
)

// ExpectedCheckDigest returns the expected definition digest for a standard
// check name given the parameters recorded in r, or ("", false) for custom
// check names.
func ExpectedCheckDigest(r *Receipt, checkName string) (string, bool) {
	if r == nil {
		return "", false
	}
	switch checkName {
	case CheckStaticContract:
		return StaticContractGateDigest(), true
	case CheckDeviceParity:
		if r.Parity != nil {
			d, err := ParityGateDigest(r)
			if err != nil {
				// Not a digest, so it never matches the recorded one.
				return "invalid: " + err.Error(), true
			}
			return d, true
		}
		if r.Correctness == nil {
			return "", false
		}
		return DeviceParityGateDigest(*r.Correctness), true
	case CheckShapeAssumptions:
		if r.AssumptionsCheck == nil {
			return "", false
		}
		return ShapeAssumptionsGateDigest(*r.AssumptionsCheck), true
	case CheckPairedTiming:
		if r.Timing == nil {
			return "", false
		}
		return PairedTimingGateDigest(*r.Timing), true
	case CheckPairedQuality:
		if r.Quality == nil {
			return "", false
		}
		return PairedQualityGateDigest(*r.Quality), true
	default:
		return "", false
	}
}

// NewPCG returns a deterministic PCG-XSL-RR pseudo-random generator seeded
// with (seed, [PCGStream]) for interleaved trial ordering and bootstrap CI
// resampling.
func NewPCG(seed uint64) *rand.Rand {
	return rand.New(rand.NewPCG(seed, PCGStream))
}

// Median returns the sample median of samples without mutating the input slice.
func Median(samples []float64) (float64, error) {
	if len(samples) == 0 {
		return 0, errors.New("median: empty sample slice")
	}
	for i, v := range samples {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return 0, fmt.Errorf("median: non-finite sample at index %d", i)
		}
	}
	s := slices.Clone(samples)
	slices.Sort(s)
	m := len(s) / 2
	if len(s)%2 == 1 {
		return s[m], nil
	}
	return (s[m-1] + s[m]) / 2, nil
}

// BootstrapMedianCI95 computes a two-sided 95% percentile bootstrap confidence
// interval for the median of samples over resamples draws from rng.
func BootstrapMedianCI95(samples []float64, resamples int, rng *rand.Rand) ([2]float64, error) {
	if len(samples) == 0 {
		return [2]float64{}, errors.New("bootstrap median: empty sample slice")
	}
	if resamples < 100 {
		return [2]float64{}, fmt.Errorf("bootstrap median: resamples=%d, want >= 100", resamples)
	}
	if rng == nil {
		return [2]float64{}, errors.New("bootstrap median: nil rng")
	}
	for i, v := range samples {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return [2]float64{}, fmt.Errorf("bootstrap median: non-finite sample at index %d", i)
		}
	}
	meds := make([]float64, resamples)
	buf := make([]float64, len(samples))
	for i := range meds {
		for j := range buf {
			buf[j] = samples[rng.IntN(len(samples))]
		}
		m, err := Median(buf)
		if err != nil {
			return [2]float64{}, err
		}
		meds[i] = m
	}
	slices.Sort(meds)
	lo := int(0.025 * float64(resamples))
	hi := int(0.975*float64(resamples)) - 1
	if hi < lo {
		hi = lo
	}
	return [2]float64{meds[lo], meds[hi]}, nil
}

// SummarizePairedTiming computes per-side medians, per-round speedup ratios
// (baseUs[i] / candUs[i]), median speedup, 95% bootstrap confidence interval,
// and timing [Verdict] against threshold.
func SummarizePairedTiming(baseUs, candUs []float64, resamples int, threshold float64, rng *rand.Rand) (baseMed, candMed, medSpeedup float64, ci95 [2]float64, verdict Verdict, err error) {
	if len(baseUs) != len(candUs) {
		return 0, 0, 0, [2]float64{}, Fail, fmt.Errorf("paired timing: length mismatch (%d vs %d)", len(baseUs), len(candUs))
	}
	if len(baseUs) < 10 {
		return 0, 0, 0, [2]float64{}, Fail, fmt.Errorf("paired timing: rounds=%d, want >= 10", len(baseUs))
	}
	if threshold <= 0 || math.IsNaN(threshold) || math.IsInf(threshold, 0) {
		return 0, 0, 0, [2]float64{}, Fail, fmt.Errorf("paired timing: invalid threshold %v", threshold)
	}
	ratios := make([]float64, len(baseUs))
	for i := range baseUs {
		b, c := baseUs[i], candUs[i]
		if b <= 0 || c <= 0 || math.IsNaN(b) || math.IsNaN(c) || math.IsInf(b, 0) || math.IsInf(c, 0) {
			return 0, 0, 0, [2]float64{}, Fail, fmt.Errorf("paired timing: non-positive or non-finite sample at round %d (base=%v, cand=%v)", i, b, c)
		}
		ratios[i] = b / c
	}
	baseMed, err = Median(baseUs)
	if err != nil {
		return 0, 0, 0, [2]float64{}, Fail, err
	}
	candMed, err = Median(candUs)
	if err != nil {
		return 0, 0, 0, [2]float64{}, Fail, err
	}
	medSpeedup, err = Median(ratios)
	if err != nil {
		return 0, 0, 0, [2]float64{}, Fail, err
	}
	ci95, err = BootstrapMedianCI95(ratios, resamples, rng)
	if err != nil {
		return 0, 0, 0, [2]float64{}, Fail, err
	}
	verdict = Fail
	if ci95[0] >= threshold {
		verdict = Pass
	}
	return baseMed, candMed, medSpeedup, ci95, verdict, nil
}

// Parse decodes a JSON receipt strictly, rejecting unknown fields and trailing
// tokens. A receipt with a parity section must also be in canonical form
// (SLICE1 §8.1): valid UTF-8, no repeated member names, numbers of
// magnitude at most 2^53-1, and every slice-1 member exactly as its
// re-encoding writes it, so that gate digests over the parsed
// receipt equal digests over the producer's bytes. Call [Receipt.Validate]
// (or [Verify]) to enforce semantic and mathematical self-consistency
// rules.
func Parse(data []byte) (*Receipt, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	var r Receipt
	if err := dec.Decode(&r); err != nil {
		return nil, fmt.Errorf("parse receipt: %w", err)
	}
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		if err == nil {
			return nil, errors.New("parse receipt: trailing JSON value after receipt object")
		}
		return nil, fmt.Errorf("parse receipt: trailing bytes: %w", err)
	}
	if r.Parity != nil {
		if err := checkUTF8(data); err != nil {
			return nil, fmt.Errorf("parse receipt: %w", err)
		}
		if err := checkDuplicateKeys(data); err != nil {
			return nil, fmt.Errorf("parse receipt: %w", err)
		}
		if err := checkCanonical(data, &r); err != nil {
			return nil, fmt.Errorf("parse receipt: not in canonical form: %w", err)
		}
	}
	return &r, nil
}
