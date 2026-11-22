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

	CheckStaticContract = "static-contract"
	CheckDeviceParity   = "device-parity"
	CheckPairedTiming   = "paired-timing"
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
	Quality         *Quality     `json:"quality,omitempty"`
	EndToEnd        *EndToEnd    `json:"end_to_end,omitempty"`
	Extensions      Extensions   `json:"extensions,omitzero"`
}

// StatusNote returns a concise qualification of the receipt's verdict scope.
// When Verdict is [Pass] and EndToEnd is nil, it returns
// "faster in isolation (warm L2), not verified end to end", naming the
// timing section's L2 mode. It assumes r is valid: a PASS receipt has a
// timing section, and a nil one reads as warm.
func (r *Receipt) StatusNote() string {
	if r == nil || r.Verdict != Pass {
		return "rejected"
	}
	if r.EndToEnd == nil {
		return fmt.Sprintf("faster in isolation (%s L2), not verified end to end", r.Timing.L2Mode())
	}
	return "verified end to end"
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
	Verdict            Verdict     `json:"verdict"`
	Detail             string      `json:"detail,omitempty"`
}

// PostParity records the parity checks of timed candidate launches: Checked
// randomly chosen timed launches of the candidate had their output NaN-filled
// before the launch and compared with the reference after it, and Passed of
// them matched bit for bit.
type PostParity struct {
	Checked int `json:"checked"`
	Passed  int `json:"passed"`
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
// This is gate version 2: every timed launch is preceded by a persistence
// reset, and randomly chosen timed candidate launches are parity-checked. A
// flushed section adds its L2 parameters.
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
	return GateDefinitionDigest(CheckPairedTiming, params)
}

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
