package eval

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"
)

// A PerturbationKind identifies how a determinism rerun perturbs execution order.
type PerturbationKind string

const (
	// PerturbLaunchOrder varies kernel launch serialization and stream order.
	PerturbLaunchOrder PerturbationKind = "launch_order"

	// PerturbReductionOrder varies floating-point reduction accumulation order.
	PerturbReductionOrder PerturbationKind = "reduction_order"

	// PerturbSplitK varies split-K GEMM/reduction partitioning.
	PerturbSplitK PerturbationKind = "split_k"

	// PerturbBatchOrder varies request or batch-element execution order.
	PerturbBatchOrder PerturbationKind = "batch_order"
)

var defaultPerturbationKinds = []PerturbationKind{
	PerturbLaunchOrder,
	PerturbReductionOrder,
	PerturbSplitK,
	PerturbBatchOrder,
}

// A Perturbation describes one perturbed execution schedule for a determinism
// rerun. Callers can pass [Perturbation.Env] directly to their kernel runner.
type Perturbation struct {
	Kind   PerturbationKind  `json:"kind"`
	Seed   uint64            `json:"seed,omitempty"`
	Trial  int               `json:"trial"`
	Trials int               `json:"trials,omitempty"`
	Knobs  map[string]string `json:"knobs,omitempty"`
}

// Env returns a fresh environment/knob map for p, combining standard CUDA and
// runner perturbation knobs with any explicit overrides in p.Knobs.
func (p Perturbation) Env() map[string]string {
	env := map[string]string{
		"EVAL_PERTURB_KIND":  string(p.Kind),
		"EVAL_PERTURB_SEED":  strconv.FormatUint(p.Seed, 10),
		"EVAL_PERTURB_TRIAL": strconv.Itoa(p.Trial),
	}
	switch p.Kind {
	case PerturbLaunchOrder:
		if p.Trial%2 == 0 {
			env["CUDA_LAUNCH_BLOCKING"] = "0"
		} else {
			env["CUDA_LAUNCH_BLOCKING"] = "1"
		}
		env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
	case PerturbReductionOrder:
		env["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
		if p.Trial%2 == 0 {
			env["EVAL_REDUCTION_ORDER"] = "reverse"
		} else {
			env["EVAL_REDUCTION_ORDER"] = "shuffle"
		}
	case PerturbSplitK:
		env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
		env["EVAL_SPLIT_K"] = strconv.Itoa(2 << (p.Trial % 4))
	case PerturbBatchOrder:
		if p.Trial%2 == 0 {
			env["EVAL_BATCH_ORDER"] = "reverse"
		} else {
			env["EVAL_BATCH_ORDER"] = "shuffle"
		}
	}
	maps.Copy(env, p.Knobs)
	return env
}

// A DeterminismConfig controls how [DeterminismAudit] perturbs execution.
type DeterminismConfig struct {
	// Kinds lists the perturbation kinds to run. When empty, all four
	// built-in kinds are run.
	Kinds []PerturbationKind

	// Trials is the number of perturbed runs per perturbation kind.
	// Values <= 0 default to 1.
	Trials int

	// Seed seeds perturbation schedule selection across trials.
	Seed uint64

	// Knobs are optional extra environment/runner knobs merged into every
	// perturbation's Env map.
	Knobs map[string]string
}

func (c DeterminismConfig) perturbations() []Perturbation {
	kinds := c.Kinds
	if len(kinds) == 0 {
		kinds = defaultPerturbationKinds
	}
	trials := max(c.Trials, 1)
	out := make([]Perturbation, 0, len(kinds)*trials)
	for ki, kind := range kinds {
		for trial := range trials {
			var knobs map[string]string
			if len(c.Knobs) > 0 {
				knobs = maps.Clone(c.Knobs)
			}
			out = append(out, Perturbation{
				Kind:   kind,
				Seed:   c.Seed + uint64(ki*trials+trial),
				Trial:  trial,
				Trials: trials,
				Knobs:  knobs,
			})
		}
	}
	return out
}

// A StageDump is the recorded input and output bit patterns of one kernel or
// pipeline stage during a single run.
//
// Either Output (float32) or OutputRaw (raw bytes) may be populated. When Input
// or InputRaw is provided, [DeterminismAudit] distinguishes root-cause
// nondeterministic kernels (inputs bit-identical, outputs bit-different) from
// downstream propagation (inputs already differed). When inputs are omitted,
// the first differing stage in execution order is marked as root cause and
// later differing stages in the same run are marked as propagated.
type StageDump struct {
	Name      string    `json:"name"`
	Input     []float32 `json:"input,omitempty"`
	InputRaw  []byte    `json:"input_raw,omitempty"`
	Output    []float32 `json:"output,omitempty"`
	OutputRaw []byte    `json:"output_raw,omitempty"`
}

// A StageRunner executes a pipeline with the given enabled attributes and
// perturbation, returning the ordered sequence of kernel/stage dumps.
// For the baseline run, p is the zero [Perturbation] (p.Kind == "").
type StageRunner func(enabled []string, p Perturbation) ([]StageDump, error)

// A NonDeterministicKernel records one kernel or stage whose output bits
// changed under a perturbed execution order.
type NonDeterministicKernel struct {
	Stage           string           `json:"stage"`
	StageIndex      int              `json:"stage_index"`
	Perturbation    PerturbationKind `json:"perturbation"`
	Trial           int              `json:"trial"`
	Seed            uint64           `json:"seed,omitempty"`
	BitDiffs        int              `json:"bit_diffs"`
	Elements        int              `json:"elements"`
	MaxULPDiff      uint64           `json:"max_ulp_diff"`
	MaxAbsDiff      float64          `json:"max_abs_diff"`
	HasNaNDiff      bool             `json:"has_nan_diff,omitempty"`
	HasInfDiff      bool             `json:"has_inf_diff,omitempty"`
	FirstDiffIndex  int              `json:"first_diff_index"`
	BaselineBits    uint32           `json:"baseline_bits,omitempty"`
	PerturbedBits   uint32           `json:"perturbed_bits,omitempty"`
	BaselineHash    string           `json:"baseline_hash"`
	PerturbedHash   string           `json:"perturbed_hash"`
	RootCause       bool             `json:"root_cause"`
	Propagated      bool             `json:"propagated"`
	UpstreamStage   string           `json:"upstream_stage,omitempty"`
	InputsIdentical bool             `json:"inputs_identical"`
	InputsChecked   bool             `json:"inputs_checked"`
}

// A DeterminismReport is the result of auditing a pipeline across perturbed
// launch and reduction orders.
type DeterminismReport struct {
	Deterministic bool                     `json:"deterministic"`
	Enabled       []string                 `json:"enabled,omitempty"`
	Stages        []string                 `json:"stages,omitempty"`
	Perturbations []Perturbation           `json:"perturbations,omitempty"`
	Flagged       []NonDeterministicKernel `json:"flagged,omitempty"`
	RootCauses    []string                 `json:"root_causes,omitempty"`
	Propagated    []string                 `json:"propagated,omitempty"`
}

// String formats r as a human-readable summary of determinism audit findings.
func (r *DeterminismReport) String() string {
	if r == nil {
		return "determinism: <nil>"
	}
	var b strings.Builder
	fmt.Fprintf(&b, "deterministic: %v (%d stages, %d perturbations, %d flagged)",
		r.Deterministic, len(r.Stages), len(r.Perturbations), len(r.Flagged))
	if len(r.RootCauses) > 0 {
		fmt.Fprintf(&b, "\n\troot-cause kernels: %v", r.RootCauses)
	}
	if len(r.Propagated) > 0 {
		fmt.Fprintf(&b, "\n\tpropagated kernels: %v", r.Propagated)
	}
	for _, f := range r.Flagged {
		role := "root-cause"
		if f.Propagated {
			role = fmt.Sprintf("propagated from %s", f.UpstreamStage)
		}
		fmt.Fprintf(&b, "\n\tstage[%d] %s (%s, %s trial %d): %d/%d bit diffs, max_ulp=%d, max_abs=%g, first_idx=%d, hash %s != %s",
			f.StageIndex, f.Stage, role, f.Perturbation, f.Trial,
			f.BitDiffs, f.Elements, f.MaxULPDiff, f.MaxAbsDiff,
			f.FirstDiffIndex, shortHash(f.BaselineHash), shortHash(f.PerturbedHash))
	}
	return b.String()
}

func shortHash(h string) string {
	if len(h) > 12 {
		return h[:12]
	}
	return h
}

// DeterminismAudit runs a baseline pass followed by each perturbation in cfg,
// comparing every stage's output bits (exact IEEE-754 float32 bits or raw
// bytes) against the baseline. It flags every kernel whose output bits change
// and separates root-cause nondeterminism from downstream propagation.
func DeterminismAudit(enabled []string, cfg DeterminismConfig, run StageRunner) (*DeterminismReport, error) {
	if run == nil {
		return nil, errors.New("parity: determinism audit needs a StageRunner")
	}
	base, err := run(slices.Clone(enabled), Perturbation{})
	if err != nil {
		return nil, fmt.Errorf("parity: determinism baseline: %w", err)
	}
	stages := make([]string, len(base))
	for i, s := range base {
		stages[i] = s.Name
	}
	perts := cfg.perturbations()
	rep := &DeterminismReport{
		Deterministic: true,
		Enabled:       slices.Clone(enabled),
		Stages:        stages,
		Perturbations: perts,
	}

	rootSet := make(map[string]bool)
	propSet := make(map[string]bool)

	for _, p := range perts {
		got, err := run(slices.Clone(enabled), p)
		if err != nil {
			return nil, fmt.Errorf("parity: determinism %s trial %d: %w", p.Kind, p.Trial, err)
		}
		if len(got) != len(base) {
			return nil, fmt.Errorf("parity: determinism %s trial %d: %d stages, baseline had %d",
				p.Kind, p.Trial, len(got), len(base))
		}
		firstUpstream := ""
		for i := range base {
			if got[i].Name != base[i].Name {
				return nil, fmt.Errorf("parity: determinism %s trial %d: stage %d is %q, baseline was %q",
					p.Kind, p.Trial, i, got[i].Name, base[i].Name)
			}
			diff, changed := compareStageOutputs(base[i], got[i])
			if !changed {
				continue
			}
			rep.Deterministic = false
			inputsChecked, inputsEqual := compareStageInputs(base[i], got[i])

			var rootCause, propagated bool
			var upstream string
			if inputsChecked {
				if inputsEqual {
					rootCause = true
				} else {
					propagated = true
					upstream = firstUpstream
				}
			} else if firstUpstream == "" {
				rootCause = true
			} else {
				propagated = true
				upstream = firstUpstream
			}
			if firstUpstream == "" {
				firstUpstream = base[i].Name
			}

			diff.Stage = base[i].Name
			diff.StageIndex = i
			diff.Perturbation = p.Kind
			diff.Trial = p.Trial
			diff.Seed = p.Seed
			diff.RootCause = rootCause
			diff.Propagated = propagated
			diff.UpstreamStage = upstream
			diff.InputsChecked = inputsChecked
			diff.InputsIdentical = inputsEqual
			rep.Flagged = append(rep.Flagged, diff)

			if rootCause {
				rootSet[base[i].Name] = true
			} else if propagated {
				propSet[base[i].Name] = true
			}
		}
	}

	// Preserve stage execution order in RootCauses and Propagated. A stage that
	// is a root cause in any trial is reported in RootCauses, not Propagated.
	for _, name := range stages {
		if rootSet[name] {
			rep.RootCauses = append(rep.RootCauses, name)
		} else if propSet[name] {
			rep.Propagated = append(rep.Propagated, name)
		}
	}
	return rep, nil
}

func compareStageInputs(base, got StageDump) (checked, equal bool) {
	hasFloat := len(base.Input) > 0 || len(got.Input) > 0
	hasRaw := len(base.InputRaw) > 0 || len(got.InputRaw) > 0
	if !hasFloat && !hasRaw {
		return false, false
	}
	if hasFloat && !float32BitsEqual(base.Input, got.Input) {
		return true, false
	}
	if hasRaw && !bytes.Equal(base.InputRaw, got.InputRaw) {
		return true, false
	}
	return true, true
}

func float32BitsEqual(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return false
		}
	}
	return true
}

func compareStageOutputs(base, got StageDump) (NonDeterministicKernel, bool) {
	if len(base.Output) > 0 || len(got.Output) > 0 {
		return compareFloat32Outputs(base.Output, got.Output)
	}
	return compareRawOutputs(base.OutputRaw, got.OutputRaw)
}

func compareFloat32Outputs(a, b []float32) (NonDeterministicKernel, bool) {
	n := min(len(a), len(b))
	total := max(len(a), len(b))
	var (
		bitDiffs   int
		maxULP     uint64
		maxAbs     float64
		hasNaN     bool
		hasInf     bool
		firstIdx   = -1
		baseBits   uint32
		pertBits   uint32
	)
	for i := range n {
		ba := math.Float32bits(a[i])
		bb := math.Float32bits(b[i])
		if ba == bb {
			continue
		}
		bitDiffs++
		if firstIdx < 0 {
			firstIdx = i
			baseBits = ba
			pertBits = bb
		}
		ca, cb := Float32.Classify(ba), Float32.Classify(bb)
		aNaN := ca == PosNaN || ca == NegNaN
		bNaN := cb == PosNaN || cb == NegNaN
		aInf := ca == PosInf || ca == NegInf
		bInf := cb == PosInf || cb == NegInf
		if aNaN || bNaN {
			hasNaN = true
			continue
		}
		if aInf || bInf {
			hasInf = true
		}
		d := Float32.ordered(ba) - Float32.ordered(bb)
		if d < 0 {
			d = -d
		}
		if uint64(d) > maxULP {
			maxULP = uint64(d)
		}
		absDiff := math.Abs(float64(a[i]) - float64(b[i]))
		if !math.IsNaN(absDiff) && !math.IsInf(absDiff, 0) && absDiff > maxAbs {
			maxAbs = absDiff
		}
	}
	if len(a) != len(b) {
		if firstIdx < 0 {
			firstIdx = n
			if n < len(a) {
				baseBits = math.Float32bits(a[n])
			}
			if n < len(b) {
				pertBits = math.Float32bits(b[n])
			}
		}
		bitDiffs += total - n
	}
	if bitDiffs == 0 {
		return NonDeterministicKernel{}, false
	}
	return NonDeterministicKernel{
		BitDiffs:       bitDiffs,
		Elements:       total,
		MaxULPDiff:     maxULP,
		MaxAbsDiff:     maxAbs,
		HasNaNDiff:     hasNaN,
		HasInfDiff:     hasInf,
		FirstDiffIndex: firstIdx,
		BaselineBits:   baseBits,
		PerturbedBits:  pertBits,
		BaselineHash:   hashFloat32s(a),
		PerturbedHash:  hashFloat32s(b),
	}, true
}

func compareRawOutputs(a, b []byte) (NonDeterministicKernel, bool) {
	if bytes.Equal(a, b) {
		return NonDeterministicKernel{}, false
	}
	n := min(len(a), len(b))
	total := max(len(a), len(b))
	var (
		diffs    int
		firstIdx = -1
		baseByte uint32
		pertByte uint32
	)
	for i := range n {
		if a[i] != b[i] {
			diffs++
			if firstIdx < 0 {
				firstIdx = i
				baseByte = uint32(a[i])
				pertByte = uint32(b[i])
			}
		}
	}
	if len(a) != len(b) {
		if firstIdx < 0 {
			firstIdx = n
			if n < len(a) {
				baseByte = uint32(a[n])
			}
			if n < len(b) {
				pertByte = uint32(b[n])
			}
		}
		diffs += total - n
	}
	return NonDeterministicKernel{
		BitDiffs:       diffs,
		Elements:       total,
		FirstDiffIndex: firstIdx,
		BaselineBits:   baseByte,
		PerturbedBits:  pertByte,
		BaselineHash:   hash(a),
		PerturbedHash:  hash(b),
	}, true
}

func hashFloat32s(xs []float32) string {
	h := sha256.New()
	var buf [4]byte
	for _, x := range xs {
		binary.LittleEndian.PutUint32(buf[:], math.Float32bits(x))
		h.Write(buf[:])
	}
	return hex.EncodeToString(h.Sum(nil))
}
