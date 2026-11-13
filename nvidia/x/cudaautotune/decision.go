package cudaautotune

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
	"github.com/tmc/lib/nvidia/x/pairedtiming"
	"github.com/tmc/lib/nvidia/x/ptxasinfo"
)

// A DecisionSpec supplies what a [kernelrank.Decision] records and a
// [Loop] does not: the device and toolchain, what a sample's time
// encloses, where the samples can be checked, and each configuration's
// launches and work. Nothing in it is defaulted.
type DecisionSpec struct {
	Experiment string // default: the incumbent's key
	Workload   kernelrank.Workload
	Device     kernelrank.Device
	Toolchain  kernelrank.Toolchain
	Boundary   kernelrank.Boundary

	// Provenance is copied to each decision. Interleaved is set, since
	// confirmation alternates the arms, and Waived is replaced by what
	// the record lacks by [kernelrank.Decision.Missing].
	Provenance kernelrank.Provenance

	// Capture names the capture [RoundResult.Decisions] returns, and
	// SampleMarking says how a sample's time is known.
	Capture       string
	SampleMarking kernelrank.Marking

	// Describe returns the launches and work of a configuration. A launch
	// that leaves Registers, StaticShared or FrameBytes nil gets the value
	// ptxas reported for its kernel; ptxas's shared memory omits the
	// driver's per-block reservation.
	Describe func(c Config) ([]kernelrank.Launch, kernelrank.Work, error)
}

// Decisions returns one kernelrank decision per confirmed candidate and
// bench: the incumbent and the candidate as the two arms, their A/B
// confirmation samples, and the A/A samples as the control. It also
// returns the capture every sample cites by digest, the JSON encoding of
// the round's confirmation reports, which only the caller can keep.
func (r *RoundResult) Decisions(spec DecisionSpec) ([]kernelrank.Decision, []byte, error) {
	if spec.Describe == nil {
		return nil, nil, errors.New("knob decisions: no description of the configurations' launches and work")
	}
	type entry struct {
		Config string                         `json:"config"`
		Reps   map[string]pairedtiming.Report `json:"confirm"`
	}
	var entries []entry
	for _, res := range r.Results {
		if res.Stage == StageConfirm {
			entries = append(entries, entry{res.Config.Key(), res.Confirm})
		}
	}
	capture, err := json.Marshal(struct {
		Incumbent string  `json:"incumbent"`
		Confirmed []entry `json:"confirmed"`
	}{r.Incumbent.Key(), entries})
	if err != nil {
		return nil, nil, fmt.Errorf("knob decisions: %w", err)
	}
	sum := sha256.Sum256(capture)
	digest := hex.EncodeToString(sum[:])

	var out []kernelrank.Decision
	for _, res := range r.Results {
		if res.Stage != StageConfirm {
			continue
		}
		benches := make([]string, 0, len(res.Confirm))
		for b := range res.Confirm {
			benches = append(benches, b)
		}
		slices.Sort(benches)
		for _, bench := range benches {
			rep := res.Confirm[bench]
			d := kernelrank.Decision{
				Schema:     kernelrank.Schema,
				ID:         r.Incumbent.Key() + " vs " + res.Config.Key() + " on " + bench,
				Experiment: spec.Experiment,
				Workload:   spec.Workload,
				Device:     spec.Device,
				Toolchain:  spec.Toolchain,
				Boundary:   spec.Boundary,
				Provenance: spec.Provenance,
			}
			if d.Experiment == "" {
				d.Experiment = r.Incumbent.Key()
			}
			if d.Workload.Label == "" {
				d.Workload.Label = bench
			}
			var a, b, aa []float64
			for _, blk := range rep.AB {
				a = append(a, blk.A1, blk.A2)
				b = append(b, blk.B1, blk.B2)
			}
			for _, blk := range rep.AA {
				aa = append(aa, blk.A1, blk.B1, blk.B2, blk.A2)
			}
			ic, err := spec.candidate(r.Incumbent, r.IncumbentDigest, r.IncumbentReport, a, digest)
			if err != nil {
				return nil, nil, err
			}
			cc, err := spec.candidate(res.Config, res.SourceDigest, res.Report, b, digest)
			if err != nil {
				return nil, nil, err
			}
			kept := res.Promoted
			notKept := !kept
			ic.Kept, cc.Kept = &notKept, &kept
			d.Candidates = []kernelrank.Candidate{ic, cc}
			if len(aa) > 0 {
				d.Control = &kernelrank.Control{Kernel: ic.Name, Candidate: ic.Name, Ns: nanos(aa)}
			}
			d.Provenance.Interleaved = true
			d.Provenance.Waived = d.Missing()
			if err := d.Validate(); err != nil {
				return nil, nil, fmt.Errorf("knob decisions: %w", err)
			}
			out = append(out, d)
		}
	}
	return out, capture, nil
}

func (spec DecisionSpec) candidate(c Config, src string, rep *ptxasinfo.Report, samples []float64, digest string) (kernelrank.Candidate, error) {
	launches, work, err := spec.Describe(c)
	if err != nil {
		return kernelrank.Candidate{}, fmt.Errorf("knob decisions: describe %s: %w", c.Key(), err)
	}
	out := kernelrank.Candidate{Name: c.Key(), Split: kernelrank.Fit, Launches: slices.Clone(launches), Work: work, SourceSHA256: src}
	for i := range out.Launches {
		l := &out.Launches[i]
		f := lookupEntry(rep, l.Kernel)
		if f == nil {
			continue
		}
		if l.Registers == nil {
			l.Registers = ptr(f.Registers)
		}
		if l.StaticShared == nil {
			l.StaticShared = ptr(f.SharedMem)
		}
		if l.FrameBytes == nil {
			l.FrameBytes = ptr(f.StackFrame)
		}
	}
	for _, ns := range nanos(samples) {
		out.Samples = append(out.Samples, kernelrank.Sample{Ns: ns, Marking: spec.SampleMarking, Capture: spec.Capture, CaptureSHA256: digest})
	}
	return out, nil
}

func lookupEntry(rep *ptxasinfo.Report, name string) *ptxasinfo.Function {
	if rep == nil {
		return nil
	}
	for _, f := range rep.Functions() {
		if f.Entry && f.Name == name {
			return f
		}
	}
	return nil
}

func nanos(ts []float64) []int64 {
	out := make([]int64, len(ts))
	for i, t := range ts {
		out[i] = int64(math.Round(t))
	}
	return out
}

func ptr(v int) *int { return &v }
