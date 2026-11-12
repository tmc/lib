package autotune

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

// A DecisionSpec supplies what a [kernelrank.Decision] records and a
// [Daemon] does not: which device and toolchain the samples came from,
// what a sample's time encloses, where the samples can be checked, and
// the launches and work of each candidate. Nothing in it is defaulted
// from another device.
type DecisionSpec struct {
	ID         string // default: the daemon's ShapeKey
	Experiment string // default: ID
	Workload   kernelrank.Workload
	Device     kernelrank.Device
	Toolchain  kernelrank.Toolchain
	Boundary   kernelrank.Boundary

	// Provenance is copied to the decision. Its Waived list is replaced
	// by what the built record lacks; see [Daemon.Decision].
	Provenance kernelrank.Provenance

	// Capture names the capture [Daemon.Decision] returns, and
	// SampleMarking says how a sample's time is known. A sample is
	// retained only if the caller keeps the capture.
	Capture       string
	SampleMarking kernelrank.Marking

	// Describe returns the launches and modelled work of a variant. The
	// daemon knows a candidate's schedule knobs, not its grid or the
	// bytes and FLOPs it does, so the caller must say. A launch that
	// leaves its register count unset gets the count the collector read.
	Describe func(v Variant) ([]kernelrank.Launch, kernelrank.Work, error)

	// Split returns [kernelrank.Fit] or [kernelrank.HeldOut] for a
	// candidate. Nil puts every candidate in the fit split.
	Split func(c ScheduleCandidate) string
}

// A CaptureRecord is what the daemon measured for one candidate, as it
// appears in the capture [Daemon.Decision] returns.
type CaptureRecord struct {
	Candidate ScheduleCandidate `json:"candidate"`
	SamplesUS []float64         `json:"samples_us,omitempty"`
	Stalls    StallHistogram    `json:"stalls"`
	Metrics   RangeMetrics      `json:"metrics"`
	Sampling  SamplingCounts    `json:"sampling"`
	Error     string            `json:"error,omitempty"` // why the candidate was disqualified
}

// Decision returns the daemon's measurements as one kernelrank decision,
// with its candidates in name order, and the capture the decision's
// samples cite by digest: the JSON encoding of a [CaptureRecord] per
// candidate. The digest names bytes only the caller can keep.
//
// A candidate the daemon disqualified is recorded as failed, with no
// samples. A candidate sampled once by a collector that reports only a
// median has that one sample.
//
// The daemon does not interleave candidates, and records no resident
// block count; a collector may report no stall samples or keep no
// per-launch times. Whatever the built record lacks by
// [kernelrank.Decision.Missing] is listed in its Provenance.Waived, so a
// reader sees what the live loop did not measure. Decision returns an
// error if the record does not validate, which includes fewer than two
// measured candidates.
func (d *Daemon) Decision(spec DecisionSpec) (kernelrank.Decision, []byte, error) {
	if spec.Describe == nil {
		return kernelrank.Decision{}, nil, errors.New("autotune decision: no description of the candidates' launches and work")
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	names := make([]string, 0, len(d.measured))
	for name := range d.measured {
		names = append(names, name)
	}
	slices.Sort(names)
	records := make([]CaptureRecord, 0, len(names))
	for _, name := range names {
		m := d.measured[name]
		r := CaptureRecord{Candidate: m.variant.Candidate, SamplesUS: m.samples, Stalls: m.stalls, Metrics: m.obs.Metrics, Sampling: m.obs.Sampling}
		if m.err != nil {
			r.Error = m.err.Error()
		}
		records = append(records, r)
	}
	capture, err := json.Marshal(records)
	if err != nil {
		return kernelrank.Decision{}, nil, fmt.Errorf("autotune decision: %w", err)
	}
	digest := fmt.Sprintf("%x", sha256.Sum256(capture))

	out := kernelrank.Decision{
		Schema: kernelrank.Schema, ID: spec.ID, Experiment: spec.Experiment,
		Workload: spec.Workload, Device: spec.Device, Toolchain: spec.Toolchain,
		Boundary: spec.Boundary, Provenance: spec.Provenance,
	}
	if out.ID == "" {
		out.ID = d.cfg.ShapeKey
	}
	if out.Experiment == "" {
		out.Experiment = out.ID
	}
	if out.Workload.Label == "" {
		out.Workload.Label = d.cfg.ShapeKey
	}
	for i, name := range names {
		m := d.measured[name]
		c := kernelrank.Candidate{Name: name, Split: kernelrank.Fit}
		if spec.Split != nil {
			c.Split = spec.Split(m.variant.Candidate)
		}
		if c.Launches, c.Work, err = spec.Describe(m.variant); err != nil {
			return kernelrank.Decision{}, nil, fmt.Errorf("autotune decision: describe %s: %w", name, err)
		}
		c.Launches = slices.Clone(c.Launches)
		if code := m.variant.Source.Code; code != "" {
			c.SourceSHA256 = fmt.Sprintf("%x", sha256.Sum256([]byte(code)))
		}
		if m.err != nil {
			c.Outcome = kernelrank.Failed
			out.Candidates = append(out.Candidates, c)
			continue
		}
		if regs := m.obs.Metrics.RegisterCount; regs > 0 {
			for j := range c.Launches {
				if c.Launches[j].Registers == nil {
					c.Launches[j].Registers = &regs
				}
			}
		}
		for _, us := range records[i].SamplesUS {
			c.Samples = append(c.Samples, kernelrank.Sample{Ns: int64(math.Round(us * 1000)), Marking: spec.SampleMarking,
				Capture: spec.Capture, CaptureSHA256: digest})
		}
		if h := m.stalls; h.TotalSamples > 0 {
			src := "autotune stall histogram of " + name
			c.Profiles = []kernelrank.Profile{
				{Metric: kernelrank.NeedStalls, Value: float64(h.TotalSamples), Source: src + ": PC samples"},
				{Metric: "stall_profile.wait_tmem", Value: h.Ratio(h.WaitTMEM), Source: src},
				{Metric: "stall_profile.wait_mbarrier", Value: h.Ratio(h.WaitMBarrier), Source: src},
				{Metric: "stall_profile.mio_throttle", Value: h.Ratio(h.MIOThrottle), Source: src},
				{Metric: "stall_profile.math_throttle", Value: h.Ratio(h.MathThrottle), Source: src},
				{Metric: "stall_profile.long_scoreboard", Value: h.Ratio(h.LongScoreboard), Source: src},
			}
		}
		out.Candidates = append(out.Candidates, c)
	}
	out.Provenance.Interleaved = false
	out.Provenance.Waived = out.Missing()
	if err := out.Validate(); err != nil {
		return kernelrank.Decision{}, nil, fmt.Errorf("autotune decision: %w", err)
	}
	return out, capture, nil
}

// DeviceFacts returns the twin's capacities as kernelrank device facts,
// each with the basis the twin has for it: the L2 size is probed where
// the device table read it from the twin's product, and everything else
// is a table or hand-entered value this package did not measure.
func (t HardwareTwin) DeviceFacts() map[string]kernelrank.Fact {
	note := "autotune hardware twin for " + t.Target + ": a device table or hand-entered value, not measured"
	facts := make(map[string]kernelrank.Fact)
	add := func(name string, v float64, basis kernelrank.Basis, note string) {
		if v > 0 {
			facts[name] = kernelrank.Fact{Value: v, Basis: basis, Note: note}
		}
	}
	add(kernelrank.FactSMCount, float64(t.SMCount), kernelrank.Unverified, note)
	add(kernelrank.FactMemoryBytes, float64(t.HBMBytes), kernelrank.Unverified, note)
	if l2, ok := probedL2(t.Target, twinProducts[t.Target]); ok && l2 == t.L2CacheBytes {
		add(kernelrank.FactL2Bytes, float64(l2), kernelrank.Probed, "autotune hardware twin for "+t.Target+": the size the device table's probe of the product read from the driver, not measured")
	} else {
		add(kernelrank.FactL2Bytes, float64(t.L2CacheBytes), kernelrank.Unverified, note)
	}
	return facts
}

// KernelrankPredict returns a [DaemonConfig.Predict] that prices a
// candidate with p, as a candidate of d described by describe. It lets a
// model calibrated on a kernelrank corpus choose what the daemon samples
// next. The decision supplies the device and boundary p prices at; its
// own candidates are not read.
//
// A candidate p declines, or describe cannot describe, is an error, which
// the daemon orders after the candidates p prices. p sees only launches
// and work: two candidates that differ in nothing describe reports get
// the same time, and the daemon then orders them by its weights.
func KernelrankPredict(p kernelrank.Predictor, d kernelrank.Decision, describe func(v Variant) ([]kernelrank.Launch, kernelrank.Work, error)) func(ScheduleCandidate) (float64, error) {
	return func(c ScheduleCandidate) (float64, error) {
		launches, work, err := describe(Variant{Candidate: c})
		if err != nil {
			return 0, fmt.Errorf("describe %s: %w", c.Name, err)
		}
		ns, err := p(d, kernelrank.Candidate{Name: c.Name, Split: kernelrank.HeldOut, Launches: launches, Work: work})
		if err != nil {
			return 0, fmt.Errorf("predict %s: %w", c.Name, err)
		}
		return ns / 1000, nil
	}
}

// Predictor returns [ScheduleWeights.Predict] over candidates as a
// kernelrank predictor, so the weights can be scored on a decision
// beside any other model. It matches a decision's candidates by name and
// returns an error wrapping [kernelrank.ErrUnknown] for one it was not
// given.
func (w ScheduleWeights) Predictor(candidates []ScheduleCandidate) kernelrank.Predictor {
	byName := make(map[string]ScheduleCandidate, len(candidates))
	for _, c := range candidates {
		byName[c.Name] = c
	}
	return func(_ kernelrank.Decision, c kernelrank.Candidate) (float64, error) {
		sc, ok := byName[c.Name]
		if !ok {
			return 0, fmt.Errorf("%w: no schedule candidate named %s", kernelrank.ErrUnknown, c.Name)
		}
		return w.Predict(sc) * 1000, nil
	}
}
