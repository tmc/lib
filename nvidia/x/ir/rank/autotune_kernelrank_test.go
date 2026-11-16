package rank_test

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	autotune "github.com/tmc/lib/nvidia/x/ir/rank"
	kernelrank "github.com/tmc/lib/nvidia/x/ir/rank"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

// repeating is a synthetic device that keeps the launch times its median
// is taken over: the median and one launch 0.1% to each side.
type repeating struct{ *synthetic }

func (r repeating) SampleKernel(ctx context.Context, v autotune.TuneVariant, iters int) (autotune.ProfileObservation, autotune.StallHistogram, error) {
	obs, h, err := r.synthetic.SampleKernel(ctx, v, iters)
	if err == nil {
		obs.SamplesUS = []float64{obs.MedianUS * 1.001, obs.MedianUS * 0.999, obs.MedianUS}
	}
	return obs, h, err
}

// syntheticSpec describes the candidates of tmaCandidates as invented
// launches on an invented device with twin's capacities.
func syntheticSpec(twin autotune.HardwareTwin) autotune.DecisionSpec {
	return autotune.DecisionSpec{
		Device:    kernelrank.Device{Product: "synthetic device", Arch: twin.Target, Driver: "none", Marking: kernelrank.Synthetic, Facts: twin.DeviceFacts()},
		Toolchain: kernelrank.Toolchain{Compiler: "none", Flags: "none", Marking: kernelrank.Synthetic},
		Boundary:  kernelrank.Boundary{Kind: kernelrank.KernelSum, Method: "invented: the synthetic device's median", Marking: kernelrank.Synthetic},
		Provenance: kernelrank.Provenance{Custody: kernelrank.SyntheticStand, Source: "the synthetic device model of this package's tests",
			Date: "2026-11-12", Contention: "none: no device"},
		Capture:       "daemon",
		SampleMarking: kernelrank.Synthetic,
		Describe: func(v autotune.TuneVariant) ([]kernelrank.Launch, kernelrank.Work, error) {
			zero := 0
			return []kernelrank.Launch{{Kernel: "gemm", Count: 1, Grid: [3]uint32{uint32(twin.SMCount), 1, 1}, Block: [3]uint32{256, 1, 1},
					StaticShared: &zero, FrameBytes: &zero}},
				kernelrank.Work{ReadBytes: 64 << 20, WorkingSetBytes: 64 << 20, TensorFLOPs: 1 << 34, TensorPrecision: diag.BF16Tensor,
					Access: kernelrank.Sweep, Derivation: "invented"}, nil
		},
	}
}

// TestDaemonDecision checks that what a daemon measured becomes a
// kernelrank decision that keeps every sample, cites a capture that holds
// them, records disqualified candidates as failed, and waives exactly what
// the live loop did not record.
func TestDaemonDecision(t *testing.T) {
	twin, err := autotune.TwinForTarget("sm_100a")
	if err != nil {
		t.Fatal(err)
	}
	cands, syn := tmaCandidates()
	d, err := autotune.NewDaemon(autotune.DaemonConfig{Twin: twin, ShapeKey: "block", MaxTrials: len(cands),
		Builder: spillBuilder{knobBuilder{twin}, "s6"}}, repeating{syn})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := d.Step(context.Background(), cands); err != nil {
		t.Fatal(err)
	}
	// Everything is measured, so a second step samples the serving
	// kernel again; its samples add to the first trial's.
	res, err := d.Step(context.Background(), cands)
	if err != nil {
		t.Fatal(err)
	}
	if res.Serving.Name != "s4" || len(res.Trials) != 1 {
		t.Fatalf("second step sampled %d candidates with %s serving; want one, s4", len(res.Trials), res.Serving.Name)
	}
	dec, capture, err := d.Decision(syntheticSpec(twin))
	if err != nil {
		t.Fatal(err)
	}
	if err := dec.Validate(); err != nil {
		t.Fatal(err)
	}
	if dec.ID != "block" || dec.Experiment != "block" || dec.Workload.Label != "block" {
		t.Errorf("id %q experiment %q workload %q; want the shape key for each", dec.ID, dec.Experiment, dec.Workload.Label)
	}
	if got, want := strings.Join(dec.Provenance.Waived, " "), "interleaved residency loser_run"; got != want {
		t.Errorf("waived %q, want %q", got, want)
	}
	digest := fmt.Sprintf("%x", sha256.Sum256(capture))
	var records []autotune.CaptureRecord
	if err := json.Unmarshal(capture, &records); err != nil {
		t.Fatal(err)
	}
	var names []string
	for i, c := range dec.Candidates {
		names = append(names, c.Name)
		r := records[i]
		if r.Candidate.Name != c.Name {
			t.Fatalf("capture record %d is %s, candidate is %s", i, r.Candidate.Name, c.Name)
		}
		if c.Name == "s6" {
			if c.Outcome != kernelrank.Failed || len(c.Samples) != 0 || len(r.SamplesUS) != 0 || !strings.Contains(r.Error, "STL") {
				t.Errorf("spilling candidate: outcome %q, %d samples, capture error %q; want failed with none", c.Outcome, len(c.Samples), r.Error)
			}
			continue
		}
		us := syn.us[c.Name]
		want := []int64{int64(math.Round(us * 1.001 * 1000)), int64(math.Round(us * 0.999 * 1000)), int64(math.Round(us * 1000))}
		if c.Name == "s4" {
			want = append(want, want...) // the serving kernel, sampled twice
		}
		var got []int64
		for j, s := range c.Samples {
			got = append(got, s.Ns)
			if s.CaptureSHA256 != digest || s.Capture != "daemon" || s.Marking != kernelrank.Synthetic {
				t.Errorf("%s sample %d: %+v; want the capture's digest %s", c.Name, j, s, digest)
			}
			if j < len(r.SamplesUS) && int64(math.Round(r.SamplesUS[j]*1000)) != s.Ns {
				t.Errorf("%s sample %d: %d ns, capture holds %g us", c.Name, j, s.Ns, r.SamplesUS[j])
			}
		}
		if !slices.Equal(got, want) || len(r.SamplesUS) != len(want) {
			t.Errorf("%s: samples %v (capture %v), want %v", c.Name, got, r.SamplesUS, want)
		}
		v, _ := knobBuilder{twin}.Build(context.Background(), cands[slices.IndexFunc(cands, func(x autotune.ScheduleCandidate) bool { return x.Name == c.Name })])
		if c.SourceSHA256 != fmt.Sprintf("%x", sha256.Sum256([]byte(v.Source.Code))) {
			t.Errorf("%s: source digest %s is not its source's", c.Name, c.SourceSHA256)
		}
		if l := c.Launches[0]; l.Registers == nil || *l.Registers != 168 {
			t.Errorf("%s: registers %v, want the 168 the collector read", c.Name, l.Registers)
		}
		if len(c.Profiles) != 6 || c.Profiles[0].Metric != kernelrank.NeedStalls || c.Profiles[0].Value != 1000 ||
			c.Profiles[2].Metric != "stall_profile.wait_mbarrier" || c.Profiles[2].Value != syn.stalls[c.Name].Ratio(syn.stalls[c.Name].WaitMBarrier) {
			t.Errorf("%s: profiles %+v", c.Name, c.Profiles)
		}
	}
	if want := []string{"s2", "s2_cta2", "s2_sparse", "s2_swz", "s3", "s4", "s6"}; !slices.Equal(names, want) {
		t.Errorf("candidates %v, want %v", names, want)
	}

	// The record is one kernelrank can score: every pair of candidates
	// that ran has a measured order, which a ranker that never picks is
	// told it was too close to call.
	tally, _ := kernelrank.Score([]kernelrank.Decision{dec}, func(kernelrank.Decision, kernelrank.Candidate, kernelrank.Candidate) kernelrank.Verdict {
		return kernelrank.Verdict{Call: kernelrank.Benchmark}
	}, nil)
	if tally.Pairs != 21 || tally.Unresolved != 6 || tally.TooClose != 15 {
		t.Errorf("scored %v; want 21 pairs, the 6 with the failed candidate unresolved", tally)
	}

	// The same samples, whatever order the candidates were given in.
	again, capture2, err := d.Decision(syntheticSpec(twin))
	if err != nil || string(capture2) != string(capture) || len(again.Candidates) != len(dec.Candidates) {
		t.Errorf("a second decision differs from the first: %v", err)
	}
}

// TestDaemonDecisionMedianOnly checks a collector that reports only a
// median: one sample a trial, and the record says it lacks repeats.
func TestDaemonDecisionMedianOnly(t *testing.T) {
	twin, _ := autotune.TwinForTarget("sm_100a")
	cands, syn := tmaCandidates()
	syn.stalls = map[string]autotune.StallHistogram{}
	// One candidate is sampled and then disqualified by what the
	// sample shows.
	syn.metrics["s2_swz"] = autotune.RangeMetrics{LocalSpillStoreBytes: 8}
	d, err := autotune.NewDaemon(autotune.DaemonConfig{Twin: twin, ShapeKey: "block", MaxTrials: 4, Builder: knobBuilder{twin}}, syn)
	if err != nil {
		t.Fatal(err)
	}
	spec := syntheticSpec(twin)
	spec.ID, spec.Experiment, spec.Workload.Label = "id", "experiment", "label"
	spec.Split = func(c autotune.ScheduleCandidate) string {
		if c.Name == "s2" {
			return kernelrank.HeldOut
		}
		return kernelrank.Fit
	}
	if _, _, err := d.Decision(spec); err == nil || !strings.Contains(err.Error(), "0 candidates") {
		t.Errorf("decision before any step: %v; want an error for 0 candidates", err)
	}
	if _, err := d.Step(context.Background(), cands); err != nil {
		t.Fatal(err)
	}
	dec, capture, err := d.Decision(spec)
	if err != nil {
		t.Fatal(err)
	}
	var records []autotune.CaptureRecord
	if err := json.Unmarshal(capture, &records); err != nil {
		t.Fatal(err)
	}
	if dec.ID != "id" || dec.Experiment != "experiment" || dec.Workload.Label != "label" {
		t.Errorf("id %q experiment %q workload %q; want the spec's", dec.ID, dec.Experiment, dec.Workload.Label)
	}
	if got, want := strings.Join(dec.Provenance.Waived, " "), "repeats interleaved residency stall_profile loser_run"; got != want {
		t.Errorf("waived %q, want %q", got, want)
	}
	if len(dec.Candidates) != 4 || len(records) != 4 {
		t.Fatalf("%d candidates and %d capture records after 4 trials", len(dec.Candidates), len(records))
	}
	for i, c := range dec.Candidates {
		if c.Name == "s2_swz" {
			if c.Outcome != kernelrank.Failed || len(c.Samples) != 0 || len(records[i].SamplesUS) != 0 || !strings.Contains(records[i].Error, "spilled") {
				t.Errorf("candidate that spilled when sampled: outcome %q, %d samples, capture %+v; want failed with none", c.Outcome, len(c.Samples), records[i])
			}
			continue
		}
		if len(c.Samples) != 1 || c.Samples[0].Ns != int64(syn.us[c.Name]*1000) || len(c.Profiles) != 0 {
			t.Errorf("%s: samples %+v profiles %+v; want the one median and no profile", c.Name, c.Samples, c.Profiles)
		}
		if want := map[bool]string{true: kernelrank.HeldOut, false: kernelrank.Fit}[c.Name == "s2"]; c.Split != want {
			t.Errorf("%s: split %q, want %q", c.Name, c.Split, want)
		}
	}
	spec.Describe = func(autotune.TuneVariant) ([]kernelrank.Launch, kernelrank.Work, error) {
		return nil, kernelrank.Work{}, fmt.Errorf("no geometry")
	}
	if _, _, err := d.Decision(spec); err == nil || !strings.Contains(err.Error(), "no geometry") {
		t.Errorf("failing description: %v", err)
	}
	spec.Describe = nil
	if _, _, err := d.Decision(spec); err == nil {
		t.Error("decision with no description of the candidates succeeded")
	}
}

// TestTwinKernelrankFacts checks that a twin's capacities carry the basis the
// twin has for them, are never called measured, and that a value the device
// table does not know is absent rather than zero.
func TestTwinKernelrankFacts(t *testing.T) {
	check := func(t *testing.T, target, name string, f kernelrank.Fact, ok bool, v float64, basis kernelrank.Basis) {
		t.Helper()
		switch {
		case v == 0 && ok:
			t.Errorf("%s %s: %+v; want absent, the table does not know it", target, name, f)
		case v != 0 && (!ok || f.Basis != basis || f.Value != v):
			t.Errorf("%s %s: %+v; want %v, %s", target, name, f, v, basis)
		}
	}
	for _, tt := range []struct {
		target string
		l2     kernelrank.Basis
	}{
		{"sm_121a", kernelrank.Probed},     // the table holds a probe of the GB10
		{"sm_100a", kernelrank.Unverified}, // datasheet values only
		{"sm_107a", kernelrank.Unverified}, // nothing known
	} {
		twin, err := autotune.TwinForTarget(tt.target)
		if err != nil {
			t.Fatal(err)
		}
		facts := twin.DeviceFacts()
		f, ok := facts[kernelrank.FactL2Bytes]
		check(t, tt.target, "L2", f, ok, float64(twin.L2CacheBytes), tt.l2)
		if ok && !strings.Contains(f.Note, "not measured") {
			t.Errorf("%s L2 note %q does not say it is not measured", tt.target, f.Note)
		}
		f, ok = facts[kernelrank.FactSMCount]
		check(t, tt.target, "SM count", f, ok, float64(twin.SMCount), kernelrank.Unverified)
		f, ok = facts[kernelrank.FactMemoryBytes]
		check(t, tt.target, "memory", f, ok, float64(twin.HBMBytes), kernelrank.Unverified)
		for name, f := range facts {
			if f.Basis == kernelrank.Measured {
				t.Errorf("%s %s is called measured", tt.target, name)
			}
		}
		edited := twin
		edited.L2CacheBytes++
		if f := edited.DeviceFacts()[kernelrank.FactL2Bytes]; f.Basis != kernelrank.Unverified {
			t.Errorf("%s with an L2 size that is not the probe's: basis %s, want unverified", tt.target, f.Basis)
		}
	}
	if facts := (autotune.HardwareTwin{Target: "none"}).DeviceFacts(); len(facts) != 0 {
		t.Errorf("empty twin has facts %v", facts)
	}
}

// TestDaemonPredictOption checks that a configured predictor orders the
// candidates not yet measured, that the weights break its ties and order
// what it declines, and that a time that is not a time counts as declined.
func TestDaemonPredictOption(t *testing.T) {
	twin, _ := autotune.TwinForTarget("sm_100a")
	cands, syn := tmaCandidates()
	price := map[string]float64{"s6": 1, "s3": 5, "s2_swz": 5, "s2_sparse": 0, "s2_cta2": math.Inf(1)}
	d, err := autotune.NewDaemon(autotune.DaemonConfig{Twin: twin, ShapeKey: "block", MaxTrials: len(cands), Builder: knobBuilder{twin},
		Predict: func(c autotune.ScheduleCandidate) (float64, error) {
			us, ok := price[c.Name]
			if !ok {
				// A time returned beside an error is not a price.
				return 0.5, fmt.Errorf("no price for %s", c.Name)
			}
			return us, nil
		}}, syn)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := d.Step(context.Background(), cands); err != nil {
		t.Fatal(err)
	}
	// The analytical baseline first, as always; then the priced ones,
	// s3 ahead of s2_swz because the weights by then prefer three
	// stages; then the declined ones in the weights' order.
	if got, want := strings.Join(syn.sampled, " "), "s2 s6 s3 s2_swz s4 s2_cta2 s2_sparse"; got != want {
		t.Errorf("sampled %s, want %s", got, want)
	}

	// Without the option the weights alone give another order.
	cands, syn = tmaCandidates()
	d, err = autotune.NewDaemon(autotune.DaemonConfig{Twin: twin, ShapeKey: "block", MaxTrials: len(cands), Builder: knobBuilder{twin}}, syn)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := d.Step(context.Background(), cands); err != nil {
		t.Fatal(err)
	}
	if got, want := strings.Join(syn.sampled, " "), "s2 s3 s4 s2_swz s2_cta2 s2_sparse s6"; got != want {
		t.Errorf("sampled %s without a predictor, want %s", got, want)
	}
}

// TestKernelrankPredict checks the adapter from a kernelrank predictor to
// the daemon's option: the candidate is priced as described, in
// microseconds, and a candidate that cannot be described or priced is
// declined.
func TestKernelrankPredict(t *testing.T) {
	twin, _ := autotune.TwinForTarget("sm_100a")
	spec := syntheticSpec(twin)
	dec := kernelrank.Decision{Device: spec.Device, Boundary: spec.Boundary}
	rate := kernelrank.Rate{NsPerUnit: 2, Basis: kernelrank.CorpusFit, Note: "test"}
	m := &kernelrank.Model{Product: spec.Device.Product, AllowUnverified: true, Scalar: rate, LaunchFloor: rate}
	describe := func(v autotune.TuneVariant) ([]kernelrank.Launch, kernelrank.Work, error) {
		if v.Candidate.TileK == 0 {
			return nil, kernelrank.Work{}, fmt.Errorf("no tile")
		}
		zero := 0
		return []kernelrank.Launch{{Kernel: "gemm", Count: 1, Grid: [3]uint32{uint32(twin.SMCount), 1, 1}, Block: [3]uint32{256, 1, 1},
				Registers: &zero, StaticShared: &zero, FrameBytes: &zero}},
			kernelrank.Work{ScalarFLOPs: float64(v.Candidate.TileK) * 1000, Derivation: "invented"}, nil
	}
	predict := autotune.KernelrankPredict(m.Predict, dec, describe)
	for _, tt := range []struct {
		k    int
		want float64 // microseconds
	}{{16, 32}, {64, 128}} {
		if us, err := predict(autotune.ScheduleCandidate{Name: "c", TileK: tt.k}); err != nil || us != tt.want {
			t.Errorf("TileK %d: %g us, %v; want %g", tt.k, us, err, tt.want)
		}
	}
	if _, err := predict(autotune.ScheduleCandidate{Name: "flat"}); err == nil || !strings.Contains(err.Error(), "describe flat: no tile") {
		t.Errorf("candidate that cannot be described: %v", err)
	}
	other := *m
	other.Product = "another device"
	if _, err := autotune.KernelrankPredict(other.Predict, dec, describe)(autotune.ScheduleCandidate{Name: "c", TileK: 16}); !errors.Is(err, kernelrank.ErrUnknown) {
		t.Errorf("model for another device: %v, want ErrUnknown", err)
	}

	// The daemon follows it: fewer FLOPs first, after the baseline.
	cands := []autotune.ScheduleCandidate{
		{Name: "base", Stages: 2, CTAGroup: 1, TileK: 64, AnalyticalCostUS: 1},
		{Name: "k64", Stages: 2, CTAGroup: 1, TileK: 64, AnalyticalCostUS: 2},
		{Name: "k16", Stages: 2, CTAGroup: 1, TileK: 16, AnalyticalCostUS: 4},
		{Name: "k32", Stages: 2, CTAGroup: 1, TileK: 32, AnalyticalCostUS: 3},
	}
	syn := &synthetic{us: map[string]float64{"base": 9, "k64": 8, "k16": 2, "k32": 4}, stalls: map[string]autotune.StallHistogram{}, metrics: map[string]autotune.RangeMetrics{}}
	d, err := autotune.NewDaemon(autotune.DaemonConfig{Twin: twin, ShapeKey: "block", MaxTrials: 2, Builder: knobBuilder{twin}, Predict: predict}, syn)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := d.Step(context.Background(), cands); err != nil {
		t.Fatal(err)
	}
	if got, want := strings.Join(syn.sampled, " "), "base k16"; got != want {
		t.Errorf("sampled %s, want %s: the analytical order would take k64 second", got, want)
	}
}

// TestRankersOnSyntheticModel scores the daemon's weights and kernelrank's
// structural model on the same decision, taken from the synthetic device.
// The numbers are invented, so the tallies say how the two machines
// connect and nothing about a device.
func TestRankersOnSyntheticModel(t *testing.T) {
	twin, _ := autotune.TwinForTarget("sm_100a")
	cands, syn := tmaCandidates()
	d, err := autotune.NewDaemon(autotune.DaemonConfig{Twin: twin, ShapeKey: "block", MaxTrials: len(cands), Builder: knobBuilder{twin}}, repeating{syn})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := d.Step(context.Background(), cands); err != nil {
		t.Fatal(err)
	}
	dec, _, err := d.Decision(syntheticSpec(twin))
	if err != nil {
		t.Fatal(err)
	}
	ds := []kernelrank.Decision{dec}
	model := kernelrank.Calibrate(dec.Device.Product, ds, true)
	for _, tt := range []struct {
		name string
		rank kernelrank.Ranker
		want kernelrank.Tally
	}{
		// The analytical cost orders shallow pipelines first, and the
		// synthetic device is fastest at four stages.
		{"analytical cost", autotune.ScheduleWeights{}.Predictor(cands).Ranker(0), kernelrank.Tally{Pairs: 21, Correct: 3, Backwards: 18}},
		// One histogram per sampled candidate moves the weights toward
		// four stages and turns 9 of the 18 around.
		{"weights after the loop", d.Weights().Predictor(cands).Ranker(0), kernelrank.Tally{Pairs: 21, Correct: 12, Backwards: 9}},
		// Every candidate does the same described work on the same
		// grid: kernelrank has no term for stages, cluster size or
		// swizzle, so it separates none of them.
		{"kernelrank structural", model.Rank, kernelrank.Tally{Pairs: 21, TooClose: 21}},
	} {
		got, _ := kernelrank.Score(ds, tt.rank, nil)
		if got != tt.want {
			t.Errorf("%s:\n got %v\nwant %v", tt.name, got, tt.want)
		}
	}
}

// TestWeightsPredictor checks the weights as a kernelrank predictor: the
// penalized analytical cost in nanoseconds, by candidate name.
func TestWeightsPredictor(t *testing.T) {
	cands := []autotune.ScheduleCandidate{{Name: "a", Stages: 2, AnalyticalCostUS: 10}, {Name: "b", Stages: 4, AnalyticalCostUS: 14}}
	p := autotune.ScheduleWeights{PreferStages: 4}.Predictor(cands)
	for name, want := range map[string]float64{"a": 10 * (1 + 2*autotune.StagePenalty) * 1000, "b": 14000} {
		if ns, err := p(kernelrank.Decision{}, kernelrank.Candidate{Name: name}); err != nil || ns != want {
			t.Errorf("%s: %g ns, %v; want %g", name, ns, err, want)
		}
	}
	if _, err := p(kernelrank.Decision{}, kernelrank.Candidate{Name: "c"}); !errors.Is(err, kernelrank.ErrUnknown) {
		t.Errorf("a candidate the predictor was not given: %v, want ErrUnknown", err)
	}
}

// TestRetainedGB10Decision checks the decision and capture kept from one
// native qualification on a GB10: the decision validates, every sample
// cites the capture's digest and equals the launch time the capture
// holds, and every candidate that ran has attributed stall samples.
//
// The files are the first of three processes of one run, chosen before
// the run. In that process t32_k16_s3 was disturbed (its first two
// launches took 123 and 186 us), so its median here is 31.3 us where the
// other two processes gave 27.9.
//
// The decision records the commit its binary was built from, 516e0564f.
// The branch has been rebased since: that commit is kept at
// refs/keep/autotune-gb10-decision-516e0564f, and its equivalent in this
// history is 73dd31bae.
func TestRetainedGB10Decision(t *testing.T) {
	capture, err := os.ReadFile("testdata/gb10-sgemm-capture.json")
	if err != nil {
		t.Fatal(err)
	}
	js, err := os.ReadFile("testdata/gb10-sgemm-decision.json")
	if err != nil {
		t.Fatal(err)
	}
	var d kernelrank.Decision
	if err := json.Unmarshal(js, &d); err != nil {
		t.Fatal(err)
	}
	if err := d.Validate(); err != nil {
		t.Fatal(err)
	}
	var records []autotune.CaptureRecord
	if err := json.Unmarshal(capture, &records); err != nil {
		t.Fatal(err)
	}
	p := d.Provenance
	if p.Custody != kernelrank.Local || len(p.Commit) != 40 || d.Device.Arch != "sm_121a" || d.Device.Driver == "" {
		t.Errorf("custody %q commit %q arch %q driver %q", p.Custody, p.Commit, d.Device.Arch, d.Device.Driver)
	}
	if want := []string{kernelrank.NeedInterleaved, kernelrank.NeedResources, kernelrank.NeedResidency, kernelrank.NeedLoser}; !slices.Equal(p.Waived, want) || !slices.Equal(d.Missing(), want) {
		t.Errorf("waived %v, missing %v, want %v", p.Waived, d.Missing(), want)
	}
	digest := fmt.Sprintf("%x", sha256.Sum256(capture))
	if len(records) != 9 || len(d.Candidates) != 9 {
		t.Fatalf("%d capture records and %d candidates, want 9 of each", len(records), len(d.Candidates))
	}
	ran := 0
	for i, c := range d.Candidates {
		r := records[i]
		if r.Candidate.Name != c.Name {
			t.Fatalf("capture record %d is %s, candidate is %s", i, r.Candidate.Name, c.Name)
		}
		if c.Outcome == kernelrank.Failed {
			if r.Error == "" || len(c.Samples) != 0 {
				t.Errorf("%s: failed with error %q and %d samples", c.Name, r.Error, len(c.Samples))
			}
			continue
		}
		ran++
		if len(c.Samples) != 20 || len(r.SamplesUS) != 20 {
			t.Errorf("%s: %d samples, %d in the capture, want 20", c.Name, len(c.Samples), len(r.SamplesUS))
			continue
		}
		for j, s := range c.Samples {
			if s.CaptureSHA256 != digest || s.Ns != int64(math.Round(r.SamplesUS[j]*1000)) {
				t.Errorf("%s: sample %d is %d ns citing %s; the capture holds %g us and hashes to %s", c.Name, j, s.Ns, s.CaptureSHA256, r.SamplesUS[j], digest)
				break
			}
		}
		n := r.Sampling
		if n.Entry == 0 || n.NonUser != 0 || r.Stalls.TotalSamples == 0 {
			t.Errorf("%s: sampler counts %+v, histogram total %d: not attributed", c.Name, n, r.Stalls.TotalSamples)
		}
		if i := slices.IndexFunc(c.Profiles, func(p kernelrank.Profile) bool { return p.Metric == kernelrank.NeedStalls }); i < 0 || c.Profiles[i].Value != float64(r.Stalls.TotalSamples) {
			t.Errorf("%s: no stall profile matching the capture's %d samples", c.Name, r.Stalls.TotalSamples)
		}
	}
	if ran != 8 {
		t.Errorf("%d candidates ran, want 8", ran)
	}
}
