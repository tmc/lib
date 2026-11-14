package qualify

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

// copyDescriber is a SYNTHETIC describer: no kernel was compiled or
// measured. Every step of the plan is described as a copy reading and
// writing 5e8 bytes once over a working set of 1e9, larger than any L2,
// on 48 blocks of 1024 threads with no registers, shared memory or
// frame recorded as zero. A pool's SMs are its share in groups times
// smsPerGroup; an unstaged plan runs on a green context of whole SMs, or
// on the whole device when whole is 0.
func copyDescriber(smsPerGroup, whole int) Describer {
	return func(c StructuralBeamCandidate) (LaunchDescription, error) {
		var d LaunchDescription
		zero := 0
		for i := range c.Plan.Kernels {
			w := kernelrank.Work{ReadBytes: 5e8, WriteBytes: 5e8, WorkingSetBytes: 1e9, Access: kernelrank.Sweep, Derivation: "SYNTHETIC: invented for this test"}
			d.Launches = append(d.Launches, kernelrank.Launch{Kernel: fmt.Sprintf("step%d", i), Grid: [3]uint32{48, 1, 1}, Block: [3]uint32{1024, 1, 1},
				Registers: &zero, StaticShared: &zero, FrameBytes: &zero, Work: &w})
		}
		s := c.Staging
		if s.IsZero() {
			if whole > 0 {
				d.PoolSMs = []int{whole}
			}
			return d, nil
		}
		for i := range s.Pools() {
			d.PoolSMs = append(d.PoolSMs, s.Segments[i].Groups*smsPerGroup)
		}
		return d, nil
	}
}

func TestKernelrankCandidate(t *testing.T) {
	base := StructuralBeamCandidate{Name: "sp", Plan: stagingPlan()}
	seg := func(groups int, steps ...int) cudalower.Segment {
		return cudalower.Segment{Steps: steps, Groups: groups}
	}
	tests := []struct {
		name    string
		staging cudalower.Staging
		count   []int
		sms     []int
		follows []string
		pools   []int
	}{
		{"unstaged", cudalower.Staging{}, []int{1, 1, 1, 1}, []int{48, 48, 48, 48}, []string{"", "", "", ""}, nil},
		{"two segments", cudalower.Staging{Segments: []cudalower.Segment{seg(1, 0, 1), seg(3, 2, 3)}, Microbatches: 2},
			[]int{2, 2, 2, 2}, []int{8, 8, 24, 24}, []string{"", "", kernelrank.EventWait, ""}, []int{0, 1}},
		{"ends shared", cudalower.Staging{Segments: []cudalower.Segment{seg(1, 0), seg(2, 1, 2), seg(1, 3)}, Microbatches: 4, ShareEnds: true},
			[]int{4, 4, 4, 4}, []int{8, 16, 16, 8}, []string{"", kernelrank.EventWait, "", kernelrank.EventWait}, []int{0, 1, 0}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := base
			c.Staging = tt.staging
			kc, err := KernelrankCandidate(c, copyDescriber(8, 48))
			if err != nil {
				t.Fatal(err)
			}
			for i, l := range kc.Launches {
				if l.Count != tt.count[i] || l.SMs != tt.sms[i] || l.Follows != tt.follows[i] {
					t.Errorf("launch %d: count %d SMs %d follows %q, want %d, %d, %q", i, l.Count, l.SMs, l.Follows, tt.count[i], tt.sms[i], tt.follows[i])
				}
			}
			if kc.Work.ReadBytes != 4*5e8 || kc.Work.WorkingSetBytes != 4*1e9 || kc.Work.Access != kernelrank.Sweep {
				t.Errorf("work %+v, want the launches' sum", kc.Work)
			}
			if tt.pools == nil {
				if kc.Staging != nil {
					t.Errorf("unstaged plan converted with staging %+v", kc.Staging)
				}
				return
			}
			if kc.Staging == nil || kc.Staging.Microbatches != tt.staging.Microbatches || len(kc.Staging.Segments) != len(tt.pools) {
				t.Fatalf("staging %+v, want %d segments of %d microbatches", kc.Staging, len(tt.pools), tt.staging.Microbatches)
			}
			for i, s := range kc.Staging.Segments {
				if s.Pool != tt.pools[i] || fmt.Sprint(s.Launches) != fmt.Sprint(tt.staging.Segments[i].Steps) {
					t.Errorf("segment %d: %+v, want pool %d and steps %v", i, s, tt.pools[i], tt.staging.Segments[i].Steps)
				}
			}
			// The converted record is one kernelrank accepts.
			d := kernelrank.Decision{Schema: kernelrank.Schema, ID: "staging", Experiment: "staging", Workload: kernelrank.Workload{Label: "invented"},
				Device:     kernelrank.Device{Product: "NVIDIA GB10", Arch: "sm_121", Marking: kernelrank.Synthetic},
				Toolchain:  kernelrank.Toolchain{Compiler: "none", Marking: kernelrank.Synthetic},
				Boundary:   kernelrank.Boundary{Kind: kernelrank.DeviceSpan, Method: "invented", Marking: kernelrank.Synthetic},
				Provenance: kernelrank.Provenance{Custody: kernelrank.SyntheticStand, Source: "invented in this test", Date: "2026-11-13", Contention: "none: no device"}}
			whole, err := KernelrankCandidate(base, copyDescriber(8, 48))
			if err != nil {
				t.Fatal(err)
			}
			kc.Name = "staged"
			for _, c := range []*kernelrank.Candidate{&kc, &whole} {
				c.Split, c.Samples = kernelrank.HeldOut, []kernelrank.Sample{{Ns: 1000, Marking: kernelrank.Synthetic}}
			}
			d.Candidates = []kernelrank.Candidate{whole, kc}
			d.Provenance.Waived = d.Missing()
			if err := d.Validate(); err != nil {
				t.Errorf("Validate: %v", err)
			}
		})
	}
}

// TestKernelrankCandidateDeclines checks that a description missing what
// a kernelrank candidate needs is refused by name, never filled in.
func TestKernelrankCandidateDeclines(t *testing.T) {
	c := StructuralBeamCandidate{Name: "sp", Plan: stagingPlan(),
		Staging: cudalower.Staging{Segments: []cudalower.Segment{{Steps: []int{0, 1}, Groups: 1}, {Steps: []int{2, 3}, Groups: 3}}, Microbatches: 2}}
	edit := func(f func(*LaunchDescription)) Describer {
		return func(c StructuralBeamCandidate) (LaunchDescription, error) {
			d, err := copyDescriber(8, 0)(c)
			f(&d)
			return d, err
		}
	}
	tests := []struct {
		name     string
		describe Describer
		reason   string
	}{
		{"no describer", nil, "no describer"},
		{"one launch short", edit(func(d *LaunchDescription) { d.Launches = d.Launches[:3] }), "3 launches described for 4 kernels"},
		{"no pools", edit(func(d *LaunchDescription) { d.PoolSMs = nil }), "SMs of 0 pools described for a staging of 2"},
		{"a pool of no SMs", edit(func(d *LaunchDescription) { d.PoolSMs[1] = 0 }), "pool 1: 0 SMs"},
		{"no kernel name", edit(func(d *LaunchDescription) { d.Launches[2].Kernel = "" }), "launch 2: no kernel name"},
		{"no grid", edit(func(d *LaunchDescription) { d.Launches[1].Grid = [3]uint32{} }), "launch step1: grid [0 0 0]"},
		{"no block", edit(func(d *LaunchDescription) { d.Launches[1].Block[2] = 0 }), "launch step1: grid [48 1 1] block [1024 1 0]"},
		{"no registers", edit(func(d *LaunchDescription) { d.Launches[0].Registers = nil }), "launch step0: compiled resources"},
		{"no frame", edit(func(d *LaunchDescription) { d.Launches[3].FrameBytes = nil }), "launch step3: compiled resources"},
		{"no work", edit(func(d *LaunchDescription) { d.Launches[3].Work = nil }), "launch step3: work and its derivation"},
		{"no derivation", edit(func(d *LaunchDescription) { d.Launches[3].Work.Derivation = "" }), "launch step3: work and its derivation"},
		{"count set", edit(func(d *LaunchDescription) { d.Launches[0].Count = 2 }), "count, SMs and overlap are the conversion's to set"},
		{"SMs set", edit(func(d *LaunchDescription) { d.Launches[0].SMs = 8 }), "count, SMs and overlap are the conversion's to set"},
		{"overlap set", edit(func(d *LaunchDescription) { d.Launches[0].Overlap = "g" }), "count, SMs and overlap are the conversion's to set"},
		{"another boundary on the wait", edit(func(d *LaunchDescription) { d.Launches[2].Follows = kernelrank.StreamQueued }),
			"launch step2: follows by \"stream_queued\"; it waits on another pool, by event_wait"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := KernelrankCandidate(c, tt.describe)
			if !errors.Is(err, ErrNotDescribed) || !strings.Contains(err.Error(), tt.reason) {
				t.Errorf("KernelrankCandidate: %v, want ErrNotDescribed naming %q", err, tt.reason)
			}
		})
	}
	unstaged := c
	unstaged.Staging = cudalower.Staging{}
	if _, err := KernelrankCandidate(unstaged, edit(func(d *LaunchDescription) { d.PoolSMs = []int{24, 24} })); !errors.Is(err, ErrNotDescribed) || !strings.Contains(err.Error(), "SMs of 2 pools described for an unstaged plan") {
		t.Errorf("unstaged plan on two pools: %v, want ErrNotDescribed", err)
	}
	failing := func(StructuralBeamCandidate) (LaunchDescription, error) {
		return LaunchDescription{}, errors.New("not compiled")
	}
	if _, err := KernelrankCandidate(c, failing); err == nil || !strings.Contains(err.Error(), "describe: not compiled") {
		t.Errorf("failing describer: %v", err)
	}
}

// gb10Device reads the GB10's kernelrank device record.
func gb10Device(t *testing.T) kernelrank.Device {
	t.Helper()
	b, err := os.ReadFile("../kernelrank/testdata/gb10-device.json")
	if err != nil {
		t.Fatal(err)
	}
	var dev kernelrank.Device
	if err := json.Unmarshal(b, &dev); err != nil {
		t.Fatal(err)
	}
	return dev
}

// mlpBeam returns a two-step plan unstaged and staged over both steps in
// every way space allows.
func mlpBeam(t *testing.T, space cudalower.StagingSpace) []StructuralBeamCandidate {
	t.Helper()
	gemm := func(name string) cudalower.SkinnyGEMM {
		return cudalower.SkinnyGEMM{Name: name, N: 256, K: 256, MaxM: 8, Weight: cudalower.WeightBF16, Out: cudalower.BF16}
	}
	up, down := gemm("up"), gemm("down")
	plan := &cudalower.Plan{
		Name: "mlp",
		Inputs: []cudalower.Tensor{
			{Name: "x", DType: cudalower.BF16, Shape: []int{8, 256}},
			{Name: "w_up", DType: cudalower.BF16, Shape: []int{256, 256}},
			{Name: "w_down", DType: cudalower.BF16, Shape: []int{256, 256}},
		},
		Temps:  []cudalower.Tensor{{Name: "h", DType: cudalower.BF16, Shape: []int{8, 256}}},
		Output: cudalower.Tensor{Name: "y", DType: cudalower.BF16, Shape: []int{8, 256}},
		Kernels: []cudalower.PlanKernel{
			{GEMM: &up, M: 8, Args: []string{"x", "w_up", "h"}},
			{GEMM: &down, M: 8, Args: []string{"h", "w_down", "y"}},
		},
	}
	base := StructuralBeamCandidate{Name: "mlp", Plan: plan}
	base.PlanSignature = ComputePlanSignature(plan, nil)
	staged, err := StagedCandidates(base, 0, 2, space)
	if err != nil {
		t.Fatal(err)
	}
	return append([]StructuralBeamCandidate{base}, staged...)
}

// TestRankStructuralBeamPriced ranks a plan and its staging over two
// pools of 24 SMs by one kernelrank model, on SYNTHETIC bandwidths: with
// a pair record 1.6 times the whole device's rate the staging ranks
// first, with one 0.9 times it ranks last.
func TestRankStructuralBeamPriced(t *testing.T) {
	synthetic := func(v float64) kernelrank.Fact {
		return kernelrank.Fact{Value: v, Basis: kernelrank.Unverified, Note: "SYNTHETIC: invented for this test; no device was measured"}
	}
	tests := []struct {
		name         string
		alone, pair  float64 // bytes per ns on 24 SMs and on 24+24
		first        string
		whole, stage float64
	}{
		// Whole: 2e9 bytes at 100. Staged x2: two steps alone, 5e8
		// bytes at 80 each, and one of 1e9 at 160.
		{"saturating", 80, 160, "mlp_staged1", 2e9 / 100, 1e9/80 + 1e9/160},
		{"flat", 100, 90, "mlp", 2e9 / 100, 1e9/100 + 1e9/90},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dev := gb10Device(t)
			dev.Facts = map[string]kernelrank.Fact{
				kernelrank.FactDRAMAlone + "24":   synthetic(tt.alone),
				kernelrank.FactDRAMAlone + "48":   synthetic(100),
				kernelrank.FactDRAMPair + "24+24": synthetic(tt.pair),
			}
			m := &kernelrank.Model{Product: dev.Product, AllowUnverified: true,
				LaunchFloor: kernelrank.Rate{NsPerUnit: 0, Basis: kernelrank.CorpusFit, Note: "invented"}}
			p := KernelrankPricing{Decision: kernelrank.Decision{Device: dev, Boundary: kernelrank.Boundary{Kind: kernelrank.DeviceSpan}},
				Predict: m.Predict, Describe: copyDescriber(24, 48)}
			beam := mlpBeam(t, cudalower.StagingSpace{Groups: 2, MaxSegments: 2, Microbatches: []int{2}, Limit: 10})
			ranked, declined := RankStructuralBeamPriced(beam, p)
			if len(declined) != 0 || len(ranked) != 2 {
				t.Fatalf("ranked %d, declined %v; want both ranked", len(ranked), declined)
			}
			if ranked[0].Name != tt.first {
				t.Errorf("ranked %s first, want %s", ranked[0].Name, tt.first)
			}
			for _, c := range ranked {
				want := tt.whole
				if !c.Staging.IsZero() {
					want = tt.stage
				}
				if math.Abs(c.EstimatedNs-want) > 1e-6*want {
					t.Errorf("%s: %g ns, want %g", c.Name, c.EstimatedNs, want)
				}
			}
			// The same beam without a describer is declined whole,
			// by name.
			p.Describe = nil
			if ranked, declined := RankStructuralBeamPriced(beam, p); len(ranked) != 0 || len(declined) != 2 || !strings.Contains(declined[0].Reason(), ErrNotDescribed.Error()) {
				t.Errorf("no describer: ranked %d, declined %v; want both declined, not described", len(ranked), declined)
			}
		})
	}
}

// TestRankStructuralBeamPricedGB10 ranks a plan of two DRAM-bound steps
// and every staging of it over two pools of whole 8-SM units of the
// GB10's 48 SMs, the units of the bwprobe owned-slice record, on that
// record alone. Only 24+24 has an alone record for both pools and a pair
// record: it ranks, 0.2% to 1.0% slower than the whole device at 2 to 8
// microbatches. 8+40 and 16+32 are declined for want of alone records at
// 40 and 32 SMs, and every other split by the record it lacks.
func TestRankStructuralBeamPricedGB10(t *testing.T) {
	dev := gb10Device(t)
	m := &kernelrank.Model{Product: dev.Product,
		LaunchFloor: kernelrank.Rate{NsPerUnit: 0, Basis: kernelrank.CorpusFit, Note: "invented; the candidates are compared launch alike"}}
	p := KernelrankPricing{Decision: kernelrank.Decision{Device: dev, Boundary: kernelrank.Boundary{Kind: kernelrank.DeviceSpan}},
		Predict: m.Predict, Describe: copyDescriber(8, 48)}
	beam := mlpBeam(t, cudalower.StagingSpace{Groups: 6, MaxSegments: 2, Microbatches: []int{2, 4, 8}, Limit: 100})
	ranked, declined := RankStructuralBeamPriced(beam, p)
	if len(ranked)+len(declined) != len(beam) || len(ranked) != 4 {
		t.Fatalf("ranked %d and declined %d of %d, want the whole device and 24+24 at 3 microbatch counts ranked", len(ranked), len(declined), len(beam))
	}
	if ranked[0].Name != "mlp" || !ranked[0].Staging.IsZero() {
		t.Errorf("ranked %s (%v) first, want the whole device", ranked[0].Name, ranked[0].Staging)
	}
	whole := ranked[0].EstimatedNs
	if want := 2e9 / 220.64; math.Abs(whole-want) > 1e-6*want {
		t.Errorf("whole device: %g ns, want %g at dram_bytes_per_ns_alone:48", whole, want)
	}
	for _, c := range ranked[1:] {
		s := c.Staging
		if s.Segments[0].Groups != 3 || s.Segments[1].Groups != 3 {
			t.Errorf("%s (%v) ranked; only 24+24 has records", c.Name, s)
			continue
		}
		b := float64(s.Microbatches)
		want := (2*1e9/222.78 + (b-1)*2e9/217.82) / b
		if math.Abs(c.EstimatedNs-want) > 1e-6*want {
			t.Errorf("%s (%v): %g ns, want %g", c.Name, s, c.EstimatedNs, want)
		}
		if r := c.EstimatedNs / whole; !(r > 1.001 && r < 1.011) {
			t.Errorf("%s (%v): %g of the whole device, want 0.1%% to 1.1%% slower", c.Name, s, r)
		}
	}
	for _, r := range declined {
		a, b := r.Candidate.Staging.Segments[0].Groups*8, r.Candidate.Staging.Segments[1].Groups*8
		reason := r.Reason()
		var want string
		switch {
		case a == 40 || b == 40:
			want = "dram_bytes_per_ns_alone:40 of NVIDIA GB10 is not recorded"
		case a == 32 || b == 32:
			want = "dram_bytes_per_ns_alone:32 of NVIDIA GB10 is not recorded"
		default:
			want = fmt.Sprintf("dram_bytes_per_ns_pair:%d+%d of NVIDIA GB10 is not recorded", min(a, b), max(a, b))
		}
		if !strings.Contains(reason, want) || !strings.Contains(reason, "no record") {
			t.Errorf("%s (%d+%d): declined %q, want it naming %s", r.Candidate.Name, a, b, reason, want)
		}
	}
}
