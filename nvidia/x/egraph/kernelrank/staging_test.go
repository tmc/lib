package kernelrank_test

import (
	"errors"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

// A seg is one segment of a staging built by stagedCase: the steps it
// runs, its pool and the pool's SMs.
type seg struct {
	steps     []int
	pool, sms int
}

// saturating and flat are SYNTHETIC DRAM bandwidths for the GB10's 48
// SMs, in bytes per ns: no device was measured. Under saturating, two
// copies at once on 24 SMs each move 1.6 times what one moves on all 48;
// under flat, 0.9 times.
var (
	saturating = map[string]kernelrank.Fact{
		kernelrank.FactDRAMAlone + "24":   synthetic2(80),
		kernelrank.FactDRAMAlone + "48":   synthetic2(100),
		kernelrank.FactDRAMPair + "24+24": synthetic2(160),
	}
	flat = map[string]kernelrank.Fact{
		kernelrank.FactDRAMAlone + "24":   synthetic2(100),
		kernelrank.FactDRAMAlone + "48":   synthetic2(100),
		kernelrank.FactDRAMPair + "24+24": synthetic2(90),
	}
)

// stagedCase returns a decision on the GB10 with only the given
// bandwidth facts, a model admitting unverified facts, and two builders
// over a region of n steps, each a copy of 1e6 bytes, half read and half
// written, once. whole
// runs the steps one after another on the whole device, confined to all
// 48 SMs so that it is priced by the same kind of record as the stages;
// staged runs them under a staging of b microbatches.
func stagedCase(t *testing.T, n int, facts map[string]kernelrank.Fact) (kernelrank.Decision, *kernelrank.Model, func() kernelrank.Candidate, func(b int, segs ...seg) kernelrank.Candidate) {
	t.Helper()
	dev := gb10Device(t)
	all := make(map[string]kernelrank.Fact)
	for k, f := range dev.Facts {
		if !bandwidthFact(k) {
			all[k] = f
		}
	}
	for k, f := range facts {
		all[k] = f
	}
	dev.Facts = all
	d := kernelrank.Decision{Device: dev, Boundary: kernelrank.Boundary{Kind: kernelrank.DeviceSpan}}
	m := &kernelrank.Model{Product: dev.Product, AllowUnverified: true,
		Scalar:      kernelrank.Rate{NsPerUnit: 0.001, Basis: kernelrank.CorpusFit, Note: "invented"},
		LaunchFloor: kernelrank.Rate{NsPerUnit: 0, Basis: kernelrank.CorpusFit, Note: "invented"},
		Launch:      kernelrank.Rate{NsPerUnit: 0, Basis: kernelrank.CorpusFit, Note: "invented"}}
	zero := 0
	launch := func(i, count, sms int) kernelrank.Launch {
		w := kernelrank.Work{ReadBytes: 5e5, WriteBytes: 5e5, WorkingSetBytes: 1e6, Derivation: "invented"}
		return kernelrank.Launch{Kernel: fmt.Sprintf("step%d", i), Count: count, Grid: [3]uint32{48, 1, 1}, Block: [3]uint32{128, 1, 1},
			Registers: &zero, StaticShared: &zero, FrameBytes: &zero, Work: &w, SMs: sms}
	}
	total := kernelrank.Work{ReadBytes: int64(n) * 5e5, WriteBytes: int64(n) * 5e5, WorkingSetBytes: int64(n) * 1e6, Derivation: "invented"}
	whole := func() kernelrank.Candidate {
		c := kernelrank.Candidate{Name: "whole", Work: total}
		for i := range n {
			c.Launches = append(c.Launches, launch(i, 1, 48))
		}
		return c
	}
	staged := func(b int, segs ...seg) kernelrank.Candidate {
		c := kernelrank.Candidate{Name: fmt.Sprintf("staged x%d %v", b, segs), Work: total, Staging: &kernelrank.Staging{Microbatches: b}}
		c.Launches = make([]kernelrank.Launch, n)
		for j, s := range segs {
			for _, i := range s.steps {
				c.Launches[i] = launch(i, b, s.sms)
			}
			if j > 0 && s.pool != segs[j-1].pool {
				c.Launches[s.steps[0]].Follows = kernelrank.EventWait
			}
			c.Staging.Segments = append(c.Staging.Segments, kernelrank.Segment{Pool: s.pool, Launches: s.steps})
		}
		return c
	}
	return d, m, whole, staged
}

// TestStagedPrice prices stagings of copies step by step: step t runs
// segment i of microbatch t-i on each segment that has one, a lane per
// pool, each step 1/b of every segment's work. One copy of 1e6 bytes
// takes 10000 ns on all 48 SMs and, alone on 24, 12500 under saturating
// and 10000 under flat.
func TestStagedPrice(t *testing.T) {
	tests := []struct {
		name  string
		facts map[string]kernelrank.Fact
		n, b  int
		segs  []seg
		whole float64
		want  float64
		call  kernelrank.Call // whole against staged
	}{
		// Steps of 6250 ns: alone, at once (6250 ns of DRAM at 160
		// bytes per ns), alone.
		{"two segments x2, saturating", saturating, 2, 2, []seg{{[]int{0}, 0, 24}, {[]int{1}, 1, 24}}, 20000, 18750, kernelrank.PickSecond},
		// Five steps of 3125; the limit is 2e6 bytes at 160, 12500.
		{"two segments x4, saturating", saturating, 2, 4, []seg{{[]int{0}, 0, 24}, {[]int{1}, 1, 24}}, 20000, 15625, kernelrank.PickSecond},
		// 5000 alone, 1e6 bytes at 90 bytes per ns at once, 5000.
		{"two segments x2, flat", flat, 2, 2, []seg{{[]int{0}, 0, 24}, {[]int{1}, 1, 24}}, 20000, 10000 + 1e6/90, kernelrank.PickFirst},
		// One microbatch runs the segments one after another, each
		// priced by its alone record: no pair record is read.
		{"one microbatch, flat", flat, 2, 1, []seg{{[]int{0}, 0, 24}, {[]int{1}, 1, 24}}, 20000, 20000, kernelrank.Equal},
		// The first and last segments share pool 0. Four steps of 6250:
		// no step runs more than two pools.
		{"ends shared x2, saturating", saturating, 3, 2, []seg{{[]int{0}, 0, 24}, {[]int{1}, 1, 24}, {[]int{2}, 0, 24}}, 30000, 25000, kernelrank.PickSecond},
		// Five steps of 12500/3 ns, but step 3 runs segment 2 then
		// segment 0 on pool 0 (25000/3) beside segment 1 on pool 1:
		// the shared pool holds the staging to what two microbatches
		// gain.
		{"ends shared x3, saturating", saturating, 3, 3, []seg{{[]int{0}, 0, 24}, {[]int{1}, 1, 24}, {[]int{2}, 0, 24}}, 30000, 4*12500/3.0 + 25000/3.0, kernelrank.PickSecond},
		// Two steps in the first segment, one in the second: the
		// middle step waits for the longer lane, 12500 ns, and the
		// staging loses to the whole device.
		{"unbalanced segments x2, saturating", saturating, 3, 2, []seg{{[]int{0, 1}, 0, 24}, {[]int{2}, 1, 24}}, 30000, 12500 + 12500 + 6250, kernelrank.PickFirst},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			d, m, whole, staged := stagedCase(t, tt.n, tt.facts)
			w, s := whole(), staged(tt.b, tt.segs...)
			pw, err := m.Price(d, w)
			if err != nil || math.Abs(pw.Ns-tt.whole) > 1e-6 {
				t.Errorf("whole: %v, %v; want %g ns", pw, err, tt.whole)
			}
			ps, err := m.Price(d, s)
			if err != nil {
				t.Fatalf("staged: %v", err)
			}
			if math.Abs(ps.Ns-tt.want) > 1e-6 {
				t.Errorf("staged: %v, want %g ns", ps, tt.want)
			}
			if !strings.HasSuffix(ps.Class, "+staged") {
				t.Errorf("staged: class %q, want it marked staged", ps.Class)
			}
			if v := kernelrank.Predictor(m.Predict).Ranker(1e-9)(d, w, s); v.Call != tt.call {
				t.Errorf("whole against staged: %v ratio %g, want %v", v.Call, v.Ratio, tt.call)
			}
			if v := m.Rank(d, s, s); v.Class != "identical" {
				t.Errorf("staged against itself: class %q, want identical", v.Class)
			}
			if v := m.Rank(d, w, s); v.Class == "identical" {
				t.Errorf("whole against staged: class identical")
			}
		})
	}
}

// TestStagedDeclines checks that a staging is declined, by the name of
// the record it lacks, unless every step it runs maps to a loaded fact,
// and refused when it cannot run.
func TestStagedDeclines(t *testing.T) {
	two := []seg{{[]int{0}, 0, 24}, {[]int{1}, 1, 24}}
	tests := []struct {
		name   string
		facts  map[string]kernelrank.Fact
		n, b   int
		segs   []seg
		strict bool
		edit   func(*kernelrank.Decision, *kernelrank.Candidate)
		err    error
		reason string
	}{
		{name: "no pair record", facts: map[string]kernelrank.Fact{kernelrank.FactDRAMAlone + "24": synthetic2(80)}, n: 2, b: 2, segs: two,
			err: kernelrank.ErrUnknown, reason: "pools of 24 and 24 SMs run at once in staging step 2 of 3, and dram_bytes_per_ns_pair:24+24 of NVIDIA GB10 is not recorded"},
		{name: "no alone record", facts: map[string]kernelrank.Fact{kernelrank.FactDRAMPair + "24+24": synthetic2(160)}, n: 2, b: 2, segs: two,
			err: kernelrank.ErrUnknown, reason: "step0 is confined to 24 SMs, and dram_bytes_per_ns_alone:24 of NVIDIA GB10 is not recorded"},
		{name: "another split", facts: saturating, n: 2, b: 2, segs: []seg{{[]int{0}, 0, 24}, {[]int{1}, 1, 16}},
			err: kernelrank.ErrUnknown, reason: "dram_bytes_per_ns_alone:16"},
		{name: "synthetic under a strict model", facts: saturating, n: 2, b: 2, segs: two, strict: true,
			err: kernelrank.ErrUnknown, reason: "dram_bytes_per_ns_alone:24 of NVIDIA GB10 is unverified"},
		{name: "three pools at once", facts: map[string]kernelrank.Fact{kernelrank.FactDRAMAlone + "16": synthetic2(70), kernelrank.FactDRAMPair + "16+16": synthetic2(140)}, n: 3, b: 3, segs: []seg{{[]int{0}, 0, 16}, {[]int{1}, 1, 16}, {[]int{2}, 2, 16}},
			err: kernelrank.ErrUnknown, reason: "3 pools run at once in staging step 3 of 5, and a device records DRAM bandwidth only for pairs"},
		{name: "three segments, two microbatches", facts: map[string]kernelrank.Fact{kernelrank.FactDRAMAlone + "16": synthetic2(70), kernelrank.FactDRAMPair + "16+16": synthetic2(140)},
			n: 3, b: 2, segs: []seg{{[]int{0}, 0, 16}, {[]int{1}, 1, 16}, {[]int{2}, 2, 16}}},
		{name: "FLOPs beside DRAM", facts: saturating, n: 2, b: 2, segs: two,
			edit: func(_ *kernelrank.Decision, c *kernelrank.Candidate) {
				*c.Launches[1].Work = kernelrank.Work{ScalarFLOPs: 1e7, Derivation: "invented"}
			},
			err: kernelrank.ErrUnknown, reason: "pools of 24 and 24 SMs run at once in staging step 2 of 3, and dram_of_alone_beside_fma:24+24:dram-first of NVIDIA GB10 is not recorded"},
		{name: "bound by FLOPs", facts: saturating, n: 2, b: 2, segs: two,
			edit: func(_ *kernelrank.Decision, c *kernelrank.Candidate) { c.Launches[1].Work.ScalarFLOPs = 1e8 },
			err:  kernelrank.ErrUnknown, reason: "step1 is bound by its FLOPs (200000 ns against 12500 ns of DRAM traffic) in staging step 2 of 3"},
		{name: "L2 traffic beside DRAM", facts: saturating, n: 2, b: 2, segs: two,
			edit: func(_ *kernelrank.Decision, c *kernelrank.Candidate) {
				c.Launches[1].Work.ReadBytes, c.Launches[1].Work.WriteBytes = 2e6, 2e6
			},
			err: kernelrank.ErrUnknown, reason: "no record holds L2 traffic beside DRAM traffic"},
		// One microbatch runs no two pools at once: FLOPs are priced.
		{name: "FLOPs in one microbatch", facts: saturating, n: 2, b: 1, segs: two,
			edit: func(_ *kernelrank.Decision, c *kernelrank.Candidate) {
				*c.Launches[1].Work = kernelrank.Work{ScalarFLOPs: 1e7, Derivation: "invented"}
			}},
		{name: "kernel sum boundary", facts: saturating, n: 2, b: 2, segs: two,
			edit: func(d *kernelrank.Decision, _ *kernelrank.Candidate) { d.Boundary.Kind = kernelrank.KernelSum },
			err:  kernelrank.ErrUnknown, reason: "launches at once are priced over their span, first start to last end; a kernel_sum boundary is not that span"},
		{name: "kernel span boundary", facts: saturating, n: 2, b: 2, segs: two,
			edit: func(d *kernelrank.Decision, _ *kernelrank.Candidate) { d.Boundary.Kind = kernelrank.KernelSpan },
			err:  kernelrank.ErrUnknown, reason: "a kernel_span boundary is not that span"},
		{name: "wall boundary", facts: saturating, n: 2, b: 2, segs: two,
			edit: func(d *kernelrank.Decision, _ *kernelrank.Candidate) { d.Boundary.Kind = kernelrank.Wall }},
		{name: "gaps without an event wait record", facts: saturating, n: 2, b: 2, segs: two,
			edit: func(d *kernelrank.Decision, _ *kernelrank.Candidate) { d.Boundary.SubmitGaps = true },
			err:  kernelrank.ErrUnknown, reason: "no launch_ns:event_wait record for NVIDIA GB10"},
		{name: "count is not the microbatches", facts: saturating, n: 2, b: 2, segs: two,
			edit: func(_ *kernelrank.Decision, c *kernelrank.Candidate) { c.Launches[1].Count = 1 },
			err:  kernelrank.ErrUnknown, reason: "launch step1 runs 1 times, once for each of 2 microbatches"},
		{name: "no event wait", facts: saturating, n: 2, b: 2, segs: two,
			edit: func(_ *kernelrank.Decision, c *kernelrank.Candidate) { c.Launches[1].Follows = "" },
			err:  kernelrank.ErrUnknown, reason: "launch step1 starts segment 1 on another pool and follows by \"\", not event_wait"},
		{name: "staged and overlapping", facts: saturating, n: 2, b: 2, segs: two,
			edit: func(_ *kernelrank.Decision, c *kernelrank.Candidate) {
				c.Launches[0].Overlap, c.Launches[1].Overlap = "g", "g"
			},
			err: kernelrank.ErrUnknown, reason: "launch step0 is staged and overlaps others in \"g\""},
		{name: "a pool of two sizes", facts: saturating, n: 3, b: 2, segs: []seg{{[]int{0}, 0, 24}, {[]int{1}, 1, 24}, {[]int{2}, 0, 16}},
			err: kernelrank.ErrUnknown, reason: "pool 0 holds 24 SMs for one launch and 16 for step2"},
		{name: "pools larger than the device", facts: saturating, n: 2, b: 2, segs: []seg{{[]int{0}, 0, 24}, {[]int{1}, 1, 32}},
			err: kernelrank.ErrIllegal, reason: "a staging's pools hold 56 SMs in all, and NVIDIA GB10 has 48"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			d, m, whole, staged := stagedCase(t, tt.n, tt.facts)
			m.AllowUnverified = !tt.strict
			c := staged(tt.b, tt.segs...)
			if tt.edit != nil {
				tt.edit(&d, &c)
			}
			_, err := m.Predict(d, c)
			if tt.err == nil {
				if err != nil {
					t.Errorf("Predict: %v, want a price", err)
				}
				return
			}
			if !errors.Is(err, tt.err) || !strings.Contains(err.Error(), tt.reason) {
				t.Errorf("Predict: %v, want %v naming %q", err, tt.err, tt.reason)
			}
			want := kernelrank.Unknown
			if tt.err == kernelrank.ErrIllegal {
				want = kernelrank.Illegal
			}
			if v := kernelrank.Predictor(m.Predict).Ranker(0)(d, whole(), c); v.Call != want {
				t.Errorf("whole against staged: %v (%s), want %v", v.Call, v.Reason, want)
			}
		})
	}
}

// TestStagedEventWait checks that, at a boundary that includes the time
// the device idles between launches, every wait of a staged launch on
// another pool is priced at the device's record for that kind of
// boundary, as if the waits did not overlap.
func TestStagedEventWait(t *testing.T) {
	facts := map[string]kernelrank.Fact{kernelrank.FactLaunchNs + kernelrank.EventWait: synthetic2(1000)}
	for k, f := range saturating {
		facts[k] = f
	}
	d, m, _, staged := stagedCase(t, 2, facts)
	d.Boundary.SubmitGaps = true
	p, err := m.Price(d, staged(2, seg{[]int{0}, 0, 24}, seg{[]int{1}, 1, 24}))
	if err != nil {
		t.Fatal(err)
	}
	// Two waits, one per microbatch of the second segment.
	if want := 18750 + 2*1000.0; p.Ns != want || !strings.HasSuffix(p.Class, "+staged+gaps") {
		t.Errorf("%v, want %g ns, staged with gaps", p, want)
	}
}

// TestStagedGB10 prices a staging of two DRAM-bound copies on the GB10's
// own record against the two on all 48 SMs, one after the other. A pair
// on 24+24 moves 217.82 bytes per ns against 220.64 for one copy on all
// 48, so splitting them buys no bandwidth: with two or more microbatches
// the staging is slower, by at most 1.3%, and with one it runs the
// copies one after another on 24 SMs each, within 1% of the whole
// device. A split whose sides were measured in different runs, or that
// has no pair record, is declined.
func TestStagedGB10(t *testing.T) {
	d, m, cand := copies(t)
	whole := cand("", 48, 48)
	stage := func(b int, a, c int) kernelrank.Candidate {
		s := cand("", a, c)
		s.Name = fmt.Sprintf("staged x%d on %d+%d", b, a, c)
		s.Staging = &kernelrank.Staging{Microbatches: b, Segments: []kernelrank.Segment{{Pool: 0, Launches: []int{0}}, {Pool: 1, Launches: []int{1}}}}
		for i := range s.Launches {
			s.Launches[i].Count = b
		}
		s.Launches[1].Follows = kernelrank.EventWait
		return s
	}
	pw, err := m.Price(d, whole)
	if err != nil {
		t.Fatal(err)
	}
	for _, b := range []int{1, 2, 4, 8} {
		s := stage(b, 24, 24)
		ps, err := m.Price(d, s)
		if err != nil {
			t.Errorf("%s: %v", s.Name, err)
			continue
		}
		// Two steps alone on 24 SMs and b-1 bound by the pair's DRAM.
		want := (2*1e9/222.78 + float64(b-1)*2e9/217.82) / float64(b)
		if math.Abs(ps.Ns-want) > 1e-6*want {
			t.Errorf("%s: %v, want %g ns", s.Name, ps, want)
		}
		r := ps.Ns / pw.Ns
		switch {
		case b == 1 && !(r > 0.99 && r < 1):
			t.Errorf("%s: %g of the whole device, want within 1%% below", s.Name, r)
		case b > 1 && !(r > 1 && r < 220.64/217.82):
			t.Errorf("%s: %g of the whole device, want slower by at most %g", s.Name, r, 220.64/217.82)
		}
		if v := kernelrank.Predictor(m.Predict).Ranker(0.02)(d, whole, s); v.Call != kernelrank.Equal {
			t.Errorf("whole against %s within 2%%: %v ratio %g, want equal", s.Name, v.Call, v.Ratio)
		}
	}
	if v := kernelrank.Predictor(m.Predict).Ranker(0)(d, whole, stage(4, 24, 24)); v.Call != kernelrank.PickFirst {
		t.Errorf("whole against staged x4: %v ratio %g, want the whole device first", v.Call, v.Ratio)
	}
	for _, tt := range []struct {
		a, c   int
		reason string
	}{
		{8, 40, "dram_bytes_per_ns_alone:8 and dram_bytes_per_ns_alone:40 of NVIDIA GB10 come from different runs (cded67cf and 1a920c02)"},
		{16, 32, "dram_bytes_per_ns_alone:16 and dram_bytes_per_ns_alone:32 of NVIDIA GB10 come from different runs (cded67cf and 1a920c02)"},
		{8, 16, "dram_bytes_per_ns_pair:8+16 of NVIDIA GB10 is not recorded"},
	} {
		if _, err := m.Predict(d, stage(2, tt.a, tt.c)); !errors.Is(err, kernelrank.ErrUnknown) || !strings.Contains(err.Error(), tt.reason) {
			t.Errorf("staged on %d+%d: %v, want ErrUnknown naming %q", tt.a, tt.c, err, tt.reason)
		}
	}
}

// TestStagingValidate checks what a corpus record must say of a staging.
func TestStagingValidate(t *testing.T) {
	_, _, whole, staged := stagedCase(t, 3, nil)
	valid := func() kernelrank.Decision {
		a, b := whole(), staged(2, seg{[]int{0, 1}, 0, 24}, seg{[]int{2}, 1, 24})
		for _, c := range []*kernelrank.Candidate{&a, &b} {
			c.Split = kernelrank.HeldOut
			c.Samples = []kernelrank.Sample{{Ns: 1000, Marking: kernelrank.Synthetic}}
		}
		d := kernelrank.Decision{Schema: kernelrank.Schema, ID: "staging", Experiment: "staging", Workload: kernelrank.Workload{Label: "invented"},
			Device:     kernelrank.Device{Product: "NVIDIA GB10", Arch: "sm_121", Marking: kernelrank.Synthetic, Facts: saturating},
			Toolchain:  kernelrank.Toolchain{Compiler: "none", Marking: kernelrank.Synthetic},
			Boundary:   kernelrank.Boundary{Kind: kernelrank.DeviceSpan, Method: "invented", Marking: kernelrank.Synthetic},
			Provenance: kernelrank.Provenance{Custody: kernelrank.SyntheticStand, Source: "invented in this test", Date: "2026-11-13", Contention: "none: no device"},
			Candidates: []kernelrank.Candidate{a, b}}
		d.Provenance.Waived = d.Missing()
		return d
	}
	if err := valid().Validate(); err != nil {
		t.Fatal(err)
	}
	st := func(d *kernelrank.Decision) *kernelrank.Staging { return d.Candidates[1].Staging }
	tests := []struct {
		name   string
		edit   func(*kernelrank.Decision)
		reason string
	}{
		{"one segment", func(d *kernelrank.Decision) { st(d).Segments = st(d).Segments[:1] }, "staging of 1 segments and 2 microbatches"},
		{"no microbatches", func(d *kernelrank.Decision) { st(d).Microbatches = 0 }, "staging of 2 segments and 0 microbatches"},
		{"empty segment", func(d *kernelrank.Decision) { st(d).Segments[1].Launches = nil }, "staging segment 1 has no launches"},
		{"negative pool", func(d *kernelrank.Decision) { st(d).Segments[0].Pool = -1 }, "staging segment 0: pool -1"},
		{"no such launch", func(d *kernelrank.Decision) { st(d).Segments[1].Launches = []int{3} }, "staging segment 1: launch 3 of 3"},
		{"staged twice", func(d *kernelrank.Decision) { st(d).Segments[1].Launches = []int{1} }, "launch step1 is staged twice"},
		{"no SMs", func(d *kernelrank.Decision) { d.Candidates[1].Launches[2].SMs = 0 }, "launch step2 does not say which SMs its pool holds"},
		{"wrong count", func(d *kernelrank.Decision) { d.Candidates[1].Launches[0].Count = 1 }, "launch step0 runs 1 times, once for each of 2 microbatches"},
		{"event wait inside a segment", func(d *kernelrank.Decision) { d.Candidates[1].Launches[1].Follows = kernelrank.EventWait },
			"launch step1 follows by event_wait and does not start a segment on another pool"},
		{"no event wait", func(d *kernelrank.Decision) { d.Candidates[1].Launches[2].Follows = kernelrank.StreamQueued },
			"launch step2 starts segment 1 on another pool and follows by \"stream_queued\", not event_wait"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			d := valid()
			tt.edit(&d)
			if err := d.Validate(); err == nil || !strings.Contains(err.Error(), tt.reason) {
				t.Errorf("Validate: %v, want an error naming %q", err, tt.reason)
			}
		})
	}
}
