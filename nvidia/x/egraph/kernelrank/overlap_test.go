package kernelrank_test

import (
	"errors"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

// synthetic2 is a DRAM bandwidth for two launches at once, in bytes
// per ns. It is
// SYNTHETIC: no device was measured. It exists to exercise the pricing
// until a probe records the fact, and is marked unverified so that a
// model that admits only device records declines it.
func synthetic2(bytesPerNs float64) kernelrank.Fact {
	return kernelrank.Fact{Value: bytesPerNs, Basis: kernelrank.Unverified,
		Note: "SYNTHETIC: invented for this test; no device was measured"}
}

// overlapCase returns a decision on dev with the given facts added, a
// model whose DRAM rate is 100 bytes per ns, and a function building a
// candidate of two launches of 24 blocks that each read 1e6 bytes once.
// sms and overlap set each launch's confinement and group.
func overlapCase(t *testing.T, facts map[string]kernelrank.Fact) (kernelrank.Decision, *kernelrank.Model, func(sms int, overlap string) kernelrank.Candidate) {
	t.Helper()
	dev := gb10Device(t)
	all := make(map[string]kernelrank.Fact)
	for k, f := range dev.Facts {
		all[k] = f
	}
	for k, f := range facts {
		all[k] = f
	}
	dev.Facts = all
	d := kernelrank.Decision{Device: dev, Boundary: kernelrank.Boundary{Kind: kernelrank.DeviceSpan}}
	m := &kernelrank.Model{Product: dev.Product, AllowUnverified: true,
		DRAM:        kernelrank.Rate{NsPerUnit: 0.01, Basis: kernelrank.CorpusFit, Note: "invented"},
		LaunchFloor: kernelrank.Rate{NsPerUnit: 0, Basis: kernelrank.CorpusFit, Note: "invented"}}
	zero := 0
	cand := func(sms int, overlap string) kernelrank.Candidate {
		var c kernelrank.Candidate
		for _, k := range []string{"stage0", "stage1"} {
			w := kernelrank.Work{ReadBytes: 1e6, WorkingSetBytes: 1e6, Derivation: "invented"}
			c.Launches = append(c.Launches, kernelrank.Launch{Kernel: k, Count: 1, Grid: [3]uint32{24, 1, 1}, Block: [3]uint32{128, 1, 1},
				Registers: &zero, StaticShared: &zero, FrameBytes: &zero, Work: &w, SMs: sms, Overlap: overlap})
			c.Work.ReadBytes += w.ReadBytes
			c.Work.WorkingSetBytes += w.WorkingSetBytes
		}
		c.Name, c.Work.Derivation = "pair "+overlap, "invented"
		return c
	}
	return d, m, cand
}

// TestOverlapPrice checks the price of two launches that run at once on
// disjoint halves of the GB10's 48 SMs. Alone, each reaches 24 SMs and
// takes 1e6 bytes / (100 bytes/ns * 24/48) = 20000 ns, so in sequence
// the pair takes 40000. At once the pair takes as long as the slower
// launch or as its 2e6 bytes take at the device's bandwidth for two
// launches, whichever is longer.
func TestOverlapPrice(t *testing.T) {
	tests := []struct {
		name  string
		facts map[string]kernelrank.Fact
		sms   int
		group string
		want  float64
	}{
		{"in sequence", nil, 0, "", 40000},
		{"in sequence, each confined", nil, 24, "", 40000},
		{"at once, launches bound", map[string]kernelrank.Fact{kernelrank.FactDRAMPair + "24+24": synthetic2(200)}, 24, "stages", 20000},
		{"at once, DRAM bound", map[string]kernelrank.Fact{kernelrank.FactDRAMPair + "24+24": synthetic2(80)}, 24, "stages", 25000},
		{"at once on 12 SMs each", map[string]kernelrank.Fact{kernelrank.FactDRAMPair + "12+12": synthetic2(200)}, 12, "stages", 40000},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			d, m, cand := overlapCase(t, tt.facts)
			p, err := m.Price(d, cand(tt.sms, tt.group))
			if err != nil {
				t.Fatal(err)
			}
			if p.Ns != tt.want {
				t.Errorf("%v, want %g ns", p, tt.want)
			}
			if got := strings.Contains(p.Class, "+overlap"); got != (tt.group != "") {
				t.Errorf("class %q: overlap marked %v, want %v", p.Class, got, tt.group != "")
			}
		})
	}

	// The predictor prefers the overlapped pair when the device's
	// record leaves room for it.
	d, m, cand := overlapCase(t, map[string]kernelrank.Fact{kernelrank.FactDRAMPair + "24+24": synthetic2(200)})
	if v := kernelrank.Predictor(m.Predict).Ranker(0.05)(d, cand(0, ""), cand(24, "stages")); v.Call != kernelrank.PickSecond || v.Ratio != 2 {
		t.Errorf("sequence against overlap: %v ratio %g, want pick second at 2", v.Call, v.Ratio)
	}
	// The same overlap twice is identical; overlap and sequence are not
	// the same work.
	if v := m.Rank(d, cand(24, "stages"), cand(24, "stages")); v.Class != "identical" {
		t.Errorf("overlap against itself: class %q, want identical", v.Class)
	}
	if v := m.Rank(d, cand(24, ""), cand(24, "stages")); v.Class == "identical" {
		t.Errorf("sequence against overlap on the same SMs: class identical")
	}
}

// TestOverlapDeclines checks that an overlap is declined, by the name of
// the fact it lacks, when the device has no usable bandwidth record for
// the pair's split of SMs, and refused when it cannot run.
func TestOverlapDeclines(t *testing.T) {
	tests := []struct {
		name   string
		facts  map[string]kernelrank.Fact
		strict bool
		edit   func(*kernelrank.Candidate)
		err    error
		reason string
	}{
		// The GB10's record holds no bandwidth against concurrency.
		{name: "no record", err: kernelrank.ErrUnknown, reason: "dram_bytes_per_ns_pair:24+24 of NVIDIA GB10 is not recorded"},
		{name: "another split only", facts: map[string]kernelrank.Fact{kernelrank.FactDRAMPair + "12+36": synthetic2(200)},
			err: kernelrank.ErrUnknown, reason: "dram_bytes_per_ns_pair:24+24"},
		{name: "split named either way", facts: map[string]kernelrank.Fact{kernelrank.FactDRAMPair + "12+24": synthetic2(200)},
			edit: func(c *kernelrank.Candidate) { c.Launches[0].SMs = 24; c.Launches[1].SMs = 12 }},
		{name: "three at once", facts: map[string]kernelrank.Fact{kernelrank.FactDRAMPair + "24+24": synthetic2(200)},
			edit: func(c *kernelrank.Candidate) {
				for i := range c.Launches {
					c.Launches[i].SMs = 16
				}
				w := *c.Launches[0].Work
				c.Launches = append(c.Launches, c.Launches[0])
				c.Launches[2].Kernel, c.Launches[2].Work = "stage2", &w
			}, err: kernelrank.ErrUnknown, reason: "only for pairs"},
		{name: "synthetic under a strict model", facts: map[string]kernelrank.Fact{kernelrank.FactDRAMPair + "24+24": synthetic2(200)}, strict: true,
			err: kernelrank.ErrUnknown, reason: "dram_bytes_per_ns_pair:24+24 of NVIDIA GB10 is unverified"},
		{name: "work for the candidate only", facts: map[string]kernelrank.Fact{kernelrank.FactDRAMPair + "24+24": synthetic2(200)},
			edit: func(c *kernelrank.Candidate) {
				for i := range c.Launches {
					c.Launches[i].Work = nil
				}
			}, err: kernelrank.ErrUnknown, reason: "record their own work"},
		{name: "one launch in a group", facts: map[string]kernelrank.Fact{kernelrank.FactDRAMPair + "24+24": synthetic2(200)},
			edit: func(c *kernelrank.Candidate) { c.Launches[1].Overlap = "other" }, err: kernelrank.ErrUnknown, reason: "has one launch"},
		{name: "no SMs stated", facts: map[string]kernelrank.Fact{kernelrank.FactDRAMPair + "24+24": synthetic2(200)},
			edit: func(c *kernelrank.Candidate) { c.Launches[1].SMs = 0 }, err: kernelrank.ErrUnknown, reason: "which SMs"},
		{name: "different counts", facts: map[string]kernelrank.Fact{kernelrank.FactDRAMPair + "24+24": synthetic2(200)},
			edit: func(c *kernelrank.Candidate) { c.Launches[1].Count = 2 }, err: kernelrank.ErrUnknown, reason: "run 1 and 2 times"},
		{name: "SMs not disjoint", facts: map[string]kernelrank.Fact{kernelrank.FactDRAMPair + "24+24": synthetic2(200)},
			edit: func(c *kernelrank.Candidate) { c.Launches[1].SMs = 25 }, err: kernelrank.ErrIllegal, reason: "49 SMs in all"},
		{name: "more SMs than the device", edit: func(c *kernelrank.Candidate) {
			c.Launches[0].SMs = 49
			c.Launches[0].Overlap, c.Launches[1].Overlap = "", ""
		},
			err: kernelrank.ErrIllegal, reason: "confined to 49 SMs of 48"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			d, m, cand := overlapCase(t, tt.facts)
			m.AllowUnverified = !tt.strict
			c := cand(24, "stages")
			if tt.edit != nil {
				tt.edit(&c)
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
			if v := m.Rank(d, cand(24, ""), c); v.Call != want {
				t.Errorf("Rank: %v (%s), want %v", v.Call, v.Reason, want)
			}
		})
	}
}

// TestOverlapValidate checks what a corpus record must say of an overlap
// and of the bandwidth fact it is priced by.
func TestOverlapValidate(t *testing.T) {
	_, _, cand := overlapCase(t, nil)
	valid := func() kernelrank.Decision {
		a, b := cand(0, ""), cand(24, "stages")
		a.Name, b.Name = "sequence", "overlap"
		for _, c := range []*kernelrank.Candidate{&a, &b} {
			c.Split = kernelrank.HeldOut
			c.Samples = []kernelrank.Sample{{Ns: 1000, Marking: kernelrank.Synthetic}}
		}
		d := kernelrank.Decision{Schema: kernelrank.Schema, ID: "overlap", Experiment: "overlap", Workload: kernelrank.Workload{Label: "invented"},
			Device: kernelrank.Device{Product: "NVIDIA GB10", Arch: "sm_121", Marking: kernelrank.Synthetic,
				Facts: map[string]kernelrank.Fact{kernelrank.FactDRAMPair + "24+24": synthetic2(200)}},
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
	tests := []struct {
		name   string
		edit   func(*kernelrank.Decision)
		reason string
	}{
		{"count zero", func(d *kernelrank.Decision) { d.Device.Facts[kernelrank.FactDRAMPair+"0+24"] = synthetic2(1) }, "two positive SM counts"},
		{"one count", func(d *kernelrank.Decision) { d.Device.Facts[kernelrank.FactDRAMPair+"24"] = synthetic2(1) }, "two positive SM counts"},
		{"count not a number", func(d *kernelrank.Decision) { d.Device.Facts[kernelrank.FactDRAMPair+"12+two"] = synthetic2(1) }, "two positive SM counts"},
		{"count with a leading zero", func(d *kernelrank.Decision) { d.Device.Facts[kernelrank.FactDRAMPair+"12+024"] = synthetic2(1) }, "two positive SM counts"},
		{"larger first", func(d *kernelrank.Decision) { d.Device.Facts[kernelrank.FactDRAMPair+"36+12"] = synthetic2(1) }, "smaller first"},
		{"no bandwidth", func(d *kernelrank.Decision) { d.Device.Facts[kernelrank.FactDRAMPair+"24+24"] = synthetic2(0) }, "must be positive"},
		{"one launch in a group", func(d *kernelrank.Decision) { d.Candidates[1].Launches[1].Overlap = "" }, "has one launch"},
		{"no SMs stated", func(d *kernelrank.Decision) { d.Candidates[1].Launches[0].SMs = 0 }, "which SMs"},
		{"negative SMs", func(d *kernelrank.Decision) { d.Candidates[0].Launches[0].SMs = -1 }, "-1 SMs"},
		{"different counts", func(d *kernelrank.Decision) { d.Candidates[1].Launches[0].Count = 3 }, "run 3 and 1 times"},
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
