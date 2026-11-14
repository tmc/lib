package kernelrank_test

import (
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

// beside returns SYNTHETIC records of a DRAM-bound launch on d SMs
// beside FMAs on f others: the share of its alone rate each side keeps.
// order is "" for unequal counts, else "dram-first" or "fma-first".
func beside(d, f, order string, dram, fma float64) map[string]kernelrank.Fact {
	suffix := ""
	if order != "" {
		suffix = ":" + order
	}
	return map[string]kernelrank.Fact{
		kernelrank.FactDRAMBesideFMA + d + "+" + f + suffix: synthetic2(dram),
		kernelrank.FactFMABesideDRAM + f + "+" + d + suffix: synthetic2(fma),
	}
}

// merge returns the union of ms, later entries winning.
func merge(ms ...map[string]kernelrank.Fact) map[string]kernelrank.Fact {
	all := make(map[string]kernelrank.Fact)
	for _, m := range ms {
		for k, f := range m {
			all[k] = f
		}
	}
	return all
}

// TestBesidePrice prices a copy beside FMAs in one overlap group. Alone
// on 24 of the GB10's 48 SMs, the copy's 1e6 bytes take 20000 ns at 50
// bytes per ns and the FMAs' 1e7 FLOPs 20000 ns, so in sequence the two
// take 40000. At once they take as long as the slower side at the share
// of its alone rate the device kept for it beside the other, which can
// make the overlap faster or slower than the sequence. Every record is
// SYNTHETIC.
func TestBesidePrice(t *testing.T) {
	fma := func(c *kernelrank.Candidate, i int) {
		*c.Launches[i].Work = kernelrank.Work{ScalarFLOPs: 1e7, Derivation: "invented"}
	}
	tests := []struct {
		name     string
		facts    map[string]kernelrank.Fact
		fmaFirst bool // the FMAs are the group's first launch
		want     float64
		call     kernelrank.Call // sequence against overlap
	}{
		{"both unaffected", beside("24", "24", "dram-first", 1, 1), false, 20000, kernelrank.PickSecond},
		{"FMAs slowed", beside("24", "24", "dram-first", 1, 0.8), false, 25000, kernelrank.PickSecond},
		{"copy slowed to a quarter", beside("24", "24", "dram-first", 0.25, 1), false, 80000, kernelrank.PickFirst},
		// An equal split takes the record of its own order.
		{"order: copy first", merge(beside("24", "24", "dram-first", 1, 1), beside("24", "24", "fma-first", 0.4, 1)), false, 20000, kernelrank.PickSecond},
		{"order: FMAs first", merge(beside("24", "24", "dram-first", 1, 1), beside("24", "24", "fma-first", 0.4, 1)), true, 50000, kernelrank.PickFirst},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			d, m, cand := overlapCase(t, tt.facts)
			i := 1
			if tt.fmaFirst {
				i = 0
			}
			seq, at := cand(0, ""), cand(24, "stages")
			fma(&seq, i)
			fma(&at, i)
			ps, err := m.Price(d, seq)
			if err != nil || ps.Ns != 40000 {
				t.Errorf("sequence: %v, %v; want 40000 ns", ps, err)
			}
			p, err := m.Price(d, at)
			if err != nil {
				t.Fatal(err)
			}
			if math.Abs(p.Ns-tt.want) > 1e-6 {
				t.Errorf("overlap: %v, want %g ns", p, tt.want)
			}
			if v := kernelrank.Predictor(m.Predict).Ranker(1e-9)(d, seq, at); v.Call != tt.call {
				t.Errorf("sequence against overlap: %v ratio %g, want %v", v.Call, v.Ratio, tt.call)
			}
		})
	}
}

// TestBesideDeclines checks that work beside DRAM traffic other than a
// DRAM-bound launch or FMAs that move no bytes is declined by name, and
// a split or order with no record of its own.
func TestBesideDeclines(t *testing.T) {
	ok := beside("24", "24", "dram-first", 1, 1)
	tests := []struct {
		name   string
		facts  map[string]kernelrank.Fact
		strict bool
		work   kernelrank.Work // stage1's
		both   bool            // stage0 does the same work
		flops  float64         // stage0's FLOPs beside its copy
		reason string
	}{
		{name: "other order only", facts: beside("24", "24", "fma-first", 1, 1), work: kernelrank.Work{ScalarFLOPs: 1e7},
			reason: "launches on 24 and 24 SMs overlap in \"stages\", and dram_of_alone_beside_fma:24+24:dram-first of NVIDIA GB10 is not recorded"},
		{name: "DRAM side only", facts: map[string]kernelrank.Fact{kernelrank.FactDRAMBesideFMA + "24+24:dram-first": synthetic2(1)}, work: kernelrank.Work{ScalarFLOPs: 1e7},
			reason: "fma_of_alone_beside_dram:24+24:dram-first of NVIDIA GB10 is not recorded"},
		{name: "synthetic under a strict model", facts: ok, strict: true, work: kernelrank.Work{ScalarFLOPs: 1e7},
			reason: "of NVIDIA GB10 is unverified"},
		{name: "tensor work beside DRAM", facts: ok, work: kernelrank.Work{TensorFLOPs: 1e7, TensorPrecision: "fp16"},
			reason: "stage1 does tensor-core work and moves no DRAM bytes in overlap \"stages\"; no record holds tensor-core work beside DRAM traffic"},
		{name: "compute beside compute", facts: ok, work: kernelrank.Work{ScalarFLOPs: 1e7}, both: true,
			reason: "neither moves DRAM bytes; no record holds compute beside compute"},
		// 1e7+1 FLOPs on 24 of 48 SMs take just over the 20000 ns
		// its 5e5+5e5 bytes take at 50 bytes per ns.
		{name: "copy bound by FLOPs beside FMAs", facts: ok, work: kernelrank.Work{ScalarFLOPs: 1e7}, flops: 1e7 + 1,
			reason: "stage0 is bound by its FLOPs (20000 ns against 20000 ns of DRAM traffic) in overlap \"stages\""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			d, m, cand := overlapCase(t, tt.facts)
			m.AllowUnverified = !tt.strict
			c := cand(24, "stages")
			w := tt.work
			w.Derivation = "invented"
			*c.Launches[1].Work = w
			if tt.both {
				*c.Launches[0].Work = w
			}
			c.Launches[0].Work.ScalarFLOPs += tt.flops
			if _, err := m.Predict(d, c); !errors.Is(err, kernelrank.ErrUnknown) || !strings.Contains(err.Error(), tt.reason) {
				t.Errorf("Predict: %v, want ErrUnknown naming %q", err, tt.reason)
			}
		})
	}
}

// TestStagedBeside prices a staging of a copy on one pool and FMAs on
// the other. The copy's 1e6 bytes take 10000 ns alone on 8 SMs or on
// all 48, at 100 bytes per ns (SYNTHETIC); the FMAs' 1e7 FLOPs take
// 10000 ns on 48 SMs and 12000 on 40. One after the other on the whole
// device the two take 20000. Staged over b microbatches, a step that runs
// both lanes takes the slower at its share beside the other, so the
// staging wins while the copy keeps its rate and loses when the copy
// drops to a fifth of it.
func TestStagedBeside(t *testing.T) {
	alone := map[string]kernelrank.Fact{
		kernelrank.FactDRAMAlone + "8":  synthetic2(100),
		kernelrank.FactDRAMAlone + "48": synthetic2(100),
	}
	fma := func(c *kernelrank.Candidate) {
		*c.Launches[1].Work = kernelrank.Work{ScalarFLOPs: 1e7, Derivation: "invented"}
		c.Work = kernelrank.Work{ReadBytes: 5e5, WriteBytes: 5e5, WorkingSetBytes: 1e6, ScalarFLOPs: 1e7, Derivation: "invented"}
	}
	tests := []struct {
		name      string
		dram, fma float64
		b         int
		want      float64
		call      kernelrank.Call // whole against staged
	}{
		// 2500, three steps of max(2500, 3000), 3000.
		{"unaffected x4", 1, 1, 4, 2500 + 3*3000 + 3000, kernelrank.PickSecond},
		// 5000, max(5000, 6000/0.75), 6000.
		{"FMAs slowed x2", 1, 0.75, 2, 5000 + 8000 + 6000, kernelrank.PickSecond},
		// 2500, three steps of 2500/0.2, 3000.
		{"copy slowed x4", 0.2, 1, 4, 2500 + 3*12500 + 3000, kernelrank.PickFirst},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			d, m, whole, staged := stagedCase(t, 2, merge(alone, beside("8", "40", "", tt.dram, tt.fma)))
			w, s := whole(), staged(tt.b, seg{[]int{0}, 0, 8}, seg{[]int{1}, 1, 40})
			fma(&w)
			fma(&s)
			pw, err := m.Price(d, w)
			if err != nil || math.Abs(pw.Ns-20000) > 1e-6 {
				t.Errorf("whole: %v, %v; want 20000 ns", pw, err)
			}
			ps, err := m.Price(d, s)
			if err != nil {
				t.Fatal(err)
			}
			if math.Abs(ps.Ns-tt.want) > 1e-6 {
				t.Errorf("staged: %v, want %g ns", ps, tt.want)
			}
			if v := kernelrank.Predictor(m.Predict).Ranker(1e-9)(d, w, s); v.Call != tt.call {
				t.Errorf("whole against staged: %v ratio %g, want %v", v.Call, v.Ratio, tt.call)
			}
		})
	}

	// On an equal split the pool numbers give the order: the lower
	// pool takes the device's first SMs.
	facts := merge(map[string]kernelrank.Fact{kernelrank.FactDRAMAlone + "24": synthetic2(100), kernelrank.FactDRAMAlone + "48": synthetic2(100)},
		beside("24", "24", "dram-first", 1, 1), beside("24", "24", "fma-first", 0.25, 1))
	d, m, _, staged := stagedCase(t, 2, facts)
	for _, tt := range []struct {
		copyPool, fmaPool int
		want              float64
	}{
		// 5000, max(5000, 10000), 10000.
		{0, 1, 5000 + 10000 + 10000},
		// 5000, max(5000/0.25, 10000), 10000.
		{1, 0, 5000 + 20000 + 10000},
	} {
		s := staged(2, seg{[]int{0}, tt.copyPool, 24}, seg{[]int{1}, tt.fmaPool, 24})
		fma(&s)
		p, err := m.Price(d, s)
		if err != nil || math.Abs(p.Ns-tt.want) > 1e-6 {
			t.Errorf("copy on pool %d: %v, %v; want %g ns", tt.copyPool, p, err, tt.want)
		}
	}
}

// TestBesideBoundPrice prices a copy beside FMAs that move bytes of their
// own, in one overlap group on 24 SMs each. Alone, the copy's 1e6 bytes
// take 20000 ns at 50 bytes per ns; the FMAs' 2e7 FLOPs take 40000 ns
// and their 1e5 bytes 2000, so the FMAs are bound by their FLOPs and
// take the FMA side of the records beside DRAM traffic. The copy's pool
// moves the FMAs' bytes as well: (20000+2000)/dram at its share. Every
// record is SYNTHETIC.
func TestBesideBoundPrice(t *testing.T) {
	tests := []struct {
		name     string
		facts    map[string]kernelrank.Fact
		fmaFirst bool
		want     float64
	}{
		{"copy slowed to half", beside("24", "24", "dram-first", 0.5, 1), false, 44000},
		{"FMAs slowed", beside("24", "24", "dram-first", 1, 0.8), false, 50000},
		{"order: FMAs first", merge(beside("24", "24", "dram-first", 1, 1), beside("24", "24", "fma-first", 0.5, 1)), true, 44000},
		{"order: copy first", merge(beside("24", "24", "dram-first", 1, 1), beside("24", "24", "fma-first", 0.5, 1)), false, 40000},
		// A pair record is not used when one lane is bound by FLOPs.
		{"pair record ignored", merge(beside("24", "24", "dram-first", 0.5, 1), map[string]kernelrank.Fact{kernelrank.FactDRAMPair + "24+24": synthetic2(1)}), false, 44000},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			d, m, cand := overlapCase(t, tt.facts)
			c := cand(24, "stages")
			i := 1
			if tt.fmaFirst {
				i = 0
			}
			*c.Launches[i].Work = kernelrank.Work{ScalarFLOPs: 2e7, ReadBytes: 5e4, WriteBytes: 5e4, WorkingSetBytes: 1e5, Derivation: "invented"}
			p, err := m.Price(d, c)
			if err != nil {
				t.Fatal(err)
			}
			if math.Abs(p.Ns-tt.want) > 1e-6 {
				t.Errorf("overlap: %v, want %g ns", p, tt.want)
			}
		})
	}
}

// TestBesideBoundDeclines checks that a group of two lanes that both
// move DRAM bytes is declined by name when one is bound by FLOPs and
// there is no record beside FMAs for it, or when both are.
func TestBesideBoundDeclines(t *testing.T) {
	bytes := func(flops float64) kernelrank.Work {
		return kernelrank.Work{ScalarFLOPs: flops, ReadBytes: 5e4, WriteBytes: 5e4, WorkingSetBytes: 1e5, Derivation: "invented"}
	}
	tests := []struct {
		name   string
		facts  map[string]kernelrank.Fact
		works  [2]kernelrank.Work
		reason string
	}{
		{"no record beside FMAs", map[string]kernelrank.Fact{kernelrank.FactDRAMPair + "24+24": synthetic2(100)}, [2]kernelrank.Work{{}, bytes(2e7)},
			"stage1 is bound by its FLOPs (40000 ns against 2000 ns of DRAM traffic) in overlap \"stages\"; launches on 24 and 24 SMs overlap in \"stages\", and dram_of_alone_beside_fma:24+24:dram-first of NVIDIA GB10 is not recorded"},
		{"other order only", beside("24", "24", "dram-first", 1, 1), [2]kernelrank.Work{bytes(2e7), {}},
			"dram_bytes_per_ns_pair:24+24 of NVIDIA GB10 is not recorded; were lane 0 bound by its FLOPs, launches on 24 and 24 SMs overlap in \"stages\", and dram_of_alone_beside_fma:24+24:fma-first of NVIDIA GB10 is not recorded"},
		{"both bound by FLOPs", beside("24", "24", "dram-first", 1, 1), [2]kernelrank.Work{bytes(2e7), bytes(2e7)},
			"no record holds compute beside compute"},
		{"neither record", nil, [2]kernelrank.Work{{}, bytes(2e7)},
			"dram_bytes_per_ns_pair:24+24 of NVIDIA GB10 is not recorded"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			d, m, cand := overlapCase(t, tt.facts)
			c := cand(24, "stages")
			for i, w := range tt.works {
				if w.Derivation != "" {
					*c.Launches[i].Work = w
				}
			}
			if _, err := m.Predict(d, c); !errors.Is(err, kernelrank.ErrUnknown) || !strings.Contains(err.Error(), tt.reason) {
				t.Errorf("Predict: %v, want ErrUnknown naming %q", err, tt.reason)
			}
		})
	}
}
