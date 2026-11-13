package bwprobe

import (
	"bytes"
	"math"
	"path/filepath"
	"testing"
)

// synth returns samples of every arm of a device of 16 SMs in 4 groups of
// 4, over the given processes, from a model in which DRAM bandwidth is
// 10 units per SM up to 100 in all, divided between the DRAM users in
// proportion to their SMs; the L2 copy and the multiply-adds take nothing
// from it. Process p adds p/1000 to every rate.
func synth(processes int) []Sample {
	arms, err := Plan(16, 4, 4)
	if err != nil {
		panic(err)
	}
	dram := func(sms int) float64 { return math.Min(10*float64(sms), 100) }
	var out []Sample
	for p := range processes {
		for i, a := range Order(arms, p) {
			x := Sample{Probe: "bw", Arm: a.Name, Kind: a.Kind, Process: p, Rep: i / len(arms), WindowNS: 1e6}
			total := 0
			for _, q := range a.Parts {
				if q.Work == WorkDRAM {
					total += q.SMs
				}
			}
			first := 0
			for _, q := range a.Parts {
				var seen []int
				for sm := range q.SMs {
					seen = append(seen, first+sm)
				}
				first += q.SMs
				rate := 5 * float64(q.SMs) // L2 or FMA
				if q.Work == WorkDRAM {
					rate = dram(total) * float64(q.SMs) / float64(total)
				}
				_, unit := PerUnit(q.Work)
				x.Parts = append(x.Parts, Measured{Part: q, Rate: rate * (1 + float64(p)/1000), Unit: unit, SMsSeen: seen})
			}
			x.Overlap = 0.99
			out = append(out, x)
		}
	}
	return out
}

func TestReduce(t *testing.T) {
	near := func(a, b float64) bool { return math.Abs(a-b) < 1e-9 }
	samples := synth(5)
	// A discarded run counts toward its arm's discards and nothing else.
	samples = append(samples, Sample{Arm: "pair/dram+dram/4+12", Kind: KindPair, Process: 0, Discard: DiscardLate,
		Parts: []Measured{{Part: Part{Work: WorkDRAM, Restrict: ByGreen, SMs: 4, Groups: 1}, Rate: 1e9}, {Part: Part{Work: WorkDRAM, Restrict: ByGreen, SMs: 12, Groups: 3}, Rate: 1e9}}})
	alone, pairs, streams, aa := Reduce(samples)
	if len(alone) != 6+4+3+3 || len(pairs) != 9 || len(streams) != 5 {
		t.Fatalf("%d alone, %d pairs, %d streams", len(alone), len(pairs), len(streams))
	}
	for _, x := range streams {
		// The model gives 100 in all to any split of the 16 SMs.
		if !near(x.Total.Min, 100) || x.Launches != len(x.Shares) || x.N != 5 {
			t.Errorf("streams %+v", x)
		}
		if x.Launches == 2 && (x.Equal != (x.Shares[0].SMs == 8) || x.Shares[1].SMsSeen[0] != x.Shares[0].SMs) {
			t.Errorf("streams of 2: %+v", x)
		}
	}
	for _, a := range alone {
		if a.Work == WorkDRAM && a.Restrict == ByGrid && a.SMs == 8 {
			if a.N != 5 || !near(a.Rate.Median, 80*1.002) || !near(a.Rate.Min, 80) || !near(a.Rate.Max, 80*1.004) {
				t.Errorf("alone grid dram 8: %+v", a)
			}
		}
	}
	if aa.Of != "alone/grid/dram/16" || aa.N != 5 || !near(aa.Ratio.Median, 1) {
		t.Errorf("A/A %+v", aa)
	}
	for _, p := range pairs {
		switch {
		case p.A.Work == WorkDRAM && p.A.SMs == 4:
			// 100 shared 4:12 against 40 and 100 alone.
			if !near(p.A.Rate.Min, 25) || !near(p.A.OfAlone.Median, 25.0/40) || !near(p.B.OfAlone.Median, 0.75) ||
				p.Sum == nil || !near(p.Sum.Min, 100) || p.OfUnion == nil || !near(p.OfUnion.Median, 1) || p.Discards != 1 {
				t.Errorf("dram+dram 4+12: %+v sum %+v union %+v", p, p.Sum, p.OfUnion)
			}
			if len(p.A.SMsSeen) != 4 || p.A.SMsSeen[3] != 3 || len(p.B.SMsSeen) != 12 || p.B.SMsSeen[0] != 4 {
				t.Errorf("dram+dram 4+12: SMs seen %v and %v", p.A.SMsSeen, p.B.SMsSeen)
			}
		case p.A.Work == WorkFMA:
			if p.Sum != nil || p.OfUnion != nil || !near(p.B.OfAlone.Median, 1) || !near(p.A.OfAlone.Median, 1) {
				t.Errorf("fma pair %+v", p)
			}
		case p.A.Work == WorkL2:
			if p.Sum == nil || p.OfUnion != nil {
				t.Errorf("l2 pair %+v", p)
			}
		}
		if !near(p.Overlap.Median, 0.99) {
			t.Errorf("overlap %+v", p.Overlap)
		}
	}
}

func TestLog(t *testing.T) {
	path := filepath.Join(t.TempDir(), "s.jsonl")
	l, err := Create(path)
	if err != nil {
		t.Fatal(err)
	}
	in := synth(1)[:3]
	for _, s := range in {
		if err := l.Write(s); err != nil {
			t.Fatal(err)
		}
	}
	l.Close()
	if _, err := Create(path); err == nil {
		t.Error("Create of an existing file succeeded")
	}
	var buf bytes.Buffer
	for _, s := range in {
		buf.WriteString(`{"arm":"` + s.Arm + `"}` + "\n")
	}
	got, err := ReadSamples(&buf)
	if err != nil || len(got) != 3 || got[2].Arm != in[2].Arm {
		t.Fatalf("ReadSamples = %v, %v", got, err)
	}
	if _, err := ReadSamples(bytes.NewBufferString("{\n")); err == nil {
		t.Error("ReadSamples of a broken line succeeded")
	}
}
