package kernelrank_test

import (
	"fmt"
	"log"
	"os"

	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

func Example() {
	f, err := os.Open("testdata/l4-planted.jsonl")
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	ds, err := kernelrank.Read(f)
	if err != nil {
		log.Fatal(err)
	}
	m := kernelrank.Calibrate("NVIDIA L4", ds, true)
	tally, _ := kernelrank.Score(ds, m.Rank, kernelrank.HeldOutPairs)
	fmt.Println(tally)
	// Output:
	// pairs 94: correct 29, backwards 0, tied 0, too close 32 | tie agreed 13, overclaim 0 | unknown 20, illegal 0, unresolved 0
}

// Two launches of 24 blocks, each confined to its own 24 of the GB10's
// 48 SMs, run at once. The device here holds no facts, and without a
// bandwidth record for the split the pair is declined. The facts added
// are SYNTHETIC.
func ExampleModel_Price_overlap() {
	zero := 0
	var c kernelrank.Candidate
	for _, k := range []string{"stage0", "stage1"} {
		w := kernelrank.Work{ReadBytes: 5e5, WriteBytes: 5e5, WorkingSetBytes: 1e6, Derivation: "invented"}
		c.Launches = append(c.Launches, kernelrank.Launch{Kernel: k, Count: 1, Grid: [3]uint32{24, 1, 1}, Block: [3]uint32{128, 1, 1},
			Registers: &zero, StaticShared: &zero, FrameBytes: &zero, Work: &w, SMs: 24, Overlap: "stages"})
	}
	m := &kernelrank.Model{Product: "NVIDIA GB10", AllowUnverified: true,
		DRAM:        kernelrank.Rate{NsPerUnit: 0.01, Basis: kernelrank.CorpusFit, Note: "invented"},
		LaunchFloor: kernelrank.Rate{NsPerUnit: 0, Basis: kernelrank.CorpusFit, Note: "invented"}}
	d := kernelrank.Decision{Device: kernelrank.Device{Product: "NVIDIA GB10", Arch: "sm_121", Facts: map[string]kernelrank.Fact{
		kernelrank.FactDRAMAlone + "24": {Value: 50, Basis: kernelrank.Unverified, Note: "SYNTHETIC"},
	}}}

	_, err := m.Price(d, c)
	fmt.Println(err)

	d.Device.Facts[kernelrank.FactDRAMPair+"24+24"] = kernelrank.Fact{Value: 80, Basis: kernelrank.Unverified, Note: "SYNTHETIC"}
	p, err := m.Price(d, c)
	fmt.Println(p.Ns, p.Class, err)
	// Output:
	// no record: launches on 24 and 24 SMs overlap in "stages", and dram_bytes_per_ns_pair:24+24 of NVIDIA GB10 is not recorded
	// 25000 dram+overlap <nil>
}
