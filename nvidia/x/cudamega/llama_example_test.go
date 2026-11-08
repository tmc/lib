package cudamega_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudamega"
)

func ExamplePrepareCooperativeGrid() {
	grid, err := cudamega.PrepareCooperativeGrid(0, 128, 1024, 2, 48)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("CTAs=%d Threads=%d MaxResident=%d\n", grid.CTAs, grid.ThreadsPerCTA, grid.MaxResidentCTAs())
	// Output:
	// CTAs=96 Threads=128 MaxResident=96
}

func ExampleNewLlamaDecodeTaskGraph() {
	cfg := cudamega.LlamaDecodeConfig{
		NumLayers:       2,
		BatchM:          4,
		HiddenDim:       32,
		IntermediateDim: 64,
		NumQHeads:       4,
		NumKVHeads:      2,
		HeadDim:         8,
		MaxSeqLen:       64,
		VocabSize:       128,
		RMSNormEps:      1e-5,
		RoPETheta:       10000.0,
	}
	g, ops, err := cudamega.NewLlamaDecodeTaskGraph(cfg)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("Tasks=%d Ops=%d ReadyWords=%d\n", len(g.Tasks()), len(ops), cfg.ReadyCounterWords())
	// Output:
	// Tasks=16 Ops=16 ReadyWords=20
}
