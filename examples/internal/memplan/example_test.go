package memplan_test

import (
	"fmt"

	"github.com/tmc/lib/examples/internal/memplan"
)

func Example() {
	dev := memplan.Device{Name: "gpu", TotalBytes: 8 << 30, MarginBytes: 1 << 30}
	p := memplan.New(dev,
		memplan.Component{Name: "weights", Allocs: []memplan.Alloc{{Name: "w", Bytes: 6 << 30, Count: 1}}},
		memplan.Component{Name: "kv", Allocs: []memplan.Alloc{{Name: "k, v", Bytes: 1 << 30, Count: 2}}})
	fmt.Println(p.Check())
	// Output:
	// memplan: plan needs 8.00 GiB but gpu has 7.00 GiB (8.00 GiB total less 1.00 GiB margin); context not stated; weights 6.00 GiB (exact); kv 2.00 GiB (exact)
}

func ExampleLlama() {
	model := memplan.Model{Hidden: 2048, Intermediate: 8192, Layers: 16, Heads: 32, KVHeads: 8, HeadDim: 64, Vocab: 128256, TiedEmbeddings: true}
	settings := memplan.Settings{
		Slots: 64, MaxSeqLen: 2048, Rows: 512, OutputRows: 128,
		SplitBlocks: 512, IOArrays: 6, WorkspaceBytes: 32 << 20,
		SampleRowBytes: 32, SampleScratchWords: 1088,
		PrefixPoolBlocks: 256, PrefixBlockTokens: 16,
	}
	cs, err := memplan.Llama(model, settings)
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, c := range cs[:4] {
		fmt.Printf("%s: %d MiB\n", c.Name, c.Bytes(0)>>20)
	}
	// Output:
	// weights: 2357 MiB
	// engine scratchpad: 0 MiB
	// serve kv: 4096 MiB
	// serve activations: 117 MiB
}
