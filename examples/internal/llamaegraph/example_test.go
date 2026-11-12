package llamaegraph_test

import (
	"fmt"
	"log"

	"github.com/tmc/lib/examples/internal/llamaegraph"
)

func Example() {
	d := llamaegraph.Dims{Hidden: 256, Intermediate: 512, Heads: 4, KVHeads: 2, HeadDim: 64, Vocab: 512, MaxSeqLen: 128, Eps: 1e-5}
	for _, rows := range []int{1, 24, 64} {
		// An sm_89 RTX 4090 has 128 SMs.
		p, err := llamaegraph.Decode(d, llamaegraph.Options{Prefix: "llama", Rows: rows, Target: "sm_89", Attn: true, SMs: 128})
		if err != nil {
			log.Fatal(err)
		}
		fmt.Printf("%d rows: %s, %d post kernels\n", p.Rows, p.Family, len(p.Post.Kernels))
	}
	// Output:
	// 1 rows: skinny, 3 post kernels
	// 24 rows: skinny-mma, 7 post kernels
	// 64 rows: tile, 7 post kernels
}
