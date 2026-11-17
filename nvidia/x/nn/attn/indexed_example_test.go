package attn_test

import (
	"fmt"

	nnattn "github.com/tmc/lib/nvidia/x/nn/attn"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func ExampleIndexedConfig_Extents() {
	c := nnattn.IndexedConfig{Batch: 1, Queries: 1, QueryHeads: 2, KVHeads: 1, HeadDim: 8, BlockSize: 4, MaxSequence: 9, PhysicalBlocks: 3, SelectedBlocks: 2, Selection: nnattn.IndexedQueryHeads, Scale: 0.5, Causal: true}
	e, err := c.Extents()
	fmt.Println(e.Query, e.KV, e.IDs, e.MaxBlocks, err)
	// Output: 16 96 4 3 <nil>
}

func ExampleValidateIndexedRequest() {
	c := nnattn.IndexedConfig{Batch: 1, Queries: 1, QueryHeads: 1, KVHeads: 1, HeadDim: 2, BlockSize: 2, MaxSequence: 3, PhysicalBlocks: 2, SelectedBlocks: 2, Selection: nnattn.IndexedQueryHeads, Scale: 1, Causal: true}
	r := nnattn.IndexedRequest{Sequences: []int32{0}, Positions: []int32{2}, Lengths: []int32{3}, Pages: []int32{1, 0}, IDs: []int32{1, -1}, Counts: []int32{1}}
	fmt.Println(nnattn.ValidateIndexedRequest(c, r))
	// Output: <nil>
}

func ExampleIndexedTopKConfig() {
	c := nnattn.IndexedConfig{Batch: 1, Queries: 1, QueryHeads: 2, KVHeads: 1, HeadDim: 8, BlockSize: 4, MaxSequence: 9, PhysicalBlocks: 3, SelectedBlocks: 2, Selection: nnattn.IndexedQueryHeads, Scale: 0.5}
	s, err := nnattn.IndexedTopKConfig(c)
	fmt.Println(s.Rows, s.Width, s.K, err)
	// Output: 2 3 2 <nil>
}

func ExampleIndexedSchema() {
	s, err := nnattn.IndexedSchema()
	fmt.Println(len(s.Params), err)
	// Output: 28 <nil>
}

func ExampleCheckIndexedStatus() {
	fmt.Println(nnattn.CheckIndexedStatus([]int32{0, 0}, 2))
	// Output: <nil>
}

func ExampleIndexedAttention_Artifact() {
	var a nnattn.IndexedAttention
	fmt.Println(a.Artifact() == nil)
	// Output: true
}

func ExampleIndexedAttention_Close() {
	var a nnattn.IndexedAttention
	fmt.Println(a.Close())
	// Output: <nil>
}

func ExampleIndexedAttention_Execute() {
	var a nnattn.IndexedAttention
	fmt.Println(a.Execute(nil, nil, nnattn.IndexedBuffers{}))
	// Output: cudaattn: indexed closed or awaiting drain
}

func ExampleIndexedAttention_ExecuteSelection() {
	var a nnattn.IndexedAttention
	fmt.Println(a.ExecuteSelection(nil, nil, nnattn.IndexedBuffers{}, nil, layout.TopKBuffers{}))
	// Output: cudaattn: missing indexed topk selector
}

func ExampleCompileIndexedArtifact() {
	_, err := nnattn.CompileIndexedArtifact("compute_121")
	fmt.Println(err)
	// Output: cudaattn: invalid indexed physical target
}

func ExampleCompileIndexedAttention() {
	c := nnattn.IndexedConfig{Batch: 1, Queries: 1, QueryHeads: 1, KVHeads: 1, HeadDim: 2, BlockSize: 2, MaxSequence: 3, PhysicalBlocks: 2, SelectedBlocks: 2, Selection: nnattn.IndexedQueryHeads, Scale: 1}
	_, err := nnattn.CompileIndexedAttention(nil, c)
	fmt.Println(err)
	// Output: cudaattn: nil indexed device
}

func ExampleLoadIndexedAttention() {
	c := nnattn.IndexedConfig{Batch: 1, Queries: 1, QueryHeads: 1, KVHeads: 1, HeadDim: 2, BlockSize: 2, MaxSequence: 3, PhysicalBlocks: 2, SelectedBlocks: 2, Selection: nnattn.IndexedQueryHeads, Scale: 1}
	_, err := nnattn.LoadIndexedAttention(nil, c, nil)
	fmt.Println(err)
	// Output: cudaattn: nil indexed device
}
