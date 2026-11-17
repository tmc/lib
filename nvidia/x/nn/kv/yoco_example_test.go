package kv_test

import (
	"fmt"

	nnkv "github.com/tmc/lib/nvidia/x/nn/kv"
)

func ExampleNewSharedLayerTopology() {
	specs := []nnkv.SharedLayerSpec{
		{LayerID: 0, SourceLayerID: 0, Role: nnkv.LayerKVProducer, IsSWA: true, WindowSize: 128},
		{LayerID: 1, SourceLayerID: 1, Role: nnkv.LayerKVProducer, IsSWA: true, WindowSize: 128},
		{LayerID: 2, SourceLayerID: 1, Role: nnkv.LayerKVSharedConsumer, IsSWA: true, WindowSize: 128},
		{LayerID: 3, SourceLayerID: 1, Role: nnkv.LayerKVSharedConsumer, IsSWA: true, WindowSize: 128},
	}
	topo, err := nnkv.NewSharedLayerTopology(specs)
	if err != nil {
		panic(err)
	}
	slot3, err := topo.PhysicalSlotForLayer(3)
	if err != nil {
		panic(err)
	}
	fmt.Printf("producers=%v slot3=%d savings=%.2f\n", topo.ProducerLayers(), slot3, topo.MemorySavingsRatio())
	// Output:
	// producers=[0 1] slot3=1 savings=0.50
}

func ExampleTokenSlotOffsets() {
	nopeOff, ropeOff, scaleOff, err := nnkv.TokenSlotOffsets(nnkv.FormatMLA_V41_FP8, 4096, 64, 2)
	if err != nil {
		panic(err)
	}
	fmt.Printf("nope=%d rope=%d scale=%d\n", nopeOff, ropeOff, scaleOff)
	// Output:
	// nope=5152 rope=5600 scale=5664
}
