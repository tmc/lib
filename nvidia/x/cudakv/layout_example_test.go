package cudakv_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudakv"
)

func ExampleLayout() {
	l := cudakv.Layout{Codec: cudakv.FP8E4M3, Scale: cudakv.ScalePerTokenHead, Slots: 4, Layers: 16, Tokens: 2048, Heads: 8, HeadDim: 64}
	if err := l.Check(); err != nil {
		fmt.Println(err)
		return
	}
	i, _ := l.Index(1, 2, 3, 4)
	s, _ := l.ScaleIndex(1, 2, 3, 4)
	fmt.Println(l.DataBytes(), l.ScaleBytes())
	fmt.Println(i, s)
	// Output:
	// 67108864 4194304
	// 18876160 294940
}

func ExampleLayout_CUDA() {
	l := cudakv.Layout{Codec: cudakv.FP8E4M3, Scale: cudakv.ScalePerLayerHead, Slots: 1, Layers: 1, Tokens: 16, Heads: 2, HeadDim: 4}
	src, err := l.CUDA("kv")
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Print(src)
	// Output:
	// // kv: cudakv.Layout fp8e4m3, scale granularity layer-head.
	// #define KV_SLOTS 1LL
	// #define KV_LAYERS 1LL
	// #define KV_TOKENS 16LL
	// #define KV_HEADS 2LL
	// #define KV_HEAD_DIM 4LL
	// #define KV_SLOT_STRIDE 128LL
	// #define KV_LAYER_STRIDE 128LL
	// #define KV_TOKEN_STRIDE 8LL
	// #define KV_HEAD_STRIDE 4LL
	// #define KV_SCALES 2LL
	// __device__ __forceinline__ long long kv_index(int slot, int layer, int token, int head) {
	//     return slot * KV_SLOT_STRIDE + layer * KV_LAYER_STRIDE + token * KV_TOKEN_STRIDE + head * KV_HEAD_STRIDE;
	// }
	// __device__ __forceinline__ long long kv_scale_index(int slot, int layer, int token, int head) {
	//     return ((long long)slot * KV_LAYERS + layer) * KV_HEADS + head;
	// }
}
