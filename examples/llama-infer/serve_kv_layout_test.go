//go:build !tpu

package main

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/nn/hostemu"
	cudakv "github.com/tmc/lib/nvidia/x/nn/kv"
)

// TestServeRoPEStoreFollowsLayout runs serve.cu's ServeRoPEStore under
// cudahostemu with zero RoPE frequencies, so keys are stored unrotated, and
// checks that each row's key and value land in the bf16 caches exactly at
// the cudakv.Layout the serve step sizes them with (serveStep.kvLayout), and
// that nothing else in the caches is written. serve.cu takes its extents as
// kernel arguments; this pins its address arithmetic to the descriptor.
func TestServeRoPEStoreFollowsLayout(t *testing.T) {
	src, err := os.ReadFile("serve.cu")
	if err != nil {
		t.Fatal(err)
	}
	var b strings.Builder
	b.WriteString(serveFP8Prelude)
	// The emulator has no sincospif; the test's angles are all zero.
	b.WriteString("static inline void sincospif(float x, float* s, float* c) { *s = sinf(x * 3.14159265f); *c = cosf(x * 3.14159265f); }\n")
	for _, sig := range []string{
		"__device__ __forceinline__ float bf(",
		"__device__ __forceinline__ bf16 tobf(",
		"__device__ __forceinline__ float warp_sum(",
		"__device__ __forceinline__ float rope_turns(",
		"__device__ __forceinline__ void sincos_2pi(",
		`extern "C" __global__ void ServeRoPEStore(`,
	} {
		f, err := cutCUDAFunc(string(src), sig)
		if err != nil {
			t.Fatal(err)
		}
		b.WriteString(f)
		b.WriteString("\n")
	}

	const qHeads, layer = 2, 1
	l := cudakv.Layout{Codec: cudakv.BF16, Slots: 2, Layers: 2, Tokens: 4, Heads: 2, HeadDim: 4}
	slots, pos := []int32{1, 0}, []int32{3, 1}
	rowLen := (qHeads + 2*l.Heads) * l.HeadDim
	qkv := make([]float32, len(slots)*rowLen)
	for i := range qkv {
		qkv[i] = float32(i%23 + 1) // small integers are exact in bf16
	}
	i32 := func(x []int32) []byte {
		b := make([]byte, 4*len(x))
		for i, v := range x {
			binary.LittleEndian.PutUint32(b[4*i:], uint32(v))
		}
		return b
	}
	out := emuRun(t, hostemu.Program{
		Source: b.String(),
		Launch: fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(8), 0, ServeRoPEStore, qkv, inv_freq, slots, pos, (const float*)nullptr, (const float*)nullptr, (const bf16*)nullptr, (const bf16*)nullptr, (const bf16*)nullptr, 1e-5f, kc, vc, %d, %d, %d, %d, %d, %d)",
			len(slots), qHeads, l.Heads, l.HeadDim, l.Tokens, layer, l.Layers),
		Buffers: []hostemu.Buffer{
			{Name: "qkv", CType: "float", Data: float32Bytes(qkv)},
			{Name: "inv_freq", CType: "float", Data: make([]byte, 4*l.HeadDim/2)},
			{Name: "slots", CType: "int", Data: i32(slots)},
			{Name: "pos", CType: "int", Data: i32(pos)},
			{Name: "kc", CType: "bf16", Data: make([]byte, 2*l.Elements())},
			{Name: "vc", CType: "bf16", Data: make([]byte, 2*l.Elements())},
		},
	})
	want := map[string][]uint16{"kc": make([]uint16, l.Elements()), "vc": make([]uint16, l.Elements())}
	for r := range slots {
		row := qkv[r*rowLen:]
		for h := range l.Heads {
			base, err := l.Index(int(slots[r]), layer, int(pos[r]), h)
			if err != nil {
				t.Fatal(err)
			}
			for d := range l.HeadDim {
				want["kc"][base+int64(d)] = uint16(math.Float32bits(row[(qHeads+h)*l.HeadDim+d]) >> 16)
				want["vc"][base+int64(d)] = uint16(math.Float32bits(row[(qHeads+l.Heads+h)*l.HeadDim+d]) >> 16)
			}
		}
	}
	for name, w := range want {
		for i, wv := range w {
			if got := binary.LittleEndian.Uint16(out[name][2*i:]); got != wv {
				t.Errorf("%s[%d] = %#04x, want %#04x", name, i, got, wv)
			}
		}
	}
}
