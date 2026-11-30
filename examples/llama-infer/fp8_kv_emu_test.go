//go:build !tpu

package main

import (
	"encoding/binary"
	"math"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/nn/hostemu"
	cudakv "github.com/tmc/lib/nvidia/x/nn/kv"
)

func float32Bytes(x []float32) []byte {
	b := make([]byte, 4*len(x))
	for i, v := range x {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(v))
	}
	return b
}

// TestFP8KVKernelsFollowLayout runs FP8StoreKV and FP8DequantKV under
// cudahostemu for caches of two layouts, a scale per head shared by every
// token (the engine's) and a scale per token and head, and checks that the
// stored code of every element lands at Layout.Index, is quantized with the
// scale at Layout.ScaleIndex, and dequantizes to fp8KVRoundTrip.
func TestFP8KVKernelsFollowLayout(t *testing.T) {
	const tokens, heads, dim, pos = 4, 2, 4, 2
	for _, g := range []cudakv.Granularity{cudakv.ScalePerLayerHead, cudakv.ScalePerTokenHead} {
		t.Run(g.String(), func(t *testing.T) {
			l := cudakv.Layout{Codec: cudakv.FP8E4M3, Scale: g, Slots: 1, Layers: 1, Tokens: tokens, Heads: heads, HeadDim: dim}
			src, err := fp8KVSource(l)
			if err != nil {
				t.Fatal(err)
			}
			scales := make([]float32, l.Scales())
			for i := range scales {
				scales[i] = 0.25 * float32(i+1)
			}
			k, v := make([]float32, heads*dim), make([]float32, heads*dim)
			for i := range k {
				k[i] = float32(i) - 3.5
				v[i] = 2 * float32(i%5)
			}
			out := emuRun(t, hostemu.Program{
				Source: src,
				Launch: "eg_emu_launch(dim3(1), dim3(" + strconv.Itoa(heads*dim) + "), 0, FP8StoreKV, k, v, kc, vc, ks, vs, " + strconv.Itoa(pos) + ");\n" +
					"    eg_emu_launch(dim3(2), dim3(8), 0, FP8DequantKV, kc, vc, ks, vs, ko, vo, " + strconv.Itoa(pos+1) + ")",
				Buffers: []hostemu.Buffer{
					{Name: "k", CType: "float", Data: float32Bytes(k)},
					{Name: "v", CType: "float", Data: float32Bytes(v)},
					{Name: "kc", CType: "unsigned char", Data: make([]byte, l.Elements())},
					{Name: "vc", CType: "unsigned char", Data: make([]byte, l.Elements())},
					{Name: "ks", CType: "float", Data: float32Bytes(scales)},
					{Name: "vs", CType: "float", Data: float32Bytes(scales)},
					{Name: "ko", CType: "float", Data: hostemu.Poison(4 * (pos + 1) * heads * dim)},
					{Name: "vo", CType: "float", Data: hostemu.Poison(4 * (pos + 1) * heads * dim)},
				},
			})
			f32 := func(name string, i int) float32 {
				return math.Float32frombits(binary.LittleEndian.Uint32(out[name][4*i:]))
			}
			for h := range heads {
				base, _ := l.Index(0, 0, pos, h)
				si, _ := l.ScaleIndex(0, 0, pos, h)
				s := scales[si]
				for d := range dim {
					i := h*dim + d
					if got, want := out["kc"][base+int64(d)], fp8E4M3(k[i]/s); got != want {
						t.Errorf("k code of head %d element %d = %#x, want %#x", h, d, got, want)
					}
					if got, want := out["vc"][base+int64(d)], fp8E4M3(v[i]/s); got != want {
						t.Errorf("v code of head %d element %d = %#x, want %#x", h, d, got, want)
					}
					if got, want := f32("ko", pos*heads*dim+i), fp8KVRoundTrip(k[i], s); got != want {
						t.Errorf("dequantized k of head %d element %d = %g, want %g", h, d, got, want)
					}
					if got, want := f32("vo", pos*heads*dim+i), fp8KVRoundTrip(v[i], s); got != want {
						t.Errorf("dequantized v of head %d element %d = %g, want %g", h, d, got, want)
					}
				}
			}
			// Positions the store did not write hold code 0 and read back 0.
			for i := range pos * heads * dim {
				if got := f32("ko", i); got != 0 {
					t.Errorf("dequantized k element %d of an unwritten position = %g, want 0", i, got)
				}
			}
		})
	}
}

func TestFP8KVSourceRefusesLayouts(t *testing.T) {
	ok := cudakv.Layout{Codec: cudakv.FP8E4M3, Scale: cudakv.ScalePerLayerHead, Slots: 1, Layers: 1, Tokens: 4, Heads: 2, HeadDim: 4}
	if _, err := fp8KVSource(ok); err != nil {
		t.Fatal(err)
	}
	for _, f := range []func(*cudakv.Layout){
		func(l *cudakv.Layout) { l.Codec, l.Scale = cudakv.BF16, cudakv.NoScale },
		func(l *cudakv.Layout) { l.Slots = 2 },
		func(l *cudakv.Layout) { l.Layers = 2 },
		func(l *cudakv.Layout) { l.Tokens = 0 },
	} {
		l := ok
		f(&l)
		if _, err := fp8KVSource(l); err == nil {
			t.Errorf("fp8KVSource(%+v): no error", l)
		}
	}
}

func TestFP8KVSourceChecksDequantIndexWidth(t *testing.T) {
	const maxElements = math.MaxInt32 - (256*1024 - 1)
	l := cudakv.Layout{Codec: cudakv.FP8E4M3, Scale: cudakv.ScalePerLayerHead, Slots: 1, Layers: 1, Tokens: maxElements, Heads: 1, HeadDim: 1}
	if _, err := fp8KVSource(l); err != nil {
		t.Fatalf("last safe grid-stride index: %v", err)
	}
	l.Tokens++
	if _, err := fp8KVSource(l); err == nil || !strings.Contains(err.Error(), "32-bit dequantization limit") {
		t.Fatalf("overflowing final increment: %v", err)
	}
	l.Tokens, l.Heads, l.HeadDim = 1<<20, 16, 128
	if _, err := fp8KVSource(l); err == nil {
		t.Fatal("32-bit sequence-size multiplication overflow accepted")
	}
}
