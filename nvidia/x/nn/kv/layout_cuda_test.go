package kv_test

import (
	"context"
	"encoding/binary"
	"errors"
	"strconv"
	"strings"
	"testing"

	nnhostemu "github.com/tmc/lib/nvidia/x/nn/hostemu"
	nnkv "github.com/tmc/lib/nvidia/x/nn/kv"
)

// layoutProbe writes kv_index, kv_scale_index (when SCALED is defined) and
// the layout macros for every head of the layout, one block per slot,
// layer and token and one thread per head.
const layoutProbe = `
__global__ void probe(long long* idx, long long* sc, long long* macros) {
    int h = threadIdx.x, b = blockIdx.x;
    int k = b % KV_TOKENS, y = (b / KV_TOKENS) % KV_LAYERS, s = b / (KV_TOKENS * KV_LAYERS);
    int i = b * KV_HEADS + h;
    idx[i] = kv_index(s, y, k, h);
#ifdef SCALED
    sc[i] = kv_scale_index(s, y, k, h);
#endif
    if (i == 0) {
        long long m[] = {KV_SLOTS, KV_LAYERS, KV_TOKENS, KV_HEADS, KV_HEAD_DIM,
            KV_SLOT_STRIDE, KV_LAYER_STRIDE, KV_TOKEN_STRIDE, KV_HEAD_STRIDE, KV_SCALES};
        for (int j = 0; j < 10; j++) macros[j] = m[j];
    }
}`

// TestLayoutCUDA compiles the emitted helpers on the host and checks them
// against Index, ScaleIndex, Strides and Scales at every head of a layout,
// for each scale granularity.
func TestLayoutCUDA(t *testing.T) {
	if _, err := nnhostemu.Compiler(); errors.Is(err, nnhostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	for _, g := range []nnkv.Granularity{nnkv.NoScale, nnkv.ScalePerTensor, nnkv.ScalePerLayerHead, nnkv.ScalePerToken, nnkv.ScalePerTokenHead} {
		t.Run(g.String(), func(t *testing.T) {
			l := nnkv.Layout{Codec: nnkv.FP8E4M3, Scale: g, Slots: 2, Layers: 3, Tokens: 5, Heads: 4, HeadDim: 8}
			if g == nnkv.NoScale {
				l.Codec = nnkv.BF16
			}
			src, err := l.CUDA("kv")
			if err != nil {
				t.Fatal(err)
			}
			if got := strings.Contains(src, "kv_scale_index"); got != (g != nnkv.NoScale) {
				t.Errorf("source declares kv_scale_index: %v, want %v", got, !got)
			}
			blocks := l.Slots * l.Layers * l.Tokens
			n := blocks * l.Heads
			var flags []string
			if g != nnkv.NoScale {
				flags = []string{"-DSCALED"}
			}
			out, err := nnhostemu.Run(context.Background(), t.TempDir(), nnhostemu.Program{
				Source: src + layoutProbe,
				Launch: "eg_emu_launch(dim3(" + strconv.Itoa(blocks) + "), dim3(" + strconv.Itoa(l.Heads) + "), 0, probe, idx, sc, macros)",
				Buffers: []nnhostemu.Buffer{
					{Name: "idx", CType: "long long", Data: nnhostemu.Poison(8 * n)},
					{Name: "sc", CType: "long long", Data: nnhostemu.Poison(8 * n)},
					{Name: "macros", CType: "long long", Data: nnhostemu.Poison(8 * 10)},
				},
				Flags: flags,
			})
			if err != nil {
				t.Fatal(err)
			}
			at := func(name string, i int) int64 { return int64(binary.LittleEndian.Uint64(out[name][8*i:])) }
			ss, ls, ts, hs := l.Strides()
			for i, want := range []int64{int64(l.Slots), int64(l.Layers), int64(l.Tokens), int64(l.Heads), int64(l.HeadDim), ss, ls, ts, hs, l.Scales()} {
				if got := at("macros", i); got != want {
					t.Errorf("macro %d = %d, want %d", i, got, want)
				}
			}
			i := 0
			for s := range l.Slots {
				for y := range l.Layers {
					for k := range l.Tokens {
						for h := range l.Heads {
							want, _ := l.Index(s, y, k, h)
							if got := at("idx", i); got != want {
								t.Errorf("kv_index(%d, %d, %d, %d) = %d, want %d", s, y, k, h, got, want)
							}
							if g != nnkv.NoScale {
								want, _ := l.ScaleIndex(s, y, k, h)
								if got := at("sc", i); got != want {
									t.Errorf("kv_scale_index(%d, %d, %d, %d) = %d, want %d", s, y, k, h, got, want)
								}
							}
							i++
						}
					}
				}
			}
		})
	}
}

func TestLayoutCUDAErrors(t *testing.T) {
	ok := nnkv.Layout{Codec: nnkv.BF16, Slots: 1, Layers: 1, Tokens: 1, Heads: 1, HeadDim: 1}
	for _, tt := range []struct {
		name string
		l    nnkv.Layout
		id   string
		want string
	}{
		{"bad_layout", nnkv.Layout{Codec: nnkv.BF16}, "kv", "slots 0 is not positive"},
		{"empty_name", ok, "", "is not a letter"},
		{"leading_digit", ok, "1kv", "is not a letter"},
		{"underscore", ok, "k_v", "is not a letter"},
	} {
		if _, err := tt.l.CUDA(tt.id); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: CUDA(%q) error %v, want %q", tt.name, tt.id, err, tt.want)
		}
	}
}
