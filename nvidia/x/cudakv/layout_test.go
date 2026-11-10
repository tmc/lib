package cudakv_test

import (
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudakv"
)

func TestLayoutCheck(t *testing.T) {
	ok := cudakv.Layout{Codec: cudakv.BF16, Slots: 2, Layers: 3, Tokens: 5, Heads: 4, HeadDim: 8}
	with := func(f func(*cudakv.Layout)) cudakv.Layout {
		l := ok
		f(&l)
		return l
	}
	fp8 := func(g cudakv.Granularity) func(*cudakv.Layout) {
		return func(l *cudakv.Layout) { l.Codec, l.Scale = cudakv.FP8E4M3, g }
	}
	for _, tt := range []struct {
		name string
		l    cudakv.Layout
		want string // substring of the error, or "" for none
	}{
		{"bf16", ok, ""},
		{"fp32", with(func(l *cudakv.Layout) { l.Codec = cudakv.FP32 }), ""},
		{"fp8_tensor", with(fp8(cudakv.ScalePerTensor)), ""},
		{"fp8_token", with(fp8(cudakv.ScalePerToken)), ""},
		{"fp8_layer_head", with(fp8(cudakv.ScalePerLayerHead)), ""},
		{"fp8_token_head", with(fp8(cudakv.ScalePerTokenHead)), ""},
		{"no_codec", with(func(l *cudakv.Layout) { l.Codec = 0 }), "unknown codec"},
		{"bad_codec", with(func(l *cudakv.Layout) { l.Codec = 9 }), "unknown codec"},
		{"fp8_unscaled", with(fp8(cudakv.NoScale)), "codec fp8e4m3 with scale granularity none"},
		{"bf16_scaled", with(func(l *cudakv.Layout) { l.Scale = cudakv.ScalePerTokenHead }), "codec bf16 with scale granularity token-head"},
		{"fp32_scaled", with(func(l *cudakv.Layout) { l.Codec, l.Scale = cudakv.FP32, cudakv.ScalePerTensor }), "codec fp32 with scale granularity tensor"},
		{"bad_scale", with(fp8(cudakv.ScalePerTokenHead + 1)), "unknown scale granularity"},
		{"slots0", with(func(l *cudakv.Layout) { l.Slots = 0 }), "slots 0 is not positive"},
		{"layers0", with(func(l *cudakv.Layout) { l.Layers = 0 }), "layers 0 is not positive"},
		{"tokens0", with(func(l *cudakv.Layout) { l.Tokens = 0 }), "tokens 0 is not positive"},
		{"heads0", with(func(l *cudakv.Layout) { l.Heads = 0 }), "heads 0 is not positive"},
		{"headdim_negative", with(func(l *cudakv.Layout) { l.HeadDim = -8 }), "head dim -8 is not positive"},
		{"data_overflow", with(func(l *cudakv.Layout) { l.Tokens = math.MaxInt / 2 }), "size overflows int"},
		// 1 byte of data and 4 of scale per element: the data fits, the
		// scales do not.
		{"scale_overflow", cudakv.Layout{Codec: cudakv.FP8E4M3, Scale: cudakv.ScalePerTokenHead, Slots: 1, Layers: 1, Tokens: math.MaxInt / 4, Heads: 1, HeadDim: 1}, "size overflows int"},
		{"scale_fits", cudakv.Layout{Codec: cudakv.FP8E4M3, Scale: cudakv.ScalePerTokenHead, Slots: 1, Layers: 1, Tokens: math.MaxInt / 5, Heads: 1, HeadDim: 1}, ""},
	} {
		err := tt.l.Check()
		if tt.want == "" && err != nil || tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)) {
			t.Errorf("%s: Check() = %v, want %q", tt.name, err, tt.want)
		}
	}
}

func TestLayoutSizes(t *testing.T) {
	shape := cudakv.Layout{Slots: 2, Layers: 3, Tokens: 5, Heads: 4, HeadDim: 8} // 960 elements
	with := func(c cudakv.Codec, g cudakv.Granularity) cudakv.Layout {
		l := shape
		l.Codec, l.Scale = c, g
		return l
	}
	for _, tt := range []struct {
		l                                  cudakv.Layout
		dataBytes, scales, scaleBytes, all int64
	}{
		{with(cudakv.FP32, cudakv.NoScale), 3840, 0, 0, 3840},
		{with(cudakv.BF16, cudakv.NoScale), 1920, 0, 0, 1920},
		{with(cudakv.FP8E4M3, cudakv.ScalePerTensor), 960, 1, 4, 964},
		{with(cudakv.FP8E4M3, cudakv.ScalePerLayerHead), 960, 24, 96, 1056},
		{with(cudakv.FP8E4M3, cudakv.ScalePerToken), 960, 30, 120, 1080},
		{with(cudakv.FP8E4M3, cudakv.ScalePerTokenHead), 960, 120, 480, 1440},
	} {
		l := tt.l
		if got := l.Elements(); got != 960 {
			t.Errorf("%v/%v: Elements() = %d, want 960", l.Codec, l.Scale, got)
		}
		if got := l.DataBytes(); got != tt.dataBytes {
			t.Errorf("%v/%v: DataBytes() = %d, want %d", l.Codec, l.Scale, got, tt.dataBytes)
		}
		if got := l.Scales(); got != tt.scales {
			t.Errorf("%v/%v: Scales() = %d, want %d", l.Codec, l.Scale, got, tt.scales)
		}
		if got := l.ScaleBytes(); got != tt.scaleBytes {
			t.Errorf("%v/%v: ScaleBytes() = %d, want %d", l.Codec, l.Scale, got, tt.scaleBytes)
		}
		if got := l.Bytes(); got != tt.all {
			t.Errorf("%v/%v: Bytes() = %d, want %d", l.Codec, l.Scale, got, tt.all)
		}
	}
	slot, layer, token, head := shape.Strides()
	if slot != 480 || layer != 160 || token != 32 || head != 8 {
		t.Errorf("Strides() = %d, %d, %d, %d, want 480, 160, 32, 8", slot, layer, token, head)
	}
}

// TestLayoutPerHeadScaleSavings checks the accounting lane 30 found: FP8
// with a float32 scale per head of 64 saves 46.875% of BF16, not 50%.
func TestLayoutPerHeadScaleSavings(t *testing.T) {
	bf16 := cudakv.Layout{Codec: cudakv.BF16, Slots: 1, Layers: 16, Tokens: 4096, Heads: 8, HeadDim: 64}
	fp8 := bf16
	fp8.Codec, fp8.Scale = cudakv.FP8E4M3, cudakv.ScalePerTokenHead
	if got := 1 - float64(fp8.Bytes())/float64(bf16.Bytes()); got != 0.46875 {
		t.Errorf("FP8 per-head saves %v of BF16, want 0.46875", got)
	}
}

// TestLayoutIndex checks Index and ScaleIndex at every head of a small
// layout against the row-major formula serve.cu uses,
// (((slot*layers + layer)*tokens + token)*heads + head)*head_dim, and the
// scale formulas of each granularity.
func TestLayoutIndex(t *testing.T) {
	l := cudakv.Layout{Codec: cudakv.FP8E4M3, Slots: 2, Layers: 3, Tokens: 5, Heads: 4, HeadDim: 8}
	scaled := func(g cudakv.Granularity) cudakv.Layout {
		m := l
		m.Scale = g
		return m
	}
	for s := range l.Slots {
		for y := range l.Layers {
			for k := range l.Tokens {
				for h := range l.Heads {
					sl := int64(s*l.Layers + y)
					tok := sl*int64(l.Tokens) + int64(k)
					want := (tok*int64(l.Heads) + int64(h)) * int64(l.HeadDim)
					if i, err := l.Index(s, y, k, h); err != nil || i != want {
						t.Fatalf("Index(%d, %d, %d, %d) = %d, %v, want %d", s, y, k, h, i, err, want)
					}
					for _, tt := range []struct {
						g    cudakv.Granularity
						want int64
					}{
						{cudakv.ScalePerTensor, 0},
						{cudakv.ScalePerLayerHead, sl*int64(l.Heads) + int64(h)},
						{cudakv.ScalePerToken, tok},
						{cudakv.ScalePerTokenHead, tok*int64(l.Heads) + int64(h)},
					} {
						m := scaled(tt.g)
						got, err := m.ScaleIndex(s, y, k, h)
						if err != nil || got != tt.want || got >= m.Scales() {
							t.Fatalf("%v: ScaleIndex(%d, %d, %d, %d) = %d, %v, want %d < %d", tt.g, s, y, k, h, got, err, tt.want, m.Scales())
						}
					}
				}
			}
		}
	}
	unscaled := l
	unscaled.Codec = cudakv.BF16
	if _, err := unscaled.ScaleIndex(0, 0, 0, 0); err == nil {
		t.Errorf("unscaled: ScaleIndex: no error")
	}
	for _, c := range [][4]int{{-1, 0, 0, 0}, {2, 0, 0, 0}, {0, -1, 0, 0}, {0, 3, 0, 0}, {0, 0, -1, 0}, {0, 0, 5, 0}, {0, 0, 0, -1}, {0, 0, 0, 4}} {
		if _, err := l.Index(c[0], c[1], c[2], c[3]); err == nil {
			t.Errorf("Index%v: no error", c)
		}
		if _, err := scaled(cudakv.ScalePerTensor).ScaleIndex(c[0], c[1], c[2], c[3]); err == nil {
			t.Errorf("ScaleIndex%v: no error", c)
		}
	}
}

func TestLatentLayout(t *testing.T) {
	m := cudakv.LatentLayout{LatentDim: 512, RopeDim: 64}
	latent, rope, err := m.Layouts(cudakv.FP8E4M3, cudakv.ScalePerTensor, 2, 3, 128)
	if err != nil {
		t.Fatal(err)
	}
	want := cudakv.Layout{Codec: cudakv.FP8E4M3, Scale: cudakv.ScalePerTensor, Slots: 2, Layers: 3, Tokens: 128, Heads: 1, HeadDim: 512}
	if latent != want {
		t.Errorf("latent = %+v, want %+v", latent, want)
	}
	want.HeadDim = 64
	if rope != want {
		t.Errorf("rope = %+v, want %+v", rope, want)
	}
	for _, tt := range []struct {
		m     cudakv.LatentLayout
		codec cudakv.Codec
		want  string
	}{
		{cudakv.LatentLayout{LatentDim: 0, RopeDim: 64}, cudakv.BF16, "c_kv: cudakv: kv layout: head dim 0"},
		{cudakv.LatentLayout{LatentDim: 512, RopeDim: 0}, cudakv.BF16, "k_pe: cudakv: kv layout: head dim 0"},
		{m, cudakv.FP8E4M3, "c_kv: cudakv: kv layout: codec fp8e4m3 with scale granularity none"},
	} {
		_, _, err := tt.m.Layouts(tt.codec, cudakv.NoScale, 1, 1, 1)
		if err == nil || !strings.HasPrefix(err.Error(), tt.want) {
			t.Errorf("%+v, %v: error %v, want prefix %q", tt.m, tt.codec, err, tt.want)
		}
	}
}

func TestPagedCacheLayout(t *testing.T) {
	pc, err := cudakv.NewTestPagedCache(1, 3, 2, 4, 5)
	if err != nil {
		t.Fatal(err)
	}
	want := cudakv.Layout{Codec: cudakv.FP32, Slots: 1, Layers: 1, Tokens: 20, Heads: 3, HeadDim: 2}
	if got := pc.Layout(); got != want {
		t.Errorf("Layout() = %+v, want %+v", got, want)
	}
	if got := pc.LayerBufferBytes(); got != 20*3*2*4 {
		t.Errorf("LayerBufferBytes() = %d, want %d", got, 20*3*2*4)
	}
}
