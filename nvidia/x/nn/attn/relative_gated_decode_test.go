package attn_test

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/nn/attn"
)

func ExampleRelativeGatedDecode() {
	cfg := attn.RelativeGatedDecode{NumHeads: 24, KVHeads: 8, Window: 1024, Scale: 1 / float32(math.Sqrt(128))}
	p, err := cfg.Plan()
	if err != nil {
		panic(err)
	}
	fmt.Println(p.Partial.Geometry.Grid, p.Merge.Geometry.Grid)
	fmt.Println(p.PartialElements, p.LogSumElements)
	// Output:
	// [24 9 1] [24 1 1]
	// 27648 216
}

func TestRelativeGatedDecodePlan(t *testing.T) {
	for _, tt := range []struct {
		window int
		splits uint32
	}{
		{1, 1}, {128, 2}, {129, 2}, {130, 3}, {1024, 9}, {1921, 16},
	} {
		t.Run(fmt.Sprint(tt.window), func(t *testing.T) {
			cfg := attn.RelativeGatedDecode{NumHeads: 6, KVHeads: 2, Window: tt.window, Scale: 0.25}
			p, err := cfg.Plan()
			if err != nil {
				t.Fatal(err)
			}
			if p.Partial.Geometry.Grid != [3]uint32{6, tt.splits, 1} ||
				p.Merge.Geometry.Grid != [3]uint32{6, 1, 1} ||
				p.Partial.Geometry.Block != [3]uint32{128, 1, 1} ||
				p.Merge.Geometry.Block != p.Partial.Geometry.Block {
				t.Fatalf("wrong launch geometry: %+v", p)
			}
			if p.PartialElements != int(tt.splits)*6*128 || p.LogSumElements != int(tt.splits)*6 {
				t.Fatalf("wrong scratch element count: %+v", p)
			}
			src, err := cfg.CUDA()
			if err != nil {
				t.Fatal(err)
			}
			for _, s := range []string{
				"dim = 128, heads = 6, kv_heads = 2;",
				fmt.Sprintf("window = %d, splits = %d;", tt.window, tt.splits),
				"scale = 2.5e-01f;",
				"void " + p.Partial.Entry + "(",
				"void " + p.Merge.Entry + "(",
			} {
				if !strings.Contains(src, s) {
					t.Errorf("missing CUDA source %q", s)
				}
			}
		})
	}
}

func TestRelativeGatedDecodeErrors(t *testing.T) {
	for _, tt := range []struct {
		name string
		edit func(*attn.RelativeGatedDecode)
	}{
		{"zero window", func(a *attn.RelativeGatedDecode) { a.Window = 0 }},
		{"large window", func(a *attn.RelativeGatedDecode) { a.Window = 1922 }},
		{"zero kv heads", func(a *attn.RelativeGatedDecode) { a.KVHeads = 0 }},
		{"fractional head groups", func(a *attn.RelativeGatedDecode) { a.NumHeads = 7 }},
		{"head index overflow", func(a *attn.RelativeGatedDecode) { a.NumHeads = 1 << 26 }},
		{"ring index overflow", func(a *attn.RelativeGatedDecode) { a.NumHeads, a.KVHeads = 16384, 16384 }},
		{"zero scale", func(a *attn.RelativeGatedDecode) { a.Scale = 0 }},
		{"nonfinite scale", func(a *attn.RelativeGatedDecode) { a.Scale = float32(math.NaN()) }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			cfg := attn.RelativeGatedDecode{NumHeads: 8, KVHeads: 4, Window: 1024, Scale: 0.25}
			tt.edit(&cfg)
			if _, err := cfg.Plan(); err == nil {
				t.Error("Plan accepted invalid config")
			}
			if _, err := cfg.CUDA(); err == nil {
				t.Error("CUDA accepted invalid config")
			}
		})
	}
}

func TestRelativeGatedDecodeCompiles(t *testing.T) {
	target := cudatest.RequireNVRTCArch(t, 8, 0, "")
	cfg := attn.RelativeGatedDecode{NumHeads: 24, KVHeads: 8, Window: 1024, Scale: 0.08838834764831845}
	src, err := cfg.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := cudatest.CompileSourceTarget(src, target); err != nil {
		t.Fatal(err)
	}
}
