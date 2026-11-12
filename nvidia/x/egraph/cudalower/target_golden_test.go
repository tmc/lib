package cudalower

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudadevicetable"
	"github.com/tmc/lib/nvidia/x/cudaroofline"
	"github.com/tmc/lib/nvidia/x/egraph"
)

var targetGoldenTargets = []string{
	"sm_80",
	"sm_89",
	"sm_90a",
	"sm_100a",
	"sm_103a",
	"sm_110a",
	"sm_120",
	"sm_121a",
}

type targetGoldenTerm struct {
	name  string
	out   DType
	build func() (*Builder, egraph.Id)
}

func targetGoldenCorpus() []targetGoldenTerm {
	return []targetGoldenTerm{
		{
			name: "llama_decode_gate_up",
			out:  BF16,
			build: func() (*Builder, egraph.Id) {
				b := NewBuilder()
				x := b.Input("x", F32, 4, 4096)
				norm := b.Cast(BF16, b.RMSNorm(x, b.Input("ffn_norm", F32, 4096), 4096, 1e-5))
				act := b.SwiGLU(b.MatMul(norm, b.Input("w_gu", BF16, 28672, 4096)))
				return b, act
			},
		},
		{
			name: "llama_decode_o_proj",
			out:  F32,
			build: func() (*Builder, egraph.Id) {
				b := NewBuilder()
				ao := b.Input("attn", BF16, 4, 4096)
				x := b.Input("x", F32, 4, 4096)
				hid := b.Map(MustLambda("(add $0 $1)"), b.MatMul(ao, b.Input("w_o", BF16, 4096, 4096)), x)
				return b, hid
			},
		},
		{
			name: "moe8_w13_bf16",
			out:  BF16,
			build: func() (*Builder, egraph.Id) {
				b := NewBuilder()
				x := b.Input("x", BF16, 16, 4096)
				w13 := b.Input("w13", BF16, 8, 8192, 4096)
				offsets := b.Input("offsets", I32, 9)
				rows := b.Input("rows", I32, 128)
				return b, b.SwiGLU(b.GroupedMatMul(x, w13, offsets, rows))
			},
		},
		{
			name: "moe8_w13_nvfp4",
			out:  BF16,
			build: func() (*Builder, egraph.Id) {
				b := NewBuilder()
				x := b.Input("x", BF16, 16, 4096)
				w13q := b.Input("w13_q", U8, 8, 8192, 2048)
				w13sf := b.Input("w13_sf", U8, 8, 8192, 256)
				w13gs := b.Input("w13_gs", F32, 8)
				w13 := b.NVFP4(w13q, w13sf, w13gs)
				offsets := b.Input("offsets", I32, 9)
				rows := b.Input("rows", I32, 128)
				return b, b.SwiGLU(b.GroupedMatMul(x, w13, offsets, rows))
			},
		},
		{
			name: "prefill_qkv_m128",
			out:  BF16,
			build: func() (*Builder, egraph.Id) {
				b := NewBuilder()
				x := b.Input("x", BF16, 128, 8192)
				w := b.Input("w_qkv", BF16, 2304, 8192)
				return b, b.MatMul(x, w)
			},
		},
		{
			name: "prefill_qkv_m512",
			out:  BF16,
			build: func() (*Builder, egraph.Id) {
				b := NewBuilder()
				x := b.Input("x", BF16, 512, 8192)
				w := b.Input("w_qkv", BF16, 2304, 8192)
				return b, b.MatMul(x, w)
			},
		},
	}
}

func targetCostConfig(target string) CostConfig {
	ceil, err := cudaroofline.LookupCeiling(target, cudaroofline.DeviceResident)
	if err != nil {
		ceil, err = cudaroofline.LookupCeiling(cudadevicetable.Normalize(target), cudaroofline.DeviceResident)
	}
	if err != nil {
		bw := 1000.0
		if p, ok := (CostConfig{Device: target, Ceiling: cudaroofline.Ceiling{Architecture: target}}).profile(); ok && p.MemoryGBps.Value > 0 {
			bw = float64(p.MemoryGBps.Value)
		}
		ceil = cudaroofline.Ceiling{
			Architecture:   target,
			Residency:      cudaroofline.DeviceResident,
			PeakMemoryGBps: bw,
		}
	}
	return CostConfig{
		Device:  target,
		Ceiling: ceil,
	}
}

// TestTargetGoldens pins the lowered and cost-scheduled CUDA translation unit
// emitted for each target in targetGoldenTargets across targetGoldenCorpus.
func TestTargetGoldens(t *testing.T) {
	corpus := targetGoldenCorpus()
	type exprEntry struct {
		term targetGoldenTerm
		expr *egraph.Expr
	}
	exprs := make([]exprEntry, len(corpus))
	for i, term := range corpus {
		b, root := term.build()
		expr, err := Optimize(b.G, root)
		if err != nil {
			t.Fatalf("optimize %s: %v", term.name, err)
		}
		exprs[i] = exprEntry{term: term, expr: expr}
	}

	var manifest strings.Builder
	for _, target := range targetGoldenTargets {
		cfg := targetCostConfig(target)
		for _, e := range exprs {
			relPath := filepath.Join("target", target, e.term.name+".cu")
			t.Run(target+"/"+e.term.name, func(t *testing.T) {
				plan, err := CompileFor(e.expr, e.term.name, e.term.out, target)
				if err != nil {
					t.Fatalf("CompileFor(%s, %s): %v", e.term.name, target, err)
				}
				if err := plan.SelectSchedules(cfg); err != nil {
					t.Fatalf("SelectSchedules(%s, %s): %v", e.term.name, target, err)
				}
				src, err := plan.Source()
				if err != nil {
					t.Fatalf("Source(%s, %s): %v", e.term.name, target, err)
				}
				checkGolden(t, relPath, src)
				sum := sha256.Sum256([]byte(src))
				fmt.Fprintf(&manifest, "%s  %s/%s.cu\n", hex.EncodeToString(sum[:]), target, e.term.name)
			})
		}
	}
	checkGolden(t, filepath.Join("target", "manifest.sha256"), manifest.String())
}

// productGoldenProducts are the products, with their SM counts, whose
// targets in targetGoldenTargets have several products: a target's own
// cost config has no SM count, so its goldens pin the choice made without
// one, and these pin each product's.
var productGoldenProducts = []string{
	"L4",
	"H100 SXM",
	"H200",
	"RTX 5090",
}

// TestProductGoldens pins the decode terms of targetGoldenCorpus lowered
// and cost-scheduled for each product in productGoldenProducts.
func TestProductGoldens(t *testing.T) {
	for _, product := range productGoldenProducts {
		prof, err := cudadevicetable.LookupProfile(product)
		if err != nil {
			t.Fatal(err)
		}
		if !prof.SMs.Known() || prof.SMs.Value < 1 {
			t.Fatalf("%s: no SM count", product)
		}
		// The product's own SM count with its target's ceiling: the
		// roofline tables lack some products.
		cfg := CostConfig{Device: "NVIDIA " + product, Ceiling: targetCostConfig(prof.Target).Ceiling}
		if c, err := cfg.norm(); err != nil || c.SMs != int(prof.SMs.Value) {
			t.Fatalf("%s: cost config SMs %d, %v; want %d", product, c.SMs, err, prof.SMs.Value)
		}
		dir := strings.ReplaceAll(strings.ToLower(product), " ", "_")
		for _, term := range targetGoldenCorpus() {
			if !strings.HasPrefix(term.name, "llama_decode_") {
				continue
			}
			t.Run(dir+"/"+term.name, func(t *testing.T) {
				b, root := term.build()
				expr, err := Optimize(b.G, root)
				if err != nil {
					t.Fatal(err)
				}
				plan, err := CompileFor(expr, term.name, term.out, prof.Target)
				if err != nil {
					t.Fatal(err)
				}
				if err := plan.SelectSchedules(cfg); err != nil {
					t.Fatal(err)
				}
				src, err := plan.Source()
				if err != nil {
					t.Fatal(err)
				}
				checkGolden(t, filepath.Join("product", dir, term.name+".cu"), src)
			})
		}
	}
}
