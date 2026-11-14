package qualify

import (
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

var describeNVCC = flag.String("qualify.nvcc", "", "nvcc to compile TestPlanDescriberGB10's decode plans with; empty skips it")

// llamaPost returns the post plan of a Llama decoder layer of hidden width
// h, attention width q and FFN width f over 4 rows, unfused, for the GB10:
// the o projection with its residual, the FFN RMSNorm, the gate-up and down
// projections and the next layer's RMSNorm.
func llamaPost(t *testing.T, h, q, f int) *cudalower.Plan {
	t.Helper()
	const rows = 4
	b := cudalower.NewBuilder()
	ao := b.Cast(cudalower.BF16, b.Input("attn", cudalower.F32, rows, q))
	hid := b.Map(cudalower.MustLambda("(add $0 $1)"), b.MatMul(ao, b.Input("w_o", cudalower.BF16, h, q)), b.Input("x", cudalower.F32, rows, h))
	norm := b.Cast(cudalower.BF16, b.RMSNorm(hid, b.Input("ffn_norm", cudalower.F32, h), h, 1e-5))
	act := b.SwiGLU(b.MatMul(norm, b.Input("w_gu", cudalower.BF16, 2*f, h)))
	out := b.Map(cudalower.MustLambda("(add $0 $1)"), b.MatMul(act, b.Input("w_down", cudalower.BF16, h, f)), hid)
	e, err := cudalower.Optimize(b.G, b.Cast(cudalower.BF16, b.RMSNorm(out, b.Input("next_norm", cudalower.F32, h), h, 1e-5)))
	if err != nil {
		t.Fatal(err)
	}
	p, err := cudalower.CompileFor(e, "llama_post", cudalower.BF16, "sm_121a")
	if err != nil {
		t.Fatal(err)
	}
	if err := p.UseSMs(48); err != nil {
		t.Fatal(err)
	}
	return p
}

// compiledResources compiles p with nvcc for sm_121a, every launcher's
// address taken so each template instantiation it names is compiled, and
// returns the resources of its entry points.
func compiledResources(t *testing.T, p *cudalower.Plan) map[string]cudalower.Resources {
	t.Helper()
	src, err := p.Source()
	if err != nil {
		t.Fatal(err)
	}
	var keep strings.Builder
	for i, k := range p.Kernels {
		l, err := k.Launch()
		if err != nil {
			t.Fatal(err)
		}
		name, _, _ := strings.Cut(l.Kernel, "<")
		if k.Row != nil {
			name = k.Row.Name
		}
		fmt.Fprintf(&keep, "void* eg_keep_%d = (void*)&%s_launch;\n", i, name)
	}
	dir := t.TempDir()
	in, out := filepath.Join(dir, "plan.cu"), filepath.Join(dir, "plan.cubin")
	if err := os.WriteFile(in, []byte(src+keep.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	if b, err := exec.Command(*describeNVCC, "-cubin", "-std=c++20", "-O3", "-arch=sm_121a", "-o", out, in).CombinedOutput(); err != nil {
		t.Fatalf("nvcc: %v\n%s", err, b)
	}
	cubin, err := os.ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}
	res, err := cudalower.CubinResources(cubin)
	if err != nil {
		t.Fatal(err)
	}
	return res
}

// TestPlanDescriberGB10 prices the first two steps of the decode plans
// of Llama 3.1 8B and 3.2 1B, the o projection and the FFN RMSNorm, as
// nvcc compiles them, with kernelrank on the GB10's device record and the
// model of kernelrank's TestStagedGB10 (no fitted rates, a launch floor of
// zero): one after the other confined to all 48 SMs, and staged on 24+24,
// 8+40 and 16+32 SMs over 2 and 4 microbatches. It logs each price or the
// reason it is declined, and asserts only that every candidate is
// described.
func TestPlanDescriberGB10(t *testing.T) {
	if *describeNVCC == "" {
		t.Skip("set -qualify.nvcc to compile the decode plans")
	}
	dev := gb10Device(t)
	d := kernelrank.Decision{Device: dev, Boundary: kernelrank.Boundary{Kind: kernelrank.DeviceSpan}}
	m := &kernelrank.Model{Product: dev.Product,
		LaunchFloor: kernelrank.Rate{NsPerUnit: 0, Basis: kernelrank.CorpusFit, Note: "zero; candidates compared launch alike"}}
	for _, tt := range []struct {
		name    string
		h, q, f int
	}{
		{"llama 8B", 4096, 4096, 14336},
		{"llama 1B", 2048, 2048, 8192},
	} {
		t.Run(tt.name, func(t *testing.T) {
			p := llamaPost(t, tt.h, tt.q, tt.f)
			p.Kernels = p.Kernels[:2]
			var a, b int
			pools := func(s cudalower.Staging) ([]int, error) {
				if s.IsZero() {
					return []int{48}, nil
				}
				return []int{a, b}, nil
			}
			describe := PlanDescriber(compiledResources(t, p), pools)
			whole, err := KernelrankCandidate(StructuralBeamCandidate{Name: "whole device", Plan: p}, describe)
			if err != nil {
				t.Fatal(err)
			}
			for _, l := range whole.Launches {
				t.Logf("%s: grid %v block %v, %d registers, %d static shared, %d frame, %d code bytes; work %+v",
					l.Kernel, l.Grid, l.Block, *l.Registers, *l.StaticShared, *l.FrameBytes, *l.CodeBytes, *l.Work)
			}
			pw, err := m.Price(d, whole)
			t.Logf("whole device on 48 SMs: %v, %v", pw, err)
			for _, sp := range [][2]int{{24, 24}, {8, 40}, {16, 32}} {
				a, b = sp[0], sp[1]
				for _, mb := range []int{2, 4} {
					s := cudalower.Staging{Segments: []cudalower.Segment{{Steps: []int{0}, Groups: 1}, {Steps: []int{1}, Groups: 1}}, Microbatches: mb}
					c, err := KernelrankCandidate(StructuralBeamCandidate{Name: fmt.Sprintf("staged x%d on %d+%d", mb, a, b), Plan: p, Staging: s}, describe)
					if err != nil {
						t.Fatal(err)
					}
					ps, err := m.Price(d, c)
					v := kernelrank.Predictor(m.Predict).Ranker(0)(d, whole, c)
					t.Logf("%s: %v, %v; whole against it: %v ratio %.4f", c.Name, ps, err, v.Call, v.Ratio)
				}
			}
		})
	}
}
