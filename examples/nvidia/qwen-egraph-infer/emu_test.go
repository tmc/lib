package main

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/egraph"
)

// qwenSources returns the text generateQwenMegakernels builds for the plan
// OptimizeAndCompileQwen extracts and for the same layer with no rewrite
// applied, by name.
func qwenSources(t *testing.T) map[string]string {
	t.Helper()
	cfg := DefaultQwenConfig()
	srcs := make(map[string]string)
	for name, rules := range map[string][]*egraph.Rewrite{"fused": qwenFusionRules(), "unfused": nil} {
		plan, err := qwenLayerPlan(rules)
		if err != nil {
			t.Fatal(err)
		}
		src, err := generateQwenMegakernels(plan, &cfg)
		if err != nil {
			t.Fatal(err)
		}
		srcs[name] = src
	}
	return srcs
}

// emuRun runs src under cudahostemu, skipping the test when there is no
// host compiler.
func emuRun(t *testing.T, src, launch string, bufs []cudahostemu.Buffer) map[string][]byte {
	t.Helper()
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skipf("cudahostemu: %v", err)
	}
	out, err := cudahostemu.Run(context.Background(), t.TempDir(), cudahostemu.Program{Source: src, Launch: launch, Buffers: bufs})
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func f32Bytes(v []float32) []byte {
	b := make([]byte, 4*len(v))
	for i, f := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(f))
	}
	return b
}

// rmsCase is one QwenRMSNorm launch: hidden elements, block threads.
type rmsCase struct{ hidden, block int }

// rmsCases are the Qwen2 hidden sizes (0.5B, 1.5B, 7B) and one that no
// block divides, at the 256 threads ForwardToken launches with, and one
// size at other multiples of 32: a single warp, three, and 32.
var rmsCases = []rmsCase{
	{896, 256}, {1536, 256}, {3584, 256}, {1001, 256},
	{3584, 32}, {3584, 96}, {3584, 1024},
}

const rmsEps = 1e-6

// rmsNormBad runs QwenRMSNorm from src for every case and returns, by
// case, the number of outputs that differ from the float64 reference by
// more than 1e-5 relative plus 1e-6.
func rmsNormBad(t *testing.T, src string, cases []rmsCase) []int {
	t.Helper()
	r := rand.New(rand.NewPCG(1, 2))
	var bufs []cudahostemu.Buffer
	var launch []string
	var want [][]float64
	for c, tt := range cases {
		x := make([]float32, tt.hidden)
		w := make([]float32, tt.hidden)
		var sumSq float64
		for i := range x {
			x[i] = float32(r.NormFloat64())
			w[i] = float32(0.5 + r.Float64())
			sumSq += float64(x[i]) * float64(x[i])
		}
		inv := 1 / math.Sqrt(sumSq/float64(tt.hidden)+rmsEps)
		ref := make([]float64, tt.hidden)
		for i := range ref {
			ref[i] = float64(x[i]) * float64(w[i]) * inv
		}
		want = append(want, ref)
		bufs = append(bufs,
			cudahostemu.Buffer{Name: fmt.Sprint("x", c), CType: "float", Data: f32Bytes(x)},
			cudahostemu.Buffer{Name: fmt.Sprint("w", c), CType: "float", Data: f32Bytes(w)},
			cudahostemu.Buffer{Name: fmt.Sprint("o", c), CType: "float", Data: cudahostemu.Poison(4 * tt.hidden)},
		)
		launch = append(launch, fmt.Sprintf("eg_emu_launch(dim3(1), dim3(%d), 0, QwenRMSNorm, x%d, w%d, o%d, %d, __uint_as_float(%#xu))",
			tt.block, c, c, c, tt.hidden, math.Float32bits(rmsEps)))
	}
	out := emuRun(t, src, strings.Join(launch, ";\n    "), bufs)
	bad := make([]int, len(cases))
	for c := range cases {
		got := out[fmt.Sprint("o", c)]
		for i, w := range want[c] {
			g := float64(math.Float32frombits(binary.LittleEndian.Uint32(got[4*i:])))
			if !(math.Abs(g-w) <= 1e-5*math.Abs(w)+1e-6) {
				bad[c]++
			}
		}
	}
	return bad
}

// TestQwenRMSNormHost runs QwenRMSNorm from both generated sources on the
// host against a float64 reference, at hidden sizes that need every warp
// of the block.
func TestQwenRMSNormHost(t *testing.T) {
	for name, src := range qwenSources(t) {
		for c, n := range rmsNormBad(t, src, rmsCases) {
			if n != 0 {
				t.Errorf("%s: hidden %d, block %d: %d of %d outputs differ from the reference", name, rmsCases[c].hidden, rmsCases[c].block, n, rmsCases[c].hidden)
			}
		}
	}
}

// TestQwenRMSNormHostMutants checks that TestQwenRMSNormHost sees each
// way the block reduction could go wrong: each mutant must fail every
// case it lists.
func TestQwenRMSNormHostMutants(t *testing.T) {
	const sum = "float sumSq = lane < blockDim.x / WARP_SIZE ? s_warpSumSq[lane] : 0.0f;"
	mutants := []struct {
		name, new string
		cases     []rmsCase
	}{
		// The reduction the kernel had: the variance of warp 0 alone.
		{"warp-0", "float sumSq = lane == 0 ? s_warpSumSq[0] : 0.0f;", []rmsCase{{896, 256}, {1536, 256}, {3584, 256}, {1001, 256}}},
		// The warp count of a 256-thread block, whatever the block.
		{"8-warps", "float sumSq = lane < 8 ? s_warpSumSq[lane] : 0.0f;", []rmsCase{{3584, 96}, {3584, 1024}}},
	}
	src := qwenSources(t)["fused"]
	if strings.Count(src, sum) != 1 {
		t.Fatalf("source does not contain %q once", sum)
	}
	for _, m := range mutants {
		for c, n := range rmsNormBad(t, strings.Replace(src, sum, m.new, 1), m.cases) {
			if n == 0 {
				t.Errorf("%s mutant passes at hidden %d, block %d", m.name, m.cases[c].hidden, m.cases[c].block)
			}
		}
	}
}
