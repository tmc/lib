package cudalower

import (
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudadtype"
	"github.com/tmc/lib/nvidia/x/egraph"
)

// checkFP8Rows checks out and scale, rows of d values quantized per row,
// against y computed directly in float64: scale must be max(amax(y), 1e-12)/448
// and each code must be y·448/m rounded to E4M3, within half a step.
//
// y32 is y evaluated in float32 in the kernel's order. Quantized as the kernel
// does, it must give out's codes exactly, except where a different
// summation order or a fused multiply-add moved a value across a rounding
// boundary: at most one value in a thousand, by one step. The scale may
// differ by the same few units in the last place.
func checkFP8Rows(t *testing.T, name string, d int, y [][]float64, y32 [][]float32, out, scale []float64) {
	t.Helper()
	off := 0
	for r, row := range y32 {
		var amax float32
		for _, v := range row {
			amax = max(amax, float32(math.Abs(float64(v))))
		}
		m := max(amax, 1e-12)
		inv := float32(448) / m
		for c, v := range row {
			want := float64(cudadtype.E4M3frombits(cudadtype.E4M3bits(v * inv)))
			if got := out[r*d+c]; got != want {
				if math.Abs(got-want) > math.Abs(want)/8+1.0/512 {
					t.Errorf("%s: out[%d,%d] = %g, float32 order gives %g", name, r, c, got, want)
				}
				off++
			}
		}
		if want := float64(m * (1 / float32(448))); math.Abs(scale[r]-want) > 1e-6*want {
			t.Errorf("%s: scale[%d] = %g, float32 order gives %g", name, r, scale[r], want)
		}
	}
	if total := len(y32) * d; off*1000 > total {
		t.Errorf("%s: %d of %d codes differ from the float32 order", name, off, total)
	}
	bad := 0
	for r, row := range y {
		m := 1e-12
		for _, v := range row {
			m = math.Max(m, math.Abs(v))
		}
		if want := m / 448; math.Abs(scale[r]-want) > 1e-5*want {
			t.Errorf("%s: scale[%d] = %g, want %g", name, r, scale[r], want)
		}
		for c, v := range row {
			want := v * 448 / m
			if got := out[r*d+c]; math.Abs(got-want) > math.Abs(want)/16+1.0/1024 {
				if bad < 3 {
					t.Errorf("%s: out[%d,%d] = %g, want %g", name, r, c, got, want)
				}
				bad++
			}
		}
	}
	if bad > 0 {
		t.Errorf("%s: %d values outside half an E4M3 step", name, bad)
	}
}

func TestAddRMSNormFP8(t *testing.T) {
	for _, d := range []int{256, 2048} {
		for _, dequant := range []bool{false, true} {
			t.Run(fmt.Sprintf("d%d/dequant%t", d, dequant), func(t *testing.T) {
				parallelTest(t)
				const rows, eps = 5, 1e-5
				k, err := AddRMSNormFP8("add_rmsnorm_fp8", d, eps, dequant)
				if err != nil {
					t.Fatal(err)
				}
				r := rand.New(rand.NewPCG(uint64(d), 1))
				bufs := map[string]typed{
					"x": {F32, randVals(r, rows*d, 1)}, "res": {F32, randVals(r, rows*d, 2)},
					"w":     {BF16, randVals(r, d, 0.5)},
					"x_out": {F32, make([]float64, rows*d)}, "out": {E4M3, make([]float64, rows*d)},
					"scale": {F32, make([]float64, rows)},
				}
				// An outlier column makes amax a single element.
				bufs["x"].vals[3*d+7] = 40
				if dequant {
					bufs["res_x_scale"] = typed{F32, randVals(r, rows, 0.1)}
					bufs["res_w_scale"] = typed{F32, randVals(r, d, 0.1)}
				}
				got, want := runRowKernel(t, k, rows, bufs)
				for _, o := range k.Outputs {
					agree(t, o.Name, o.DType, got[o.Name], want[o.Name])
				}
				at := func(name string, i int) float64 { return float64(float32(bufs[name].vals[i])) }
				at32 := func(name string, i int) float32 { return float32(bufs[name].vals[i]) }
				y := make([][]float64, rows)
				y32 := make([][]float32, rows)
				for row := range y {
					h := make([]float64, d)
					h32 := make([]float32, d)
					var ss, ss32 float64
					for c := range h {
						res, res32 := at("res", row*d+c), at32("res", row*d+c)
						if dequant {
							res *= at("res_x_scale", row) * at("res_w_scale", c)
							res32 = res32 * at32("res_x_scale", row) * at32("res_w_scale", c)
						}
						h[c] = at("x", row*d+c) + res
						h32[c] = at32("x", row*d+c) + res32
						ss += h[c] * h[c]
						ss32 += float64(h32[c] * h32[c])
						// One rounding may differ: the kernel may fuse the multiply and add.
						if g := got["x_out"][row*d+c]; math.Abs(g-float64(h32[c])) > 1e-6*math.Abs(float64(h32[c])) {
							t.Fatalf("x_out[%d,%d] = %g, want %g", row, c, g, h32[c])
						}
					}
					inv := 1 / math.Sqrt(ss/float64(d)+eps)
					rs32 := float32(1 / math.Sqrt(float64(float32(ss32)/float32(d)+eps)))
					y[row] = make([]float64, d)
					y32[row] = make([]float32, d)
					for c := range h {
						w := BF16.Round(float32(bufs["w"].vals[c]))
						y[row][c] = h[c] * inv * float64(w)
						y32[row][c] = h32[c] * (rs32 * w)
					}
				}
				checkFP8Rows(t, "emulated", d, y, y32, got["out"], got["scale"])
			})
		}
	}
}

func TestSwiGLUFP8(t *testing.T) {
	for _, inter := range []int{512, 8192} {
		for _, dequant := range []bool{false, true} {
			t.Run(fmt.Sprintf("inter%d/dequant%t", inter, dequant), func(t *testing.T) {
				parallelTest(t)
				const rows = 3
				k, err := SwiGLUFP8("swiglu_fp8", inter, dequant)
				if err != nil {
					t.Fatal(err)
				}
				r := rand.New(rand.NewPCG(uint64(inter), 2))
				bufs := map[string]typed{
					"gu":  {F32, randVals(r, rows*2*inter, 3)},
					"out": {E4M3, make([]float64, rows*inter)}, "scale": {F32, make([]float64, rows)},
				}
				// Row 1 is zero: its scale is the 1e-12 floor over 448.
				clear(bufs["gu"].vals[2*inter : 4*inter])
				if dequant {
					bufs["x_scale"] = typed{F32, randVals(r, rows, 0.5)}
					bufs["w_scale"] = typed{F32, randVals(r, 2*inter, 0.5)}
				}
				got, want := runRowKernel(t, k, rows, bufs)
				for _, o := range k.Outputs {
					agree(t, o.Name, o.DType, got[o.Name], want[o.Name])
				}
				at := func(name string, i int) float64 { return float64(float32(bufs[name].vals[i])) }
				at32 := func(name string, i int) float32 { return float32(bufs[name].vals[i]) }
				y := make([][]float64, rows)
				y32 := make([][]float32, rows)
				for row := range y {
					y[row] = make([]float64, inter)
					y32[row] = make([]float32, inter)
					for c := range y[row] {
						g, u := at("gu", row*2*inter+c), at("gu", row*2*inter+inter+c)
						g32, u32 := at32("gu", row*2*inter+c), at32("gu", row*2*inter+inter+c)
						if dequant {
							g *= at("x_scale", row) * at("w_scale", c)
							u *= at("x_scale", row) * at("w_scale", inter+c)
							g32 *= at32("x_scale", row) * at32("w_scale", c)
							u32 *= at32("x_scale", row) * at32("w_scale", inter+c)
						}
						y[row][c] = g / (1 + math.Exp(-g)) * u
						y32[row][c] = g32 / (1 + float32(math.Exp(float64(-g32)))) * u32
					}
				}
				checkFP8Rows(t, "emulated", inter, y, y32, got["out"], got["scale"])
			})
		}
	}
}

func TestLowerFP8Epilogue(t *testing.T) {
	leaf := func(op string, data any) *egraph.Expr { return &egraph.Expr{Op: op, Data: data} }
	norm := &egraph.Expr{Op: "fused_add_rmsnorm_fp8", Children: []*egraph.Expr{leaf("h", "h"), leaf("r", "r"), leaf("w", "w"), leaf("1e-06", 1e-6)}}
	k, err := LowerFP8Epilogue(norm, "norm", 2048)
	if err != nil {
		t.Fatal(err)
	}
	want, err := AddRMSNormFP8("norm", 2048, 1e-6, false)
	if err != nil {
		t.Fatal(err)
	}
	if a, b := mustCUDA(t, k), mustCUDA(t, want); a != b {
		t.Errorf("LowerFP8Epilogue(%s) differs from AddRMSNormFP8", norm)
	}
	swiglu := &egraph.Expr{Op: "fused_swiglu_fp8", Children: []*egraph.Expr{leaf("gu", "gu")}}
	if k, err = LowerFP8Epilogue(swiglu, "act", 8192); err != nil {
		t.Fatal(err)
	}
	if want, err = SwiGLUFP8("act", 8192, false); err != nil {
		t.Fatal(err)
	}
	if a, b := mustCUDA(t, k), mustCUDA(t, want); a != b {
		t.Errorf("LowerFP8Epilogue(%s) differs from SwiGLUFP8", swiglu)
	}
	for _, e := range []*egraph.Expr{
		nil,
		{Op: "quant_fp8", Children: []*egraph.Expr{leaf("x", "x")}},
		{Op: "fused_attention_combine_fp8", Children: []*egraph.Expr{leaf("p", "p"), leaf("lse", "lse")}},
		{Op: "fused_add_rmsnorm_fp8", Children: norm.Children[:3]},
		{Op: "fused_add_rmsnorm_fp8", Children: []*egraph.Expr{leaf("h", "h"), leaf("r", "r"), leaf("w", "w"), leaf("eps", "eps")}},
		{Op: "fused_add_rmsnorm_fp8", Children: []*egraph.Expr{leaf("h", "h"), leaf("r", "r"), leaf("w", "w"), leaf("0", 0.0)}},
	} {
		if _, err := LowerFP8Epilogue(e, "bad", 2048); err == nil {
			t.Errorf("LowerFP8Epilogue(%v) succeeded", e)
		}
	}
}

func mustCUDA(t *testing.T, k RowKernel) string {
	t.Helper()
	src, err := k.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	return src
}

func TestRowKernelScalarOutputErrors(t *testing.T) {
	base, err := AddRMSNormFP8("norm", 256, 1e-5, false)
	if err != nil {
		t.Fatal(err)
	}
	scale := len(base.Outputs) - 1
	for name, mutate := range map[string]func(*RowKernel){
		"bf16":    func(k *RowKernel) { k.Outputs[scale].DType = BF16 },
		"vector":  func(k *RowKernel) { k.Outputs[scale].Value = "y" },
		"grouped": func(k *RowKernel) { k.Outputs[scale].Group = 2 },
		"indexed": func(k *RowKernel) { k.Outputs[scale].Index, k.Outputs[scale].IndexDType = "idx", I32 },
		"cluster": func(k *RowKernel) { k.D, k.Cluster = 2048, true },
		"slots":   func(k *RowKernel) { k.Slots = 2 },
	} {
		k := base
		k.Outputs = append([]RowTensor(nil), base.Outputs...)
		mutate(&k)
		if _, err := k.CUDA(); err == nil || !strings.Contains(err.Error(), "scale") {
			t.Errorf("%s: CUDA error = %v, want one naming the scale output", name, err)
		}
	}
	if _, err := AddRMSNormFP8("norm", 256, 0, false); err == nil {
		t.Error("AddRMSNormFP8 with eps 0 succeeded")
	}
	if _, err := SwiGLUFP8("act", 96, false); err == nil {
		t.Error("SwiGLUFP8 with inter 96 succeeded")
	}
}

func ExampleAddRMSNormFP8() {
	// The pre-attention norm of Llama-3.2-1B: rows of 2048, eps 1e-5.
	k, err := AddRMSNormFP8("attn_norm_fp8", 2048, 1e-5, false)
	if err != nil {
		fmt.Println(err)
		return
	}
	grid, block := k.Grid(4)
	for _, o := range k.Outputs {
		fmt.Println(o.Name, o.DType)
	}
	fmt.Println(grid, block)
	// Output:
	// x_out f32
	// out e4m3
	// scale f32
	// [4 1 1] [256 1 1]
}
