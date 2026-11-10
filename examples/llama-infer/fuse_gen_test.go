//go:build !tpu

package main

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudadtype"
	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/cudaroofline"
	"github.com/tmc/lib/nvidia/x/egraph"
	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
)

// The tests in this file generate the fused FP8 epilogue kernels from
// unfused terms, by egraph.EpilogueFP8Rules and egraph.EpilogueCost on the
// L4 ceiling and cudalower.LowerFP8Epilogue, and run them beside
// ServeRMSNormFP8 and ServeSwiGLUFP8, cut from serve.cu, under cudahostemu.
// Each thread runs as a host thread with emulated shuffles and barriers, at
// the block sizes serving launches. Without __CUDA_ARCH__ serve.cu rounds
// to E4M3 with tofp8 and the generated kernels with the emulated
// cvt.rn.satfinite; both round to nearest even and saturate to 448.
//
// The kernels sum the row in different orders, so a code may differ by one
// step where a value lies on a rounding boundary. Parity is: the same
// residual sums, scales within a few units in the last place, and at most
// one code in a thousand one step apart. Device execution, NVRTC
// compilation and timing are native gates (see the lane 15 runbook).

// serveFP8Funcs are the serve.cu definitions the two kernels use, by the text
// that starts each one.
var serveFP8Funcs = []string{
	"__device__ __forceinline__ float bf(",
	"__device__ __forceinline__ float warp_sum(",
	"__device__ __forceinline__ float warp_max(",
	"__device__ __forceinline__ float block_sum(",
	"__device__ __forceinline__ float block_max(",
	"__device__ __forceinline__ fp8 tofp8(",
	"__device__ __forceinline__ unsigned short pack_fp8x2(",
	"__device__ __forceinline__ unsigned pack_fp8x4(",
	"__device__ __forceinline__ float smooth_x(",
	"__device__ __forceinline__ float4 swiglu_fp8_4(",
	"__device__ __forceinline__ void swiglu_fp8_wide(",
	`extern "C" __global__ void ServeRMSNormFP8(`,
	`extern "C" __global__ void ServeSwiGLUFP8(`,
}

const serveFP8Prelude = `#define WARP 32
#define FULL 0xffffffffu
#define SERVE_IKET_BEGIN(id)
#define SERVE_IKET_END()
#define SERVE_IKET_SUB_BEGIN(id)
#define SERVE_IKET_SUB_END()
#define SERVE_IKET_SUB_PAYLOAD(id, val)
#define SERVE_PDL_WAIT()
#define SERVE_PDL_LAUNCH_DEPENDENTS()
#define SERVE_PDL_PREFETCH(p)
typedef unsigned short bf16;
typedef unsigned char fp8;
`

func serveFP8Source(t *testing.T) string {
	t.Helper()
	src, err := os.ReadFile("serve.cu")
	if err != nil {
		t.Fatal(err)
	}
	var b strings.Builder
	b.WriteString(serveFP8Prelude)
	for _, sig := range serveFP8Funcs {
		f, err := cutCUDAFunc(string(src), sig)
		if err != nil {
			t.Fatal(err)
		}
		b.WriteString(f)
		b.WriteString("\n")
	}
	return b.String()
}

func emuRun(t *testing.T, p cudahostemu.Program) map[string][]byte {
	t.Helper()
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skipf("cudahostemu: %v", err)
	}
	out, err := cudahostemu.Run(context.Background(), t.TempDir(), p)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func f32Buf(v []float32) []byte {
	b := make([]byte, 4*len(v))
	for i, f := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(f))
	}
	return b
}

func bufF32(b []byte) []float32 {
	v := make([]float32, len(b)/4)
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return v
}

func bf16Buf(v []float32) []byte {
	b := make([]byte, 2*len(v))
	for i, f := range v {
		binary.LittleEndian.PutUint16(b[2*i:], cudadtype.BF16bits(f))
	}
	return b
}

func normals(r *rand.Rand, n int, scale float64) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(r.NormFloat64() * scale)
	}
	return v
}

func fill(n int, f float32) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = f
	}
	return v
}

// generateFP8Epilogue saturates root with the FP8 epilogue rules, extracts
// it on the L4 ceiling, checks that the fused operator won, and lowers it.
func generateFP8Epilogue(t *testing.T, g *egraph.EGraph, root egraph.Id, leaves map[string]egraph.EpilogueTensor, op, name string, d int) cudalower.RowKernel {
	t.Helper()
	if _, err := egraph.SaturateWithReport(g, egraph.EpilogueFP8Rules(), egraph.SaturationOptions{}); err != nil {
		t.Fatal(err)
	}
	l4, err := cudaroofline.LookupDeviceCeiling("NVIDIA L4", cudaroofline.DeviceResident)
	if err != nil {
		t.Fatal(err)
	}
	cost, err := egraph.NewEpilogueCost(g, cudaroofline.NewModelWithCeiling(l4), 2000, 2, leaves)
	if err != nil {
		t.Fatal(err)
	}
	best, _, err := egraph.ExtractBest(g, root, cost)
	if err != nil {
		t.Fatal(err)
	}
	if best.Op != op {
		t.Fatalf("extracted %s, want %s", best, op)
	}
	k, err := cudalower.LowerFP8Epilogue(best, name, d)
	if err != nil {
		t.Fatal(err)
	}
	return k
}

// rowLaunch is the emulator launch of k over rows with args in parameter order.
func rowLaunch(k cudalower.RowKernel, rows int, args ...string) string {
	grid, block := k.Grid(rows)
	return fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(%d), 0, %s, %d, %s)", grid[0], block[0], k.Name, rows, strings.Join(args, ", "))
}

func rowSource(t *testing.T, k cudalower.RowKernel) string {
	t.Helper()
	src, err := k.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	return cudalower.Prelude + "\n" + src
}

// fp8Schedules are the schedules the generated kernels are checked in: the
// plain kernel (one CTA per row), and on targets with clusters the 8-CTA
// cluster kernel and the wide kernel the launcher runs above ClusterMaxRows.
var fp8Schedules = []string{"plain", "cluster", "wide"}

// scheduleProgram returns the source and emulator launch that run k over
// rows in schedule, with args in parameter order. The cluster and wide
// schedules go through k's launcher, which chooses between them by rows.
func scheduleProgram(t *testing.T, k cudalower.RowKernel, schedule string, rows int, args ...string) (src, launch string) {
	t.Helper()
	if schedule == "plain" {
		return rowSource(t, k), rowLaunch(k, rows, args...)
	}
	k.Cluster = true
	if schedule == "wide" {
		k.ClusterMaxRows = rows - 1
	}
	if want := k.Name + "_" + schedule; k.Launch(rows).Kernel != want {
		t.Fatalf("launcher runs %s over %d rows, want %s", k.Launch(rows).Kernel, rows, want)
	}
	l, err := k.Launcher()
	if err != nil {
		t.Fatal(err)
	}
	return rowSource(t, k) + l, fmt.Sprintf("%s_launch(%d, %s, nullptr)", k.Name, rows, strings.Join(args, ", "))
}

// fp8Mismatch compares a generated kernel's E4M3 rows and per-row scales
// with serve.cu's and describes the first departure from parity, or returns
// "". It also returns how many codes differ and the largest difference of
// the dequantized values.
func fp8Mismatch(d int, gotCodes, wantCodes []byte, gotScale, wantScale []float32) (msg string, off int, maxAbs float64) {
	for r := range wantScale {
		if !(math.Abs(float64(gotScale[r]-wantScale[r])) <= 1e-6*float64(wantScale[r])) {
			return fmt.Sprintf("scale[%d] = %g, serve.cu %g", r, gotScale[r], wantScale[r]), 0, 0
		}
	}
	for i, w := range wantCodes {
		g := gotCodes[i]
		r := i / d
		deq := math.Abs(float64(cudadtype.E4M3frombits(g))*float64(gotScale[r]) - float64(cudadtype.E4M3frombits(w))*float64(wantScale[r]))
		maxAbs = max(maxAbs, deq)
		if g == w {
			continue
		}
		off++
		if g&0x80 != w&0x80 || int(g&0x7f)-int(w&0x7f) > 1 || int(w&0x7f)-int(g&0x7f) > 1 {
			return fmt.Sprintf("code %d (row %d) = %#02x, serve.cu %#02x", i, r, g, w), off, maxAbs
		}
	}
	if off*1000 > len(wantCodes) {
		return fmt.Sprintf("%d of %d codes differ from serve.cu", off, len(wantCodes)), off, maxAbs
	}
	return "", off, maxAbs
}

// residualMismatch compares the residual sums, which both kernels compute
// with the same operations; a fused multiply-add may round once less.
func residualMismatch(got, want []float32) string {
	for i := range want {
		if !(math.Abs(float64(got[i]-want[i])) <= 1e-6*math.Abs(float64(want[i]))) {
			return fmt.Sprintf("x_out[%d] = %g, serve.cu x = %g", i, got[i], want[i])
		}
	}
	return ""
}

// runServeRMSNormFP8 runs serve.cu's ServeRMSNormFP8 with no row map, no
// slots and no smoothing, and returns the updated x, the codes and scales.
func runServeRMSNormFP8(t *testing.T, src string, rows, hidden int, eps float32, x, res, rx, rw, w []float32) (xo []float32, codes []byte, scale []float32) {
	t.Helper()
	out := emuRun(t, cudahostemu.Program{
		Source: src,
		Launch: fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(%d), 0, ServeRMSNormFP8, x, (const int*)nullptr, (const int*)nullptr, res, rx, rw, w, 0.0f, out, scale, %d, %s)",
			rows, hidden/8, hidden, fmt.Sprintf("%.9gf", eps)),
		Buffers: []cudahostemu.Buffer{
			{Name: "x", CType: "float", Data: f32Buf(x)},
			{Name: "res", CType: "float", Data: f32Buf(res)},
			{Name: "rx", CType: "float", Data: f32Buf(rx)},
			{Name: "rw", CType: "float", Data: f32Buf(rw)},
			{Name: "w", CType: "unsigned short", Data: bf16Buf(w)},
			{Name: "out", CType: "unsigned char", Data: cudahostemu.Poison(rows * hidden)},
			{Name: "scale", CType: "float", Data: cudahostemu.Poison(4 * rows)},
		},
	})
	return bufF32(out["x"]), out["out"], bufF32(out["scale"])
}

func runServeSwiGLUFP8(t *testing.T, src string, rows, inter int, gu, xs, ws []float32) (codes []byte, scale []float32) {
	t.Helper()
	out := emuRun(t, cudahostemu.Program{
		Source: src,
		Launch: fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(%d), 0, ServeSwiGLUFP8, gu, (const int*)nullptr, xs, ws, out, scale, %d)",
			rows, serveSwiGLUFP8Threads(inter), inter),
		Buffers: []cudahostemu.Buffer{
			{Name: "gu", CType: "float", Data: f32Buf(gu)},
			{Name: "xs", CType: "float", Data: f32Buf(xs)},
			{Name: "ws", CType: "float", Data: f32Buf(ws)},
			{Name: "out", CType: "unsigned char", Data: cudahostemu.Poison(rows * inter)},
			{Name: "scale", CType: "float", Data: cudahostemu.Poison(4 * rows)},
		},
	})
	return out["out"], bufF32(out["scale"])
}

type rmsNormFP8Inputs struct {
	rows, hidden   int
	eps            float32
	x, res, rx, rw []float32
	w              []float32
	dequant        bool
	generated      cudalower.RowKernel
}

func newRMSNormFP8Inputs(t *testing.T, dequant bool) rmsNormFP8Inputs {
	const rows, hidden, eps = 4, llama1BHidden, 1e-5
	r := rand.New(rand.NewPCG(15, 1))
	in := rmsNormFP8Inputs{rows: rows, hidden: hidden, eps: eps, dequant: dequant,
		x: normals(r, rows*hidden, 1), res: normals(r, rows*hidden, 2), w: normals(r, hidden, 0.5),
		rx: fill(rows, 1), rw: fill(hidden, 1)}
	in.x[2*hidden+5] = 60 // an outlier sets row 2's scale
	if dequant {
		in.rx, in.rw = normals(r, rows, 0.1), normals(r, hidden, 0.1)
		k, err := cudalower.AddRMSNormFP8("gen_add_rmsnorm_fp8", hidden, eps, true)
		if err != nil {
			t.Fatal(err)
		}
		in.generated = k
	} else {
		g := egraph.New()
		leafID := func(v any) egraph.Id { return g.Add(egraph.NewLeaf(v)) }
		sum := g.Add(egraph.NewNode("add", leafID("h"), leafID("r")))
		root := g.Add(egraph.NewNode("quant_fp8", g.Add(egraph.NewNode("rmsnorm", sum, leafID("w"), leafID(float32(eps))))))
		row := egraph.EpilogueTensor{Shape: []int{rows, hidden}, ElemBytes: 4}
		in.generated = generateFP8Epilogue(t, g, root, map[string]egraph.EpilogueTensor{
			"h": row, "r": row, "w": {Shape: []int{hidden}, ElemBytes: 2},
		}, "fused_add_rmsnorm_fp8", "gen_add_rmsnorm_fp8", hidden)
	}
	return in
}

func (in rmsNormFP8Inputs) runGenerated(t *testing.T, schedule string) (xo []float32, codes []byte, scale []float32) {
	t.Helper()
	args := []string{"x", "res", "w", "x_out", "out", "scale"}
	bufs := []cudahostemu.Buffer{
		{Name: "x", CType: "float", Data: f32Buf(in.x)},
		{Name: "res", CType: "float", Data: f32Buf(in.res)},
		{Name: "w", CType: "uint16_t", Data: bf16Buf(in.w)},
		{Name: "x_out", CType: "float", Data: cudahostemu.Poison(4 * in.rows * in.hidden)},
		{Name: "out", CType: "uint8_t", Data: cudahostemu.Poison(in.rows * in.hidden)},
		{Name: "scale", CType: "float", Data: cudahostemu.Poison(4 * in.rows)},
	}
	if in.dequant {
		args = []string{"x", "res", "res_x_scale", "res_w_scale", "w", "x_out", "out", "scale"}
		bufs = append(bufs,
			cudahostemu.Buffer{Name: "res_x_scale", CType: "float", Data: f32Buf(in.rx)},
			cudahostemu.Buffer{Name: "res_w_scale", CType: "float", Data: f32Buf(in.rw)})
	}
	src, launch := scheduleProgram(t, in.generated, schedule, in.rows, args...)
	out := emuRun(t, cudahostemu.Program{Source: src, Launch: launch, Buffers: bufs})
	return bufF32(out["x_out"]), out["out"], bufF32(out["scale"])
}

const (
	llama1BHidden = 2048
	llama1BInter  = 8192
)

// TestFuseGenAddRMSNormFP8 checks the kernel egraph and cudalower generate
// for quant_fp8(rmsnorm(h + r)) against ServeRMSNormFP8.
func TestFuseGenAddRMSNormFP8(t *testing.T) {
	src := serveFP8Source(t)
	for _, dequant := range []bool{false, true} {
		in := newRMSNormFP8Inputs(t, dequant)
		sx, scodes, sscale := runServeRMSNormFP8(t, src, in.rows, in.hidden, in.eps, in.x, in.res, in.rx, in.rw, in.w)
		for _, sched := range fp8Schedules {
			t.Run(fmt.Sprintf("dequant%t/%s", dequant, sched), func(t *testing.T) {
				gx, gcodes, gscale := in.runGenerated(t, sched)
				if msg := residualMismatch(gx, sx); msg != "" {
					t.Fatal(msg)
				}
				msg, off, maxAbs := fp8Mismatch(in.hidden, gcodes, scodes, gscale, sscale)
				if msg != "" {
					t.Fatal(msg)
				}
				t.Logf("%d of %d codes one step apart; max |dequantized difference| %g", off, len(scodes), maxAbs)
			})
		}
	}
}

// TestFuseGenSwiGLUFP8 checks the kernel egraph and cudalower generate for
// quant_fp8(swiglu(gu)) against ServeSwiGLUFP8.
func TestFuseGenSwiGLUFP8(t *testing.T) {
	src := serveFP8Source(t)
	const rows, inter = 3, llama1BInter
	for _, dequant := range []bool{false, true} {
		t.Run(fmt.Sprintf("dequant%t", dequant), func(t *testing.T) {
			r := rand.New(rand.NewPCG(15, 2))
			gu := normals(r, rows*2*inter, 3)
			clear(gu[2*inter : 4*inter]) // row 1 is zero: its scale is the 1e-12 floor
			xs, ws := fill(rows, 1), fill(2*inter, 1)
			var k cudalower.RowKernel
			args := []string{"gu", "out", "scale"}
			if dequant {
				xs, ws = normals(r, rows, 0.5), normals(r, 2*inter, 0.5)
				var err error
				if k, err = cudalower.SwiGLUFP8("gen_swiglu_fp8", inter, true); err != nil {
					t.Fatal(err)
				}
				args = []string{"gu", "x_scale", "w_scale", "out", "scale"}
			} else {
				g := egraph.New()
				root := g.Add(egraph.NewNode("quant_fp8", g.Add(egraph.NewNode("swiglu", g.Add(egraph.NewLeaf("gu"))))))
				k = generateFP8Epilogue(t, g, root, map[string]egraph.EpilogueTensor{
					"gu": {Shape: []int{rows, 2 * inter}, ElemBytes: 4},
				}, "fused_swiglu_fp8", "gen_swiglu_fp8", inter)
			}
			bufs := []cudahostemu.Buffer{
				{Name: "gu", CType: "float", Data: f32Buf(gu)},
				{Name: "x_scale", CType: "float", Data: f32Buf(xs)},
				{Name: "w_scale", CType: "float", Data: f32Buf(ws)},
				{Name: "out", CType: "uint8_t", Data: cudahostemu.Poison(rows * inter)},
				{Name: "scale", CType: "float", Data: cudahostemu.Poison(4 * rows)},
			}
			scodes, sscale := runServeSwiGLUFP8(t, src, rows, inter, gu, xs, ws)
			for _, sched := range fp8Schedules {
				gsrc, launch := scheduleProgram(t, k, sched, rows, args...)
				out := emuRun(t, cudahostemu.Program{Source: gsrc, Launch: launch, Buffers: bufs})
				msg, off, maxAbs := fp8Mismatch(inter, out["out"], scodes, bufF32(out["scale"]), sscale)
				if msg != "" {
					t.Fatalf("%s: %s", sched, msg)
				}
				t.Logf("%s: %d of %d codes one step apart; max |dequantized difference| %g", sched, off, len(scodes), maxAbs)
			}
		})
	}
}

// TestFuseGenParityMutants checks that the parity tests above fail when
// serve.cu's kernels change what they compute.
func TestFuseGenParityMutants(t *testing.T) {
	if testing.Short() {
		t.Skip("compiles one emulator program per mutant")
	}
	src := serveFP8Source(t)
	in := newRMSNormFP8Inputs(t, true)
	gx, gcodes, gscale := in.runGenerated(t, "plain")
	for _, m := range []struct{ name, old, new string }{
		{"scale-448", "if (threadIdx.x == 0) scale_out[r] = max_v * (1.0f / 448.0f);\n    float inv = 448.0f / max_v; SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_RMSNORM_BLOCK_REDUCE, scale) SERVE_IKET_SUB_END() SERVE_IKET_SUB_BEGIN(SERVE_IKET_RMSNORM_SCALE_PACK_STORE)",
			"if (threadIdx.x == 0) scale_out[r] = max_v * (1.0f / 440.0f);\n    float inv = 448.0f / max_v; SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_RMSNORM_BLOCK_REDUCE, scale) SERVE_IKET_SUB_END() SERVE_IKET_SUB_BEGIN(SERVE_IKET_RMSNORM_SCALE_PACK_STORE)"},
		{"drop-res-w-scale", "xv.x += rv.x * rx * rw.x;", "xv.x += rv.x * rx;"},
		{"eps", "float scale = rsqrtf(block_sum(ss, red) / hidden + eps);\n    float amax", "float scale = rsqrtf(block_sum(ss, red) / hidden + 1.0f);\n    float amax"},
	} {
		t.Run(m.name, func(t *testing.T) {
			if strings.Count(src, m.old) != 1 {
				t.Fatalf("mutation target %q is not unique in the cut serve.cu", m.old)
			}
			sx, scodes, sscale := runServeRMSNormFP8(t, strings.Replace(src, m.old, m.new, 1), in.rows, in.hidden, in.eps, in.x, in.res, in.rx, in.rw, in.w)
			if residualMismatch(gx, sx) == "" {
				if msg, _, _ := fp8Mismatch(in.hidden, gcodes, scodes, gscale, sscale); msg == "" {
					t.Errorf("mutant %s kept parity with the generated kernel", m.name)
				}
			}
		})
	}
}
