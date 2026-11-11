package tileirlower

import (
	"context"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/testdeadline"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
	"github.com/tmc/lib/nvidia/x/pairedtiming"
	"github.com/tmc/lib/nvidia/x/tileiras"
)

const nativeSM121AEnv = "TILEIRLOWER_NATIVE_SM121A"

const abbaLaunches = 200 // launches timed per sample

// abbaBlocks is the number of ABBA blocks per kernel and row count:
// $TILEIRLOWER_ABBA_BLOCKS, or 20.
var abbaBlocks = func() int {
	if n, err := strconv.Atoi(os.Getenv("TILEIRLOWER_ABBA_BLOCKS")); err == nil && n > 0 {
		return n
	}
	return 20
}()

// nativeGPU is the device and stream of a native test, with cleanups
// registered on t.
type nativeGPU struct {
	t      *testing.T
	dev    *cuda.Device
	stream *cuda.Stream
}

// requireSM121A admits a run only with TILEIRLOWER_NATIVE_SM121A=1, an
// inherited gpu-lock lease and device 0 of compute capability 12.1.
func requireSM121A(t *testing.T) *nativeGPU {
	switch v := os.Getenv(nativeSM121AEnv); v {
	case "":
		t.Skipf("%s is unset", nativeSM121AEnv)
	case "1":
	default:
		t.Fatalf("%s=%q, want 1", nativeSM121AEnv, v)
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("run under gpu-lock: %v", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dev.Close() })
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	if major != 12 || minor != 1 {
		t.Fatalf("device 0 is sm_%d%d, want sm_121 (GB10)", major, minor)
	}
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { stream.Close() })
	name, _ := dev.Name()
	ver, _ := driver.DriverGetVersion()
	t.Logf("device %s, sm_121, driver version %d", name, ver)
	return &nativeGPU{t: t, dev: dev, stream: stream}
}

func (g *nativeGPU) upload(vals []float32) cudamem.Slice[float32] {
	g.t.Helper()
	s, err := cudamem.Alloc[float32](g.dev, len(vals))
	if err != nil {
		g.t.Fatal(err)
	}
	g.t.Cleanup(func() { s.Free() })
	if err := g.dev.WithContext(func() error { return s.CopyFromHost(vals) }); err != nil {
		g.t.Fatal(err)
	}
	return s
}

func (g *nativeGPU) download(s cudamem.Slice[float32], n int) []float32 {
	g.t.Helper()
	out := make([]float32, n)
	if err := g.dev.WithContext(func() error { return s.CopyToHost(out) }); err != nil {
		g.t.Fatal(err)
	}
	return out
}

func (g *nativeGPU) sync() {
	g.t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	if err := g.stream.Synchronize(ctx); err != nil {
		g.t.Fatal(err)
	}
}

// load loads a CUBIN and returns the kernel called name.
func (g *nativeGPU) load(cubin []byte, name string) *cuda.Kernel {
	g.t.Helper()
	m, err := cuda.LoadModule(g.dev, cubin)
	if err != nil {
		g.t.Fatal(err)
	}
	g.t.Cleanup(func() { m.Close() })
	k, err := m.Function(name)
	if err != nil {
		g.t.Fatal(err)
	}
	return k
}

// assemble assembles bytecode with tileiras for sm_121, loads the CUBIN
// and returns the kernel called name and the block it must be launched
// with: tileiras fixes the block size in the CUBIN (EIATTR_REQNTID).
func (g *nativeGPU) assemble(bc []byte, name string) (*cuda.Kernel, [3]uint32) {
	g.t.Helper()
	k, block, _ := g.assembleCUBIN(bc, name)
	return k, block
}

// assembleCUBIN is assemble that also returns the CUBIN, so that a test can
// load it a second time as an A/A control.
func (g *nativeGPU) assembleCUBIN(bc []byte, name string) (*cuda.Kernel, [3]uint32, []byte) {
	g.t.Helper()
	ctx := testdeadline.Context(g.t)
	res, err := tileiras.Assemble(ctx, bc, tileiras.WithGPUName("sm_121"), tileiras.WithOptLevel(3))
	if err != nil {
		g.t.Fatalf("tileiras: %v", testdeadline.Err(ctx, err))
	}
	req, err := requiredBlock(res.CUBIN, name)
	if err != nil {
		g.t.Fatal(err)
	}
	block := tileBlock(req)
	if err := checkBlock(req, block); err != nil {
		g.t.Fatal(err)
	}
	return g.load(res.CUBIN, name), block, res.CUBIN
}

// deviceTime returns the device time of one call of launch, averaged over
// abbaLaunches calls between two events.
func (g *nativeGPU) deviceTime(launch func() error) float64 {
	g.t.Helper()
	start, err := g.dev.NewEvent()
	if err != nil {
		g.t.Fatal(err)
	}
	defer start.Close()
	stop, err := g.dev.NewEvent()
	if err != nil {
		g.t.Fatal(err)
	}
	defer stop.Close()
	if err := start.Record(g.stream); err != nil {
		g.t.Fatal(err)
	}
	for range abbaLaunches {
		if err := launch(); err != nil {
			g.t.Fatal(err)
		}
	}
	if err := stop.Record(g.stream); err != nil {
		g.t.Fatal(err)
	}
	g.sync()
	d, err := stop.ElapsedSince(start)
	if err != nil {
		g.t.Fatal(err)
	}
	return float64(d.Nanoseconds()) / 1e3 / abbaLaunches
}

// abba times baseline (A) and candidate (B) in abbaBlocks interleaved
// A B B A blocks after one warm-up call of each, and logs the paired
// estimate: a ratio above 1 means the candidate is faster.
func (g *nativeGPU) abba(baseline, candidate func() error) pairedtiming.Summary {
	g.t.Helper()
	for _, f := range []func() error{baseline, candidate} {
		if err := f(); err != nil {
			g.t.Fatal(err)
		}
	}
	g.sync()
	blocks := make([]pairedtiming.Block, abbaBlocks)
	for i := range blocks {
		b := &blocks[i]
		b.A1 = g.deviceTime(baseline)
		b.B1 = g.deviceTime(candidate)
		b.B2 = g.deviceTime(candidate)
		b.A2 = g.deviceTime(baseline)
	}
	s, err := pairedtiming.Analyze(blocks, 0)
	if err != nil {
		g.t.Fatal(err)
	}
	return s
}

func registers(t *testing.T, k *cuda.Kernel) int {
	n, err := k.Attribute(driver.FuncAttributeNumRegs)
	if err != nil {
		t.Fatal(err)
	}
	return n
}

// nativeInputs returns k's inputs for rows rows, uniform in [-1, 1).
func nativeInputs(k cudalower.RowKernel, rows int) map[string][]float32 {
	rng := rand.New(rand.NewPCG(42, 43))
	in := make(map[string][]float32)
	for _, t := range k.Inputs {
		if _, ok := in[t.BufferName()]; ok {
			continue
		}
		n := rows * k.D
		if t.Kind == cudalower.ColVector {
			n = k.D
		}
		b := make([]float32, n)
		for i := range b {
			b[i] = rng.Float32()*2 - 1
		}
		in[t.BufferName()] = b
	}
	return in
}

// TestTileIRASNativeSM121ABenchmark compiles each Llama 3.2 1B row kernel
// two ways on the GB10: its Tile IR module through tileiras, and
// cudalower's CUDA C++ through NVRTC for sm_121a. For 1 and 64 rows it
// checks both against the float64 reference (agreeAbs + agreeRel*|ref|),
// logs their registers, and times them in abbaBlocks ABBA blocks, NVRTC as
// the baseline, then the tileiras kernel against a second load of its own
// CUBIN as the A/A floor. Timing is reported, not gated. It needs
// TILEIRLOWER_NATIVE_SM121A=1, gpu-lock and tileiras on PATH or in a CUDA
// 13.5 toolkit tileiras can find.
func TestTileIRASNativeSM121ABenchmark(t *testing.T) {
	g := requireSM121A(t)
	for _, k := range []cudalower.RowKernel{
		rmsNormKernel("rmsnorm_2048", 2048, 1e-5),
		residualRMSNormKernel("residual_rmsnorm_2048", 2048, 1e-5),
		swiGLUKernel("swiglu_2048", 2048),
		swiGLUKernel("swiglu_8192", 8192),
	} {
		t.Run(k.Name, func(t *testing.T) {
			g := &nativeGPU{t: t, dev: g.dev, stream: g.stream}
			mod, err := Lower(cudalower.PlanKernel{Row: &k})
			if err != nil {
				t.Fatal(err)
			}
			bc, err := mod.EncodeBytecode()
			if err != nil {
				t.Fatal(err)
			}
			tile, tileBlk, cubin := g.assembleCUBIN(bc, k.Name)
			tileAA := g.load(cubin, k.Name) // the same CUBIN in a second module: the A/A arm

			body, err := k.CUDA()
			if err != nil {
				t.Fatal(err)
			}
			src := cudalower.Prelude + "\nextern \"C\" {\n" + body + "}\n"
			cm, err := nvrtcx.Compile(src, nvrtcx.WithName(k.Name+".cu"), nvrtcx.WithPhysicalArch(12, 1, "a"), nvrtcx.WithNoCache())
			if err != nil {
				t.Fatalf("nvrtc: %v", err)
			}
			nv := g.load(cm.CUBIN(), k.Name)
			t.Logf("registers: tileiras %d, nvrtc %d", registers(t, tile), registers(t, nv))

			for _, rows := range []int{1, 64} {
				in := nativeInputs(k, rows)
				refs, err := referenceRow(k, in, rows)
				if err != nil {
					t.Fatal(err)
				}
				dev := make(map[string]cudamem.Slice[float32])
				for name, vals := range in {
					dev[name] = g.upload(vals)
				}
				nan := make([]float32, rows*k.D)
				for i := range nan {
					nan[i] = float32(math.NaN())
				}
				tileOut := make(map[string]cudamem.Slice[float32])
				cudaOut := make(map[string]cudamem.Slice[float32])
				for _, o := range k.Outputs {
					tileOut[o.Name], cudaOut[o.Name] = g.upload(nan), g.upload(nan)
				}

				// The Tile IR module's parameters, outputs first.
				var tileArgs []any
				for _, p := range mod.Functions[0].Params {
					name := strings.TrimPrefix(p.Name, "%")
					s, ok := tileOut[name]
					if !ok {
						s = dev[name]
					}
					tileArgs = append(tileArgs, s)
				}
				// cudalower's: rows, each input buffer once, outputs.
				cudaArgs := []any{int32(rows)}
				seen := make(map[string]bool)
				for _, in := range k.Inputs {
					if b := in.BufferName(); !seen[b] {
						seen[b] = true
						cudaArgs = append(cudaArgs, dev[b])
					}
				}
				for _, o := range k.Outputs {
					cudaArgs = append(cudaArgs, cudaOut[o.Name])
				}
				grid, block := k.Grid(rows)
				runTile := func() error {
					return cudalaunch.Kernel(tile.Raw()).Grid(uint32(rows), 1, 1).Block(tileBlk[0], tileBlk[1], tileBlk[2]).On(g.stream).Launch(tileArgs...)
				}
				runTileAA := func() error {
					return cudalaunch.Kernel(tileAA.Raw()).Grid(uint32(rows), 1, 1).Block(tileBlk[0], tileBlk[1], tileBlk[2]).On(g.stream).Launch(tileArgs...)
				}
				runCUDA := func() error {
					return cudalaunch.Kernel(nv.Raw()).Grid(uint32(grid[0]), uint32(grid[1]), uint32(grid[2])).
						Block(uint32(block[0]), uint32(block[1]), uint32(block[2])).On(g.stream).Launch(cudaArgs...)
				}
				for _, run := range []func() error{runTile, runCUDA} {
					if err := run(); err != nil {
						t.Fatal(err)
					}
				}
				g.sync()
				for _, o := range k.Outputs {
					for name, out := range map[string]cudamem.Slice[float32]{"tileiras": tileOut[o.Name], "nvrtc": cudaOut[o.Name]} {
						diff, err := compareToReference(refs[o.Name], g.download(out, rows*k.D))
						if err != nil {
							t.Errorf("rows=%d %s %s: %v", rows, name, o.Name, err)
							continue
						}
						t.Logf("rows=%d %s %s: max |out-ref| %.3g", rows, name, o.Name, diff)
					}
				}
				if t.Failed() {
					return
				}
				s := g.abba(runCUDA, runTile)
				t.Logf("rows=%d ABBA x%d: nvrtc %.3f us, tileiras %.3f us (derived), speedup %.3f (min %.3f), wins %d losses %d, sign p %.3g",
					rows, abbaBlocks, s.Baseline, s.Candidate, s.Ratio, s.MinRatio, s.Wins, s.Losses, s.SignP)
				aa := g.abba(runTile, runTileAA)
				t.Logf("rows=%d A/A x%d: tileiras %.3f us, tileiras again %.3f us (derived), speedup %.3f (min %.3f), wins %d losses %d, sign p %.3g",
					rows, abbaBlocks, aa.Baseline, aa.Candidate, aa.Ratio, aa.MinRatio, aa.Wins, aa.Losses, aa.SignP)
			}
		})
	}
}

// TestTileIRASNativeSM121AMatmul assembles LowerMatmul's modules, in loop
// and unrolled form, with tileiras for sm_121 and checks each on the GB10
// against a float64 product, within the FP32 summation bound. It then
// times the loop against the unrolled form, ABBA. There is no NVRTC FP32
// GEMM to time them against.
// TILEIRLOWER_MATMUL_SWEEP=1 adds shapes that vary the K trip count and
// the tile-block count separately.
func TestTileIRASNativeSM121AMatmul(t *testing.T) {
	g := requireSM121A(t)
	shapes := []Matmul{
		{Name: "mm_decode_2048", M: 1, N: 2048, K: 2048},
		{Name: "mm_prefill_2048", M: 64, N: 2048, K: 2048},
		{Name: "mm_ragged", M: 5, N: 70, K: 40},
	}
	if os.Getenv("TILEIRLOWER_MATMUL_SWEEP") == "1" {
		// Shapes that separate the K trip count (ceil(K/32) steps) from
		// the number of tile blocks (ceil(M/16) by ceil(N/64)).
		shapes = append(shapes,
			Matmul{Name: "mm_m5_n70_k256", M: 5, N: 70, K: 256},       // 2 blocks, 8 steps
			Matmul{Name: "mm_m5_n70_k2048", M: 5, N: 70, K: 2048},     // 2 blocks, 64 steps
			Matmul{Name: "mm_m5_n2048_k40", M: 5, N: 2048, K: 40},     // 32 blocks, 2 steps
			Matmul{Name: "mm_m64_n512_k2048", M: 64, N: 512, K: 2048}, // 32 blocks, 64 steps
		)
	}
	for _, m := range shapes {
		t.Run(m.Name, func(t *testing.T) {
			g := &nativeGPU{t: t, dev: g.dev, stream: g.stream}
			a, b := matmulInputs(m, 42)
			nan := make([]float32, m.M*m.N)
			for i := range nan {
				nan[i] = float32(math.NaN())
			}
			da, db := g.upload(a), g.upload(b)
			grid, err := m.Grid()
			if err != nil {
				t.Fatal(err)
			}
			var runs [2]func() error
			var outs [2][]float32
			for i, unroll := range []bool{false, true} {
				m.Unroll = unroll
				mod, err := LowerMatmul(m)
				if err != nil {
					t.Fatal(err)
				}
				bc, err := mod.EncodeBytecode()
				if err != nil {
					t.Fatal(err)
				}
				k, blk := g.assemble(bc, m.Name) // LowerMatmul's entry is m.Name in both forms
				dc := g.upload(nan)              // each form starts from NaN, so a missed store shows
				runs[i] = func() error {
					return cudalaunch.Kernel(k.Raw()).Grid(uint32(grid[0]), uint32(grid[1]), 1).Block(blk[0], blk[1], blk[2]).On(g.stream).Launch(dc, da, db)
				}
				if err := runs[i](); err != nil {
					t.Fatal(err)
				}
				g.sync()
				outs[i] = g.download(dc, m.M*m.N)
				diff, err := compareMatmul(m, a, b, outs[i])
				if err != nil {
					t.Fatalf("unroll=%v: %v", unroll, err)
				}
				t.Logf("unroll=%v: %d bytes, block %v, registers %d, max |C-ref| %.3g", unroll, len(bc), blk, registers(t, k), diff)
			}
			t.Logf("loop and unrolled C bit-identical: %v", slices.EqualFunc(outs[0], outs[1], func(x, y float32) bool { return math.Float32bits(x) == math.Float32bits(y) }))
			s := g.abba(runs[1], runs[0])
			t.Logf("ABBA x%d: unrolled %.3f us, loop %.3f us (derived), speedup %.3f (min %.3f), wins %d losses %d, sign p %.3g",
				abbaBlocks, s.Baseline, s.Candidate, s.Ratio, s.MinRatio, s.Wins, s.Losses, s.SignP)
		})
	}
}
