package cudaautotune_test

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudaautotune"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
	"github.com/tmc/lib/nvidia/x/internal/cudatool"
	"github.com/tmc/lib/nvidia/x/pairedtiming"
	"github.com/tmc/lib/nvidia/x/ptxasinfo"
)

// knobNativeEnv opens TestKnobSearchNative. Run it under gpu-lock with
// the lock exported (GPU_LOCK_HELD naming the holder). Set
// CUDAAUTOTUNE_KNOB_NATIVE_OUT to a directory to keep the rounds and
// kernelrank decisions.
const knobNativeEnv = "CUDAAUTOTUNE_KNOB_NATIVE"

// polySource evaluates a degree-8 polynomial at every element of x. Each
// block covers BLOCK*ITEMS*VEC consecutive elements; each thread loads
// VEC at a time. Every configuration computes each element with the same
// expression, so the outputs are bit-identical across the space.
const polySource = `#define BLOCK 128
#define ITEMS 1
#define VEC 1

__device__ __forceinline__ float poly(float x) {
	float r = 0.0078125f;
	r = fmaf(r, x, -0.015625f);
	r = fmaf(r, x, 0.03125f);
	r = fmaf(r, x, -0.0625f);
	r = fmaf(r, x, 0.125f);
	r = fmaf(r, x, -0.25f);
	r = fmaf(r, x, 0.5f);
	r = fmaf(r, x, -1.0f);
	return fmaf(r, x, 2.0f);
}

extern "C" __global__ void __launch_bounds__(BLOCK)
knob_poly(const float *__restrict__ x, float *__restrict__ y, int n) {
	long base = (long)blockIdx.x * BLOCK * ITEMS * VEC;
#pragma unroll
	for (int it = 0; it < ITEMS; ++it) {
		long i = base + ((long)it * BLOCK + threadIdx.x) * VEC;
		if (i + VEC > n)
			return;
		__align__(16) float v[VEC];
		if (VEC == 4)
			*(float4 *)v = *(const float4 *)(x + i);
		else if (VEC == 2)
			*(float2 *)v = *(const float2 *)(x + i);
		else
			v[0] = x[i];
#pragma unroll
		for (int k = 0; k < VEC; ++k)
			v[k] = poly(v[k]);
		if (VEC == 4)
			*(float4 *)(y + i) = *(float4 *)v;
		else if (VEC == 2)
			*(float2 *)(y + i) = *(float2 *)v;
		else
			y[i] = v[0];
	}
}
`

func defineKnob(name, base string, values ...string) *cudaautotune.Knob {
	return &cudaautotune.Knob{
		Name:   strings.ToLower(name),
		Values: values,
		Edits: func(v string) []cudaautotune.Edit {
			return []cudaautotune.Edit{{File: "poly.cu", Old: "#define " + name + " " + base + "\n", New: "#define " + name + " " + v + "\n"}}
		},
	}
}

func polySpace() *cudaautotune.Space {
	return &cudaautotune.Space{
		Knobs: []*cudaautotune.Knob{
			defineKnob("BLOCK", "128", "64", "128", "256", "512", "1024"),
			defineKnob("ITEMS", "1", "1", "2", "4", "8"),
			defineKnob("VEC", "1", "1", "2", "4"),
		},
		Couples: [][2]string{{"block", "items"}},
	}
}

// TestPolySpaceAnchors is the stale-anchor test for the native kernel: it
// fails if polySource changes under a knob's anchor.
func TestPolySpaceAnchors(t *testing.T) {
	if err := polySpace().Verify(cudaautotune.Sources{"poly.cu": polySource}); err != nil {
		t.Fatal(err)
	}
}

var polyDefineRE = regexp.MustCompile(`(?m)^#define (BLOCK|ITEMS|VEC) (\d+)$`)

// polyEval compiles with nvcc, loads the cubin on dev and times launches
// with CUDA events.
type polyEval struct {
	t      *testing.T
	dev    *cuda.Device
	nvcc   string
	arch   string
	x, y   cudamem.Slice[float32]
	n      int
	reps   int // launches per timed sample
	builds int
}

func (e *polyEval) Build(ctx context.Context, c cudaautotune.Config, src cudaautotune.Sources) (*cudaautotune.Build, error) {
	e.builds++
	def := make(map[string]int)
	for _, m := range polyDefineRE.FindAllStringSubmatch(src["poly.cu"], -1) {
		def[m[1]], _ = strconv.Atoi(m[2])
	}
	block, per := def["BLOCK"], def["BLOCK"]*def["ITEMS"]*def["VEC"]
	if block == 0 || per == 0 || e.n%per != 0 {
		return nil, fmt.Errorf("poly: bad defines %v", def)
	}
	dir := filepath.Join(e.t.TempDir(), "build")
	if err := src.WriteDir(dir); err != nil {
		return nil, err
	}
	cubin := filepath.Join(dir, "poly.cubin")
	cmd := exec.CommandContext(ctx, e.nvcc, "-cubin", "-arch="+e.arch, "-O3", "-Xptxas", "-v", "-o", cubin, filepath.Join(dir, "poly.cu"))
	var log bytes.Buffer
	cmd.Stdout, cmd.Stderr = &log, &log
	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("nvcc: %w\n%s", err, log.Bytes())
	}
	rep, err := ptxasinfo.Parse(&log)
	if err != nil {
		return nil, err
	}
	image, err := os.ReadFile(cubin)
	if err != nil {
		return nil, err
	}

	var mod driver.Module
	var fn driver.Function
	var start, end driver.Event
	err = e.dev.WithContext(func() error {
		var err error
		if mod, err = driver.ModuleLoadData(image); err != nil {
			return err
		}
		if fn, err = mod.Function("knob_poly"); err != nil {
			return err
		}
		if start, err = driver.NewEvent(driver.EventDefault); err != nil {
			return err
		}
		end, err = driver.NewEvent(driver.EventDefault)
		return err
	})
	closeAll := func() error {
		return e.dev.WithContext(func() error {
			return errors.Join(start.Close(), end.Close(), mod.Close())
		})
	}
	if err != nil {
		return nil, errors.Join(err, closeAll())
	}
	grid := uint32(e.n / per)
	launch := func() error {
		return cudalaunch.Kernel(fn).Grid(grid, 1, 1).Block(uint32(block), 1, 1).Launch(e.x, e.y, int32(e.n))
	}

	// Output digest on the fixed input, after clearing y.
	out := make([]float32, e.n)
	err = e.dev.WithContext(func() error {
		if err := e.y.CopyFromHost(make([]float32, e.n)); err != nil {
			return err
		}
		if err := launch(); err != nil {
			return err
		}
		if err := driver.CtxSynchronize(); err != nil {
			return err
		}
		return e.y.CopyToHost(out)
	})
	if err != nil {
		return nil, errors.Join(err, closeAll())
	}
	h := sha256.New()
	binary.Write(h, binary.LittleEndian, out)

	arm := armFunc(func(ctx context.Context) (float64, error) {
		var ms float32
		err := e.dev.WithContext(func() error {
			if err := start.Record(0); err != nil {
				return err
			}
			for range e.reps {
				if err := launch(); err != nil {
					return err
				}
			}
			if err := end.Record(0); err != nil {
				return err
			}
			if err := end.Synchronize(); err != nil {
				return err
			}
			var err error
			ms, err = start.ElapsedTime(end)
			return err
		})
		return float64(ms) * 1e6 / float64(e.reps), err
	})
	return &cudaautotune.Build{
		Compiled: cudaautotune.Compiled{Report: rep, Threads: map[string]int{"knob_poly": block}},
		Output:   hex.EncodeToString(h.Sum(nil)),
		Arms:     map[string]pairedtiming.Arm{"poly16M": arm},
		Close:    closeAll,
	}, nil
}

type armFunc func(ctx context.Context) (float64, error)

func (f armFunc) Time(ctx context.Context) (float64, error) { return f(ctx) }

// TestKnobSearchNative searches polySpace on the GPU from
// block=128,items=1,vec=1 until a round promotes nothing. It asserts the
// machinery ran (the incumbent matches a host reference, every round
// built its neighbors, every promotion is a pairedtiming Faster verdict),
// not that any knob helps.
func TestKnobSearchNative(t *testing.T) {
	if os.Getenv(knobNativeEnv) != "1" {
		t.Skip(knobNativeEnv + "=1 not set")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("run under gpu-lock: %v", err)
	}
	nvcc, err := cudatool.LookTool("nvcc", os.Getenv("NVCC"))
	if err != nil {
		t.Fatal(err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := dev.Close(); err != nil {
			t.Error(err)
		}
	})
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	product, err := dev.Name()
	if err != nil {
		t.Fatal(err)
	}
	arch := fmt.Sprintf("sm_%d%da", major, minor)

	const n = 1 << 24
	hx := make([]float32, n)
	for i := range hx {
		hx[i] = float32(i%2048)/1024 - 1
	}
	x, err := cudamem.Alloc[float32](dev, n)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Free()
	y, err := cudamem.Alloc[float32](dev, n)
	if err != nil {
		t.Fatal(err)
	}
	defer y.Free()
	if err := x.CopyFromHost(hx); err != nil {
		t.Fatal(err)
	}

	eval := &polyEval{t: t, dev: dev, nvcc: nvcc, arch: arch, x: x, y: y, n: n, reps: 5}
	space := polySpace()
	base := cudaautotune.Sources{"poly.cu": polySource}
	l := &cudaautotune.Loop{
		Space:   space,
		Base:    base,
		Eval:    eval,
		Benches: []string{"poly16M"},
		Arch:    arch,
		Confirm: pairedtiming.Plan{Pairs: 16, AA: 16},
	}

	// The incumbent's output must match a host reference before its
	// digest can stand for correctness.
	start := cudaautotune.Config{"block": "128", "items": "1", "vec": "1"}
	src, err := space.Sources(base, start)
	if err != nil {
		t.Fatal(err)
	}
	b, err := eval.Build(context.Background(), start, src)
	if err != nil {
		t.Fatal(err)
	}
	out := make([]float32, n)
	if err := dev.WithContext(func() error { return y.CopyToHost(out) }); err != nil {
		t.Fatal(err)
	}
	if err := b.Close(); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < n; i += 4099 {
		v := float64(hx[i])
		r := 0.0078125
		for _, c := range []float64{-0.015625, 0.03125, -0.0625, 0.125, -0.25, 0.5, -1, 2} {
			r = r*v + c
		}
		if math.Abs(float64(out[i])-r) > 1e-5 {
			t.Fatalf("y[%d] = %v, host %v", i, out[i], r)
		}
	}

	began := time.Now()
	rounds, err := l.Search(context.Background(), start, 8)
	if err != nil {
		t.Fatal(err)
	}
	for i, rr := range rounds {
		t.Logf("round %d from %s:", i+1, rr.Incumbent.Key())
		for _, r := range rr.Results {
			line := fmt.Sprintf("  %-26s %-9s", r.Config.Key(), r.Stage)
			if r.Screen != nil {
				line += fmt.Sprintf(" screen %.4f", r.Screen.Speedup)
			}
			for bench, rep := range r.Confirm {
				line += fmt.Sprintf(" | %s %v delta %+.4f aa_floor %.4f p %.2g A %.0fns B %.0fns",
					bench, rep.Outcome, rep.Delta, rep.Floor, rep.P, rep.MedianA, rep.MedianB)
				if r.Promoted && rep.Outcome != pairedtiming.Faster {
					t.Errorf("%s promoted on %v", r.Config.Key(), rep.Outcome)
				}
			}
			if r.Err != nil {
				line += " | " + r.Err.Error()
			}
			if len(r.Resources) > 0 {
				line += fmt.Sprintf(" | %v", r.Resources)
			}
			t.Log(line)
		}
		if len(rr.Results) == 0 {
			t.Errorf("round %d had no neighbors", i+1)
		}
	}
	last := rounds[len(rounds)-1]
	t.Logf("%d rounds, %d builds, %v; final %s", len(rounds), eval.builds, time.Since(began).Round(time.Second), last.Next.Key())

	if dir := os.Getenv("CUDAAUTOTUNE_KNOB_NATIVE_OUT"); dir != "" {
		spec := cudaautotune.DecisionSpec{
			Workload:      kernelrank.Workload{Label: "poly8 over 16Mi float32"},
			Device:        kernelrank.Device{Product: product, Arch: arch, Marking: kernelrank.Retained},
			Toolchain:     kernelrank.Toolchain{Compiler: nvcc, Flags: "-cubin -O3 -arch=" + arch, Marking: kernelrank.Retained},
			Boundary:      kernelrank.Boundary{Kind: kernelrank.DeviceSpan, Method: "CUDA events around 5 back-to-back launches, divided by 5", Marking: kernelrank.Retained},
			Provenance:    kernelrank.Provenance{Custody: kernelrank.Local, Source: "nvidia/x/cudaautotune TestKnobSearchNative", Date: time.Now().UTC().Format(time.DateOnly), Contention: "gpu-lock held"},
			SampleMarking: kernelrank.Retained,
			Describe: func(c cudaautotune.Config) ([]kernelrank.Launch, kernelrank.Work, error) {
				block, _ := strconv.Atoi(c["block"])
				items, _ := strconv.Atoi(c["items"])
				vec, _ := strconv.Atoi(c["vec"])
				return []kernelrank.Launch{{Kernel: "knob_poly", Count: 1, Grid: [3]uint32{uint32(n / (block * items * vec)), 1, 1}, Block: [3]uint32{uint32(block), 1, 1}}},
					kernelrank.Work{ReadBytes: 4 * n, WriteBytes: 4 * n, WorkingSetBytes: 8 * n, ScalarFLOPs: 16 * n, Derivation: "one load, one store and 8 FMAs per element"}, nil
			},
		}
		var all []kernelrank.Decision
		for i, rr := range rounds {
			spec.Capture = fmt.Sprintf("round%d-capture.json", i+1)
			ds, capture, err := rr.Decisions(spec)
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(dir, spec.Capture), capture, 0o644); err != nil {
				t.Fatal(err)
			}
			all = append(all, ds...)
		}
		data, err := json.MarshalIndent(all, "", "  ")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "decisions.json"), data, 0o644); err != nil {
			t.Fatal(err)
		}
		rj, err := json.MarshalIndent(rounds, "", "  ")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "rounds.json"), rj, 0o644); err != nil {
			t.Fatal(err)
		}
	}
}
