package cudahotswap

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudashape"
)

// The device compile unit is two files and one header. The header holds the
// factor, the first file an inline template using it, and the second file
// three entries that use the template.
const (
	moduleDeviceHeader = "#define FACTOR %s\n"
	moduleDeviceShared = "#include <factor.h>\ntemplate <typename T> __device__ inline T affine(T x, T w) { return FACTOR * x + w; }\n"
	moduleDeviceUnit   = `extern "C" __global__ void axpy(float *y, const float *x, const float *w, int n) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) y[i] = affine(x[i], w[i]);
}
extern "C" __global__ void scale(float *y, const float *x, int n) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) y[i] = affine(x[i], 0.0f);
}
extern "C" __global__ void shift(float *y, const float *x, int n) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) y[i] = affine(0.0f, x[i]) + 1.0f;
}
`
)

// TestModuleDevice compiles a two-file compile unit through NVRTCLoader,
// swaps it under a step, and shows three refusals. It needs a CUDA device and
// runs only with CUDAHOTSWAP_MODULE_DEVICE=require, under the host's GPU lock.
// Wall times are host clocks around whole requests on the device it ran on.
func TestModuleDevice(t *testing.T) {
	if os.Getenv("CUDAHOTSWAP_MODULE_DEVICE") != "require" {
		t.Skip("CUDAHOTSWAP_MODULE_DEVICE=require runs this on a CUDA device")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Minute)
	defer cancel()
	dir := t.TempDir()
	include := filepath.Join(dir, "include")
	if err := os.Mkdir(include, 0700); err != nil {
		t.Fatal(err)
	}
	header, shared, unit := filepath.Join(include, "factor.h"), filepath.Join(dir, "shared.cuh"), filepath.Join(dir, "kernels.cu")
	watchWrite(t, header, fmt.Sprintf(moduleDeviceHeader, "2.0f"))
	watchWrite(t, shared, moduleDeviceShared)
	watchWrite(t, unit, moduleDeviceUnit)
	read := func() ModuleSource {
		t.Helper()
		var src ModuleSource
		for _, path := range []string{shared, unit} {
			data, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			src.Files = append(src.Files, ModuleFile{Name: path, Code: string(data)})
		}
		return src
	}

	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	const n = 64
	var x, w, y, y2 cudamem.Slice[float32]
	for i, buf := range []*cudamem.Slice[float32]{&x, &w, &y, &y2} {
		if *buf, err = cudamem.Alloc[float32](dev, n); err != nil {
			t.Fatal(err)
		}
		defer buf.Free()
		host := make([]float32, n)
		for j := range host {
			host[j] = float32(i+1) * float32(j+1)
		}
		if err := buf.CopyFromHost(host); err != nil {
			t.Fatal(err)
		}
	}
	loader, err := NewNVRTCLoader(dev, include)
	if err != nil {
		t.Fatal(err)
	}
	s, err := NewService(loader)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := s.Close(context.Background()); err != nil {
			t.Error(err)
		}
	}()
	src := read()
	src.Entries = []string{"axpy", "scale", "shift"}
	start := time.Now()
	m, err := RegisterModule(ctx, s, "unit", src, "factor 2")
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("registered %d entries from 2 files and 1 header: generation %d version %d, %v wall (compile and load)", len(m.Entries()), m.State().Generation, m.State().Version, time.Since(start).Round(time.Millisecond))
	var axpy, scale, shift Handle
	for entry, h := range map[string]*Handle{"axpy": &axpy, "scale": &scale, "shift": &shift} {
		if *h, err = m.Handle(entry); err != nil {
			t.Fatal(err)
		}
	}
	cfg := cudalaunch.Config{Grid: cudashape.Grid3D{X: 2, Y: 1, Z: 1}, Block: driver.Dims(32, 1, 1), Stream: stream}
	// run is one step of three launches. It reads back axpy's y = FACTOR*x + w
	// and scale's y2 = FACTOR*x before shift overwrites y2.
	run := func(step *Step) (ya, ys []float32, err error) {
		ya, ys = make([]float32, n), make([]float32, n)
		if err := step.Launch(axpy, cfg, y, x, w, int32(n)); err != nil {
			return nil, nil, err
		}
		if err := step.Launch(scale, cfg, y2, x, int32(n)); err != nil {
			return nil, nil, errors.Join(err, step.Wait(ctx, stream))
		}
		if err := step.Wait(ctx, stream); err != nil {
			return nil, nil, err
		}
		if err := errors.Join(y.CopyToHost(ya), y2.CopyToHost(ys)); err != nil {
			return nil, nil, err
		}
		if err := step.Launch(shift, cfg, y2, w, int32(n)); err != nil {
			return nil, nil, errors.Join(err, step.Wait(ctx, stream))
		}
		return ya, ys, step.Wait(ctx, stream)
	}
	// The step check holds for every factor: axpy(x, w) - scale(x) == w.
	checks := 0
	if _, err := m.SetCheck(ModuleCheck{Step: func(_ context.Context, candidate *Step) error {
		checks++
		ya, ys, err := run(candidate)
		if err != nil {
			return err
		}
		for i := range ya {
			if want := 2 * float32(i+1); ya[i]-ys[i] != want {
				return fmt.Errorf("candidate step: axpy-scale at %d is %v, want %v", i, ya[i]-ys[i], want)
			}
		}
		return nil
	}}, "step check"); err != nil {
		t.Fatal(err)
	}
	// factor reads one element back: x[1] is 2 and w[1] is 4.
	factor := func(step *Step) float32 {
		t.Helper()
		ya, _, err := run(step)
		if err != nil {
			t.Fatal(err)
		}
		return (ya[1] - 4) / 2
	}
	step := func(want float32, generation uint64) {
		t.Helper()
		step, err := m.Begin()
		if err != nil {
			t.Fatal(err)
		}
		got := factor(step)
		t.Logf("step on generation %d version %d: 3 launches, factor read back %v", step.State().Generation, step.State().Version, got)
		if got != want || step.State().Generation != generation {
			t.Errorf("step ran factor %v on generation %d, want %v on %d", got, step.State().Generation, want, generation)
		}
		if err := step.End(ctx); err != nil {
			t.Fatal(err)
		}
	}
	push := func(label string, published bool, outcome Outcome) {
		t.Helper()
		start := time.Now()
		result, err := m.Push(ctx, read(), label)
		t.Logf("push %q: published %t, outcome %s, selected generation %d version %d, %v wall (compile %v)", label, result.Published, result.Report.Outcome, result.Selected.Generation, result.Selected.Version, time.Since(start).Round(time.Millisecond), time.Duration(result.Report.Compile.WallNanos).Round(time.Millisecond))
		if err != nil {
			t.Logf("  refused: %.200s", err)
		}
		if result.Published != published || (err == nil) != published || result.Report.Outcome != outcome {
			t.Errorf("push %q: published %t, outcome %s, err %v", label, result.Published, result.Report.Outcome, err)
		}
	}
	const variant = "#include <factor.h>\ntemplate <typename T> __device__ inline T affine(T x, T w) { return FACTOR * x + w + w - w; }\n"
	step(2, 1)
	watchWrite(t, header, fmt.Sprintf(moduleDeviceHeader, "3.0f"))
	push("header: factor 3", true, OutcomeOK)
	step(3, 2)
	held, err := m.Begin()
	if err != nil {
		t.Fatal(err)
	}
	watchWrite(t, header, fmt.Sprintf(moduleDeviceHeader, "4.0f"))
	push("header: factor 4", true, OutcomeOK)
	step(4, 3)
	watchWrite(t, shared, variant)
	push("first file: same value", true, OutcomeOK)
	step(4, 4)
	// Generation 2 is neither the original nor selected: only this step
	// keeps its image loaded.
	got := factor(held)
	t.Logf("step begun on generation %d, run after two further pushes: factor read back %v", held.State().Generation, got)
	if got != 3 || held.State().Generation != 2 {
		t.Errorf("held step ran factor %v on generation %d, want 3 on 2", got, held.State().Generation)
	}
	if err := held.End(ctx); err != nil {
		t.Fatal(err)
	}

	watchWrite(t, unit, moduleDeviceUnit+"this does not compile;\n")
	push("second file: syntax error", false, OutcomeCompileError)
	watchWrite(t, unit, moduleDeviceUnit)
	watchWrite(t, shared, "#include <factor.h>\ntemplate <typename T> __device__ inline T affine(T x, T w) { return FACTOR * x; }\n")
	push("first file: drops w", false, OutcomeWrongAnswer)
	watchWrite(t, shared, variant)
	watchWrite(t, unit, "extern \"C\" __global__ void axpy(float *y, const float *x, int n) {}\nextern \"C\" __global__ void scale(float *y, const float *x, int n) {}\nextern \"C\" __global__ void shift(float *y, const float *x, int n) {}\n")
	push("second file: axpy loses a parameter", false, OutcomeABIMismatch)
	step(4, 4)

	// The watcher follows both files and the header. The last compiled unit
	// is the refused one, so restoring the second file is a pending edit that
	// the first scan pushes: an image equal to generation 4's.
	watchWrite(t, unit, moduleDeviceUnit)
	if _, err := m.SetWatchFiles([]string{shared, unit}, "watch"); err != nil {
		t.Fatal(err)
	}
	watchCtx, stop := context.WithCancel(ctx)
	defer stop()
	type event struct {
		result *PushResult
		err    error
	}
	events := make(chan event, 4)
	done := make(chan error, 1)
	go func() {
		done <- s.Watch(watchCtx, WatchConfig{}, func(_ string, result *PushResult, err error) error {
			events <- event{result, err}
			return nil
		})
	}()
	wait := func(what string, saved time.Time, published bool) {
		t.Helper()
		select {
		case ev := <-events:
			t.Logf("watch, %s: published %t, outcome %s, selected generation %d, %v from save to result (compile %v)", what, ev.result.Published, ev.result.Report.Outcome, ev.result.Selected.Generation, time.Since(saved).Round(time.Millisecond), time.Duration(ev.result.Report.Compile.WallNanos).Round(time.Millisecond))
			if ev.result.Published != published {
				t.Errorf("watch, %s: published %t: %v", what, ev.result.Published, ev.err)
			}
		case <-ctx.Done():
			t.Fatalf("watch, %s: no result", what)
		}
	}
	wait("pending restore of the second file", time.Now(), true)
	step(4, 5)
	saved := time.Now()
	watchWrite(t, shared, moduleDeviceShared)
	wait("first file edit", saved, true)
	step(4, 6)
	saved = time.Now()
	watchWrite(t, header, fmt.Sprintf(moduleDeviceHeader, "5.0f"))
	wait("header edit", saved, true)
	step(5, 7)
	saved = time.Now()
	watchWrite(t, unit, moduleDeviceUnit+"neither does this;\n")
	wait("bad second file", saved, false)
	step(5, 7)
	stop()
	if err := <-done; !errors.Is(err, context.Canceled) {
		t.Error(err)
	}
	state, err := m.Revert(ctx, "revert")
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("revert: generation %d version %d", state.Generation, state.Version)
	step(2, 8)
	if checks != 7 {
		t.Errorf("step check ran %d times, want 7: every candidate that compiled with an unchanged signature", checks)
	}
}
