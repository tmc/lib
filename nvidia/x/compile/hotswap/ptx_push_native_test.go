//go:build linux

package hotswap

import (
	"context"
	"errors"
	"math"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/ptxcubin"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/host/shape"
)

// TestNativePushPTXHotSwap proves in-process direct-PTX hot-swapping on the
// admitted device. It registers swiglu_f32 using div.rn.f32, swaps it in-process to
// rcp.approx.ftz.f32 without restarting, verifies numerical output parity, and
// confirms bad-ABI and sasslint-rejected candidates leave the active generation
// undisturbed.
func TestNativePushPTXHotSwap(t *testing.T) {
	if os.Getenv("HOTSWAP_PTX_NATIVE") != "1" {
		t.Skip("native qualification pending: HOTSWAP_PTX_NATIVE=1 required")
	}

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	dev, _ := cudatest.RequireOwned(ctx, t)
	sm, err := dev.SM()
	if err != nil {
		t.Fatal(err)
	}
	arch := sm.ArchAccelerated().Target()
	retarget := func(ptx string) string {
		before, after, ok := strings.Cut(ptx, ".target ")
		_, rest, newline := strings.Cut(after, "\n")
		if !ok || !newline {
			t.Fatal("missing PTX target directive")
		}
		return before + ".target " + arch + "\n" + rest
	}

	svc, err := NewPTXService(dev, ptxcubin.Options{
		Arch: arch,
		Tool: ptxcubin.PTXAS,
	})
	if err != nil {
		t.Fatalf("NewPTXService: %v", err)
	}
	// Skip external cudavet binary if not on PATH in the native test environment;
	// ELF EM_CUDA + SASSLintAdmission still gate the swap.
	ConfigureCubinVet(svc, CubinVetConfig{Skip: true})
	defer func() {
		if err := svc.Close(context.Background()); err != nil {
			t.Errorf("svc.Close: %v", err)
		}
	}()

	const n = 4096
	gateHost := make([]float32, n)
	upHost := make([]float32, n)
	want := make([]float32, n)
	for i := range n {
		g := float32(i%64-32) * 0.125
		u := float32((i*7)%31-15) * 0.2
		gateHost[i] = g
		upHost[i] = u
		sig := float32(1.0 / (1.0 + math.Exp(float64(-g))))
		want[i] = g * sig * u
	}

	actDev, err := cuda.Alloc[float32](dev, n)
	if err != nil {
		t.Fatalf("Alloc act: %v", err)
	}
	defer actDev.Close()
	gateDev, err := cuda.Alloc[float32](dev, n)
	if err != nil {
		t.Fatalf("Alloc gate: %v", err)
	}
	defer gateDev.Close()
	upDev, err := cuda.Alloc[float32](dev, n)
	if err != nil {
		t.Fatalf("Alloc up: %v", err)
	}
	defer upDev.Close()

	if err := gateDev.CopyFromHost(gateHost); err != nil {
		t.Fatalf("CopyFromHost gate: %v", err)
	}
	if err := upDev.CopyFromHost(upHost); err != nil {
		t.Fatalf("CopyFromHost up: %v", err)
	}

	runAndCheck := func(label string, maxTol float64) float64 {
		t.Helper()
		zero := make([]float32, n)
		if err := actDev.CopyFromHost(zero); err != nil {
			t.Fatalf("%s: zero act: %v", label, err)
		}
		cfg := cuda.Config{
			Grid:  shape.Grid3D{X: (n + 255) / 256, Y: 1, Z: 1},
			Block: driver.Dims(256, 1, 1),
		}
		pending, err := svc.Launch(ctx, "swiglu", cfg, actDev.Ptr(), gateDev.Ptr(), upDev.Ptr(), uint32(n))
		if err != nil {
			t.Fatalf("%s: Launch: %v", label, err)
		}
		if err := pending.Wait(ctx); err != nil {
			t.Fatalf("%s: Wait: %v", label, err)
		}
		got := make([]float32, n)
		if err := actDev.CopyToHost(got); err != nil {
			t.Fatalf("%s: CopyToHost: %v", label, err)
		}
		var maxAbs float64
		for i := range n {
			d := math.Abs(float64(got[i] - want[i]))
			if d > maxAbs {
				maxAbs = d
			}
		}
		if maxAbs > maxTol {
			t.Fatalf("%s: maxAbs=%g > tol=%g", label, maxAbs, maxTol)
		}
		return maxAbs
	}

	// 1. Register baseline swiglu_f32 (div.rn.f32).
	reg, err := svc.Register(ctx, "swiglu", Source{Code: retarget(testSwigluDivPTX), Entry: "swiglu_f32"}, "baseline-div")
	if err != nil {
		t.Fatalf("Register baseline: %v", err)
	}
	baseErr := runAndCheck("baseline-div", 1e-4)
	t.Logf("baseline gen=%d ver=%d maxAbs=%g", reg.Generation, reg.Version, baseErr)

	// 2. Configure post-publish Checker that executes the swapped kernel on GPU.
	if _, err := svc.SetCheck("swiglu", CheckConfig{
		Checker: func(context.Context, State) error {
			runAndCheck("checker-rcp", 5e-4)
			return nil
		},
	}, "live-parity-check"); err != nil {
		t.Fatalf("SetCheck: %v", err)
	}

	// 3. Hot-swap in-process to patched PTX (div.rn.f32 -> rcp.approx.ftz.f32).
	admitClean := SASSLintAdmission(func(_ context.Context, _ string, cubin []byte) ([]SASSLintFinding, error) {
		if len(cubin) == 0 {
			return nil, errors.New("empty cubin")
		}
		return nil, nil
	}, false)

	t0 := time.Now()
	res, err := svc.PushPTXWithAdmission(ctx, "swiglu", PTXSource{
		PTX:   retarget(testSwigluRcpPTX),
		Entry: "swiglu_f32",
		Arch:  arch,
	}, "patch-rcp", admitClean)
	swapWall := time.Since(t0)
	if err != nil {
		t.Fatalf("PushPTXWithAdmission: %v", err)
	}
	if !res.Published || res.RolledBack || res.State.Generation != reg.Generation+1 {
		t.Fatalf("unexpected swap result: %+v", res)
	}
	rcpErr := runAndCheck("post-swap-rcp", 5e-4)
	t.Logf("swapped gen=%d ver=%d wall=%v compile=%v maxAbs=%g",
		res.State.Generation, res.State.Version, swapWall,
		time.Duration(res.Report.Compile.WallNanos), rcpErr)

	// 4. RED: bad ABI candidate is rejected without disturbing gen 2.
	if _, err := svc.PushPTX(ctx, "swiglu", PTXSource{
		PTX:   retarget(testSwigluBadABIPTX),
		Entry: "swiglu_f32",
		Arch:  arch,
	}, "bad-abi"); err == nil {
		t.Fatalf("bad ABI candidate unexpectedly succeeded")
	}

	// 5. RED: sasslint rejection leaves gen 2 serving.
	admitReject := SASSLintAdmission(func(_ context.Context, entry string, _ []byte) ([]SASSLintFinding, error) {
		return []SASSLintFinding{{
			Rule:     "slowpath-call",
			Severity: "error",
			Kernel:   entry,
			Message:  "CALL.REL.NOINC rejected",
		}}, nil
	}, false)
	if _, err := svc.PushPTXWithAdmission(ctx, "swiglu", PTXSource{
		PTX:   retarget(testSwigluDivPTX),
		Entry: "swiglu_f32",
		Arch:  arch,
	}, "rejected-div", admitReject); !errors.Is(err, ErrAdmission) {
		t.Fatalf("sasslint rejection err = %v, want ErrAdmission", err)
	}

	cur, err := svc.Status("swiglu")
	if err != nil || cur.Generation != res.State.Generation {
		t.Fatalf("post-rejection status = %+v (err=%v), want gen=%d", cur, err, res.State.Generation)
	}
	_ = runAndCheck("post-rejection-still-serving", 5e-4)
}
