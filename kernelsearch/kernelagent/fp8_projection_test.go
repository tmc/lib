package kernelagent

import (
	"context"
	"errors"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/nn/logprob"
	"github.com/tmc/lib/nvidia/x/nn/ref"
)

func TestScaledFP8GEMVSelector(t *testing.T) {
	symbol, block, incumbent, candidate, err := fp8GEMVSources("sm_121a")
	if err != nil {
		t.Fatal(err)
	}
	if symbol != "ScaledFP8GEMV" || block != 128 {
		t.Fatalf("projection contract = %s/%d", symbol, block)
	}
	restored := strings.Replace(candidate, "__uint_as_float((unsigned)(exp + 120) << 23)", "powf(2.0f, (float)(exp - 7))", 1)
	restored = strings.Replace(restored, "void "+fp8GEMVCandidate+"(", "void "+symbol+"(", 1)
	if restored != incumbent || candidate == incumbent {
		t.Fatal("FP8 source edit changed more than exponent construction and entry symbol")
	}
	for _, target := range []string{"sm_80", "sm_121x", ""} {
		if _, _, _, _, err := fp8GEMVSources(target); err == nil {
			t.Errorf("admitted unsupported target %q", target)
		}
	}
	if !validFP8GEMVShape(248320, 5120) || validFP8GEMVShape(0, 1) || validFP8GEMVShape(1<<31, 2) {
		t.Fatal("invalid FP8 shape admission")
	}
	for bits := range 256 {
		exp, mant := (bits>>3)&15, bits&7
		var got float32
		if exp == 0 {
			got = float32(mant) / 512
		} else {
			got = (1 + float32(mant)/8) * math.Float32frombits(uint32(exp+120)<<23)
		}
		if bits&128 != 0 {
			got = -got
		}
		want := float32(ref.DecodeFP8E4M3IEEE(byte(bits)))
		if math.Float32bits(got) != math.Float32bits(want) {
			t.Errorf("code %#02x got %08x want %08x", bits, math.Float32bits(got), math.Float32bits(want))
		}
	}
}

func TestScaledFP8GEMVCanaryBinding(t *testing.T) {
	incumbent := FP8GEMVVariant{Symbol: "ScaledFP8GEMV", GraphKernel: GraphKernel{Module: graphTestDigest("incumbent")}}
	candidate := FP8GEMVVariant{Symbol: fp8GEMVCandidate, GraphKernel: GraphKernel{Module: graphTestDigest("candidate")}}
	good := logprob.Kernel{Name: candidate.Symbol, ModuleSHA256: candidate.Module}
	for _, tc := range []struct {
		name    string
		kernels []logprob.Kernel
		ok      bool
	}{
		{"candidate", []logprob.Kernel{good}, true},
		{"incumbent with forged digest", []logprob.Kernel{{Name: incumbent.Symbol, ModuleSHA256: candidate.Module}}, false},
		{"candidate with stale digest", []logprob.Kernel{{Name: candidate.Symbol, ModuleSHA256: incumbent.Module}}, false},
		{"mixed", []logprob.Kernel{good, {Name: incumbent.Symbol, ModuleSHA256: incumbent.Module}}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			record := &logprob.Record{Kernels: logprob.Kernels{"decode": slices.Clone(tc.kernels)}}
			bound, err := bindFP8GEMVCanary(record, incumbent, candidate)
			if (err == nil) != tc.ok {
				t.Fatalf("binding error: %v", err)
			}
			if !slices.EqualFunc(record.Kernels["decode"], tc.kernels, func(a, b logprob.Kernel) bool {
				return a.Name == b.Name && a.ModuleSHA256 == b.ModuleSHA256
			}) {
				t.Fatal("binding changed original evidence")
			}
			if tc.ok && (bound.Kernels["decode"][0].Name != incumbent.Symbol ||
				bound.Kernels["decode"][0].ModuleSHA256 != candidate.Module) {
				t.Fatal("binding lost logical family or module identity")
			}
		})
	}
}

func TestScaledFP8GEMVGraphOwnership(t *testing.T) {
	owner := &ScaledFP8GEMV{rows: 3, columns: 4}
	if _, err := owner.args(FP8GEMVBuffers{}); err == nil {
		t.Fatal("wrong buffer extents passed")
	}
	bound := &FP8GEMVGraph{owner: owner, exec: &graph.Exec{}, node: &graph.Node{}}
	owner.bound = bound
	forged := &FP8GEMVGraph{owner: owner, exec: bound.exec, node: bound.node}
	if _, err := forged.Tune(context.Background(), GraphTrial{}, func(context.Context, func() error) (*logprob.Record, error) {
		t.Error("unowned graph invoked verification")
		return nil, nil
	}); err == nil || forged.ready() || !bound.ready() {
		t.Fatal("ready state accepted an unregistered graph")
	}
	if err := owner.Close(); err == nil {
		t.Fatal("owner closed while its graph was bound")
	}
}

func TestScaledFP8GEMVCanaryDrainNeedsLease(t *testing.T) {
	drained := false
	drain := func() error { drained = true; return nil }
	if err := drainFP8GEMVCanary(func() bool { return false }, drain); !errors.Is(err, timing.ErrHardwareLockRequired) || drained {
		t.Fatalf("lease loss drained the stream: %v", err)
	}
	if err := drainFP8GEMVCanary(func() bool { return true }, drain); err != nil || !drained {
		t.Fatalf("lease did not permit drain: %v", err)
	}
}

func TestScaledFP8GEMVCaptureAdmission(t *testing.T) {
	if err := checkFP8Capture(driver.StreamCaptureStatusNone); err != nil {
		t.Fatal(err)
	}
	for _, status := range []driver.StreamCaptureStatus{driver.StreamCaptureStatusActive, driver.StreamCaptureStatusInvalidated, 77} {
		if err := checkFP8Capture(status); !errors.Is(err, errFP8GEMVCapture) {
			t.Errorf("capture status %s passed or returned wrong error: %v", status, err)
		}
	}
}
