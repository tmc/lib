package hotswap

import (
	"context"
	"io"
	"runtime"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/hotswap/stage"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// Real host library compilation and the service's generation table exercise
// ownership. Device owners and function handles are synthetic, with no CUDA
// calls. functionPins is the same path used to build the C stage context.
func TestQualifiedStageRetainsKernelGenerations(t *testing.T) {
	_, builder, _ := newHostStageService(t)
	ctx := t.Context()
	dev := new(cuda.Device)
	s, err := NewService(&NVRTCLoader{dev: dev})
	if err != nil {
		t.Fatal(err)
	}
	s.acquire = func(context.Context, string) (io.Closer, error) { return hostStageLease{}, nil }
	t.Cleanup(func() {
		if err := s.Close(context.Background()); err != nil {
			t.Error(err)
		}
	})

	install := func(raw driver.Function, digest, entry string, expected uint64) *generation {
		t.Helper()
		g := &generation{digest: digest, function: raw, owner: &nativeKernel{dev: dev, entry: entry, cubinSHA256: digest}}
		if _, err := s.table.publish("kernel", g, expected); err != nil {
			t.Fatal(err)
		}
		return g
	}
	firstSHA, secondSHA := strings.Repeat("1", 64), strings.Repeat("2", 64)
	initial := install(1, firstSHA, "entry", 0)
	first := install(2, firstSHA, "entry", initial.version)
	spec := StageSpec{
		Buffers:   []StageBuffer{{Name: "buffer", Bytes: 4}},
		Functions: []StageFunction{{Name: "compute", Kernel: "kernel"}},
	}
	flags := []string{"-g0"}
	if runtime.GOOS == "darwin" {
		flags = append(flags, "-Wl,-install_name,@rpath/dependencies.so")
	}
	const code = `int stage(struct stage_ctx *ctx) {
 return ctx->function_count == 1 && ctx->buffer_count == 1 &&
        (uintptr_t)ctx->functions[0].handle == ctx->buffers[0].pointer ? 0 : 71;
}`
	source := stage.Source{Code: code, Flags: flags}
	artifact, err := builder.Build(ctx, source)
	if err != nil {
		t.Fatal(err)
	}
	firstPin := StageKernelArtifact{Function: "compute", CUBINSHA256: firstSHA, Entry: "entry"}
	secondPin := StageKernelArtifact{Function: "compute", CUBINSHA256: secondSHA, Entry: "entry"}

	for _, tt := range []struct {
		name string
		pins []StageKernelArtifact
	}{
		{"missing", nil},
		{"CUBIN mismatch", []StageKernelArtifact{secondPin}},
		{"entry mismatch", []StageKernelArtifact{{Function: "compute", CUBINSHA256: firstSHA, Entry: "alternate"}}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := s.RegisterQualifiedStage(t.Context(), "qualified", builder, source, spec, "rejected", artifact.SHA256(), tt.pins...); err == nil {
				t.Fatal("mismatched or missing dependency was admitted")
			}
			if first.pins.Load() != 0 {
				t.Fatal("rejected stage retained the kernel")
			}
		})
	}
	if _, err := s.Status("qualified"); err == nil {
		t.Fatal("rejected stage became visible")
	}
	if _, err := s.RegisterQualifiedStage(ctx, "qualified", builder, source, spec, "first", artifact.SHA256(), firstPin); err != nil {
		t.Fatal(err)
	}
	if _, err := s.SetCheck("qualified", CheckConfig{Checker: func(context.Context, State) error { return nil }}, "accept"); err != nil {
		t.Fatal(err)
	}
	assertSelection := func(want *generation) {
		t.Helper()
		// Route the synthetic function handle through real C glue. A nil
		// callable device keeps this test entirely on the host.
		c, err := s.newStageCallable(s.stages.entries["qualified"].current, nil)
		if err != nil {
			t.Fatal(err)
		}
		defer func() {
			if err := c.Close(); err != nil {
				t.Error(err)
			}
		}()
		pins, err := c.functionPins()
		if err != nil || len(pins) != 1 || pins[0].gen != want {
			t.Fatalf("pin selection: %v, %v; want kernel version %d", pins, err, want.version)
		}
		selected, err := s.Status("qualified")
		if err != nil {
			t.Fatal(err)
		}
		var identity StageLaunchIdentity
		err = c.launch(cuda.Config{}, &identity, selected, driver.DevicePtr(want.function))
		kernelOwner := want.owner.(*nativeKernel)
		wantFunction := StageLaunchFunction{
			Name: "compute", Kernel: "kernel", Version: want.version,
			Entry: kernelOwner.entry, CUBINSHA256: kernelOwner.cubinSHA256,
		}
		pending := &PendingStage{identity: identity}
		got, ok := pending.Identity()
		if !ok || got.Stage != selected || len(got.Functions) != 1 || got.Functions[0] != wantFunction {
			t.Fatalf("stage identity = %+v, %v; want function %+v", got, ok, wantFunction)
		}
		got.Functions[0].CUBINSHA256 = "changed"
		got, _ = pending.Identity()
		if got.Functions[0] != wantFunction {
			t.Fatal("identity shares mutable result slice")
		}
		if waitErr := c.Wait(ctx, nil); err != nil || waitErr != nil {
			t.Fatalf("stage context with kernel version %d: launch %v, wait %v", want.version, err, waitErr)
		}
	}

	assertSelection(first)
	second := install(3, secondSHA, "entry", first.version)
	if err := s.table.drop("kernel", first.version); err != nil {
		t.Fatal(err)
	}
	if first.owner == nil || first.pins.Load() != 1 {
		t.Fatal("stage lost its exact dependency on independent kernel retirement")
	}
	assertSelection(first) // New request after the named kernel independently changed.
	before, err := s.Status("qualified")
	if err != nil {
		t.Fatal(err)
	}
	bad, err := s.PushQualifiedStage(ctx, "qualified", source, spec, "stale pair", artifact.SHA256(), firstPin)
	if err == nil || bad == nil || bad.Published || bad.Selected != before {
		t.Fatalf("unqualified pair: %+v, %v", bad, err)
	}
	assertSelection(first)
	if result, err := s.PushQualifiedStage(ctx, "qualified", source, spec, "new pair", artifact.SHA256(), secondPin); err != nil || !result.Published {
		t.Fatalf("publish qualified pair: %+v, %v", result, err)
	}
	assertSelection(second)
	if _, err := s.RevertStage(ctx, "qualified", "original pair"); err != nil {
		t.Fatal(err)
	}
	assertSelection(first)
	if err := s.Close(ctx); err != nil {
		t.Fatal(err)
	}
	if first.pins.Load() != 0 || second.pins.Load() != 0 || first.owner != nil || second.owner != nil {
		t.Fatal("closing the service did not drain both stage versions' pinned owners")
	}
}
