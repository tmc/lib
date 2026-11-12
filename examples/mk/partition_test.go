package main

import (
	"bytes"
	"context"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"testing"
	"time"
)

func TestRunPartitionedMegakernelSimulate(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	cfg := PartitionConfig{
		Mode:        "simulate",
		TargetArch:  "sm_121a",
		TrainSMs:    36,
		ServeSMs:    8,
		SimSMs:      4,
		TrainSteps:  16,
		ServeTokens: 12,
		SimFrames:   8,
	}
	rep, frameRGB, err := RunPartitionedMegakernel(ctx, cfg)
	if err != nil {
		t.Fatalf("RunPartitionedMegakernel(simulate): %v", err)
	}
	if rep.PersistentLaunches != 1 {
		t.Errorf("PersistentLaunches = %d, want 1", rep.PersistentLaunches)
	}
	if rep.BaselineOpLaunches <= rep.PersistentLaunches {
		t.Errorf("BaselineOpLaunches = %d, want > %d", rep.BaselineOpLaunches, rep.PersistentLaunches)
	}
	if rep.LaunchReductionFactor <= 1.0 {
		t.Errorf("LaunchReductionFactor = %f, want > 1.0", rep.LaunchReductionFactor)
	}
	if rep.PTXMergedFunctions < 2 {
		t.Errorf("PTXMergedFunctions = %d, want >= 2", rep.PTXMergedFunctions)
	}
	if !(rep.FinalLoss < rep.InitialLoss) {
		t.Errorf("FinalLoss (%f) not less than InitialLoss (%f)", rep.FinalLoss, rep.InitialLoss)
	}
	if len(rep.ServedTokens) == 0 || rep.ServedText == "" {
		t.Errorf("expected non-empty ServedTokens and ServedText, got %v / %q", rep.ServedTokens, rep.ServedText)
	}
	if rep.SimFramesRendered != int(cfg.SimFrames) {
		t.Errorf("SimFramesRendered = %d, want %d", rep.SimFramesRendered, cfg.SimFrames)
	}
	if len(frameRGB) != 64*64*3 {
		t.Errorf("len(frameRGB) = %d, want %d", len(frameRGB), 64*64*3)
	}
	if !rep.AdamWVerified || !rep.ReadyHeaderIncluded {
		t.Errorf("AdamWVerified=%v ReadyHeaderIncluded=%v, want both true", rep.AdamWVerified, rep.ReadyHeaderIncluded)
	}
}

func TestPartitionDashboardEndpoints(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	rep, frameRGB, err := RunPartitionedMegakernel(ctx, PartitionConfig{
		Mode:        "simulate",
		TargetArch:  "sm_121a",
		TrainSteps:  8,
		ServeTokens: 8,
		SimFrames:   4,
	})
	if err != nil {
		t.Fatalf("RunPartitionedMegakernel: %v", err)
	}

	h := NewPartitionDashboardHandler(rep, frameRGB)

	t.Run("GET /", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/", nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, want 200", rec.Code)
		}
		body := rec.Body.String()
		for _, want := range []string{
			"Panel 1: Online Training",
			"Panel 2: Live Token Stream",
			"Panel 3: 35 fps GPU Raycast Viewport",
		} {
			if !strings.Contains(body, want) {
				t.Errorf("dashboard HTML missing %q", want)
			}
		}
	})

	t.Run("GET /api/report", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/api/report", nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, want 200", rec.Code)
		}
		var got PartitionReport
		if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
			t.Fatalf("decode JSON report: %v", err)
		}
		if got.PersistentLaunches != 1 {
			t.Errorf("PersistentLaunches = %d, want 1", got.PersistentLaunches)
		}
	})

	t.Run("GET /events", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/events", nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, want 200", rec.Code)
		}
		if ct := rec.Header().Get("Content-Type"); !strings.Contains(ct, "text/event-stream") {
			t.Errorf("Content-Type = %q, want text/event-stream", ct)
		}
		if !strings.Contains(rec.Body.String(), "event: step") {
			t.Errorf("SSE body missing event: step")
		}
	})

	t.Run("GET /frame.ppm", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/frame.ppm", nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, want 200", rec.Code)
		}
		const header = "P6\n64 64\n255\n"
		data := rec.Body.Bytes()
		if !bytes.HasPrefix(data, []byte(header)) {
			t.Fatalf("PPM response missing header %q", header)
		}
		if len(data) != len(header)+64*64*3 {
			t.Errorf("PPM byte length = %d, want %d", len(data), len(header)+64*64*3)
		}
	})
}

func TestPartitionSubcommandCLI(t *testing.T) {
	var stdout, stderr bytes.Buffer
	code := run([]string{"partition", "-mode", "simulate", "-arch", "sm_121a", "-steps", "8", "-tokens", "8", "-frames", "4", "-json"}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("mk partition exited %d: %s", code, stderr.String())
	}
	var rep PartitionReport
	if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
		t.Fatalf("unmarshal CLI JSON: %v", err)
	}
	if rep.PersistentLaunches != 1 {
		t.Errorf("PersistentLaunches = %d, want 1", rep.PersistentLaunches)
	}
}

func TestRunPartitionedMegakernelNative(t *testing.T) {
	if os.Getenv("MK_NATIVE_TEST") != "1" {
		t.Skip("native qualification pending: MK_NATIVE_TEST=1 required")
	}
	if err := requireMKNativeLock(os.Getenv, "MK_NATIVE_TEST"); err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}

	target := os.Getenv("MK_NATIVE_ARCH")
	if target == "" {
		target = "sm_121a"
	}

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	simCfg := PartitionConfig{
		Mode:        "simulate",
		TargetArch:  target,
		TrainSMs:    36,
		ServeSMs:    8,
		SimSMs:      4,
		TrainSteps:  32,
		ServeTokens: 24,
		SimFrames:   16,
	}
	simRep, simFrame, err := RunPartitionedMegakernel(ctx, simCfg)
	if err != nil {
		t.Fatalf("RunPartitionedMegakernel(simulate): %v", err)
	}

	natCfg := simCfg
	natCfg.Mode = "native"
	natRep, natFrame, err := RunPartitionedMegakernel(ctx, natCfg)
	if err != nil {
		t.Fatalf("RunPartitionedMegakernel(native): %v", err)
	}

	if natRep.PersistentLaunches != 1 {
		t.Errorf("native PersistentLaunches = %d, want 1", natRep.PersistentLaunches)
	}
	if !(natRep.FinalLoss < natRep.InitialLoss) {
		t.Errorf("native FinalLoss (%f) not less than InitialLoss (%f)", natRep.FinalLoss, natRep.InitialLoss)
	}
	if natRep.SimFramesRendered != int(natCfg.SimFrames) {
		t.Errorf("native SimFramesRendered = %d, want %d", natRep.SimFramesRendered, natCfg.SimFrames)
	}
	if math.Abs(float64(natRep.InitialLoss-simRep.InitialLoss)) > 1e-6 {
		t.Errorf("InitialLoss mismatch: native=0x%08x (%f) vs simulate=0x%08x (%f)",
			math.Float32bits(natRep.InitialLoss), natRep.InitialLoss,
			math.Float32bits(simRep.InitialLoss), simRep.InitialLoss)
	}
	if math.Abs(float64(natRep.FinalLoss-simRep.FinalLoss)) > 1e-6 {
		t.Errorf("FinalLoss mismatch: native=0x%08x (%f) vs simulate=0x%08x (%f)",
			math.Float32bits(natRep.FinalLoss), natRep.FinalLoss,
			math.Float32bits(simRep.FinalLoss), simRep.FinalLoss)
	}
	// Served tokens are not compared for equality: the native serve role
	// reads weights the train role is still publishing, while simulate
	// serves from the final weights. See [cudamega.PartitionedProgram.SimulateCPU].
	if len(natRep.ServedTokens) != len(simRep.ServedTokens) || natRep.ServedText == "" {
		t.Errorf("ServedTokens length/text mismatch: native=%v (%q) vs simulate=%v",
			natRep.ServedTokens, natRep.ServedText, simRep.ServedTokens)
	}
	for i, tok := range natRep.ServedTokens {
		if tok < 1 || tok > 251 {
			t.Errorf("native ServedTokens[%d] = %d out of range [1, 251]", i, tok)
		}
	}
	if !slices.Equal(natRep.FrameChecksums, simRep.FrameChecksums) {
		t.Errorf("FrameChecksums mismatch: native=%v vs simulate=%v", natRep.FrameChecksums, simRep.FrameChecksums)
	}
	if !bytes.Equal(natFrame, simFrame) {
		t.Errorf("LastFrameRGB mismatch between native and simulate (%d bytes)", len(natFrame))
	}
}

func TestPartitionRequiresTarget(t *testing.T) {
	_, _, err := RunPartitionedMegakernel(context.Background(), PartitionConfig{Mode: "simulate", TrainSteps: 1, ServeTokens: 1, SimFrames: 1})
	if err == nil || !strings.Contains(err.Error(), "no target arch") {
		t.Fatalf("RunPartitionedMegakernel with no TargetArch: err = %v, want no target arch", err)
	}
	var stdout, stderr bytes.Buffer
	if code := run([]string{"partition", "-mode", "simulate"}, &stdout, &stderr); code == 0 || !strings.Contains(stderr.String(), "give -arch or -device") {
		t.Fatalf("mk partition with no target: code %d stderr %q", code, stderr.String())
	}
}
