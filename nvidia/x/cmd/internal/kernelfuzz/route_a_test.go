package kernelfuzz

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

func TestRouteAPlanTapeParity(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	t.Run("k4_plan_matches_evalk4", func(t *testing.T) {
		w := compileOrSkip(t, K4DetKernel(true, false, 4096, true))
		for _, tape := range [][]byte{{0, 0, 0, 1, 2}, {0, 0, 1, 3, 4}} {
			direct, err := EvalK4(ctx, w, tape)
			if err != nil {
				t.Fatalf("EvalK4: %v", err)
			}
			plan := DecodeK4RouteAPlan(tape, false, 48)
			replayed, err := ReplayOnHostemu(ctx, w, plan)
			if err != nil {
				t.Fatalf("ReplayOnHostemu(K4): %v", err)
			}
			if replayed.Status != direct.Status || replayed.ScheduleHash != direct.ScheduleHash ||
				(replayed.FP64Err == nil) != (direct.FP64Err == nil) {
				t.Fatalf("K4 mismatch: direct=(%v %#x %v) replay=(%v %#x %v)",
					direct.Status, direct.ScheduleHash, direct.FP64Err,
					replayed.Status, replayed.ScheduleHash, replayed.FP64Err)
			}
		}
	})

	t.Run("k5_plan_matches_evalk5", func(t *testing.T) {
		wBug := compileOrSkip(t, K5DetKernel(false, 4096, true))
		wFix := compileOrSkip(t, K5DetKernel(true, 4096, true))
		// Mode byte selects ragged shape + outlier channel.
		tape := []byte{2, 1, 2, 1, 5, 9, 13, 17, 21, 25, 29, 33}
		plan := DecodeK5RouteAPlan(tape)

		dBug, err := EvalK5(ctx, wBug, tape)
		if err != nil {
			t.Fatalf("EvalK5(bug): %v", err)
		}
		rBug, err := ReplayOnHostemu(ctx, wBug, plan)
		if err != nil {
			t.Fatalf("ReplayOnHostemu(K5 bug): %v", err)
		}
		if rBug.ScheduleHash != dBug.ScheduleHash || (rBug.FP64Err == nil) != (dBug.FP64Err == nil) {
			t.Fatalf("K5 bug parity mismatch: direct=(%#x %v) replay=(%#x %v)",
				dBug.ScheduleHash, dBug.FP64Err, rBug.ScheduleHash, rBug.FP64Err)
		}

		rFix, err := ReplayOnHostemu(ctx, wFix, plan)
		if err != nil {
			t.Fatalf("ReplayOnHostemu(K5 fix): %v", err)
		}
		if rFix.Status != hostemu.DetOK || rFix.FP64Err != nil || len(rFix.Hazards) != 0 {
			t.Fatalf("K5 fix replay failed: status=%v fp64=%v hazards=%d", rFix.Status, rFix.FP64Err, len(rFix.Hazards))
		}
	})

	t.Run("k7_plan_matches_evalk7", func(t *testing.T) {
		w := compileOrSkip(t, K7DetKernel(4096, true))
		cfg := K7Config{N: 32, MaxRetries: 1000, GridX: 2, MaxSteps: 200_000}
		tape := []byte{1, 2, 3, 4}
		direct, err := EvalK7CounterBoundedRetry(ctx, w, cfg, tape)
		if err != nil {
			t.Fatalf("EvalK7: %v", err)
		}
		replayed, err := ReplayOnHostemu(ctx, w, DecodeK7RouteAPlan(cfg, tape))
		if err != nil {
			t.Fatalf("ReplayOnHostemu(K7): %v", err)
		}
		if replayed.Status != hostemu.DetOK || replayed.FP64Err != nil ||
			replayed.ScheduleHash != direct.ScheduleHash || replayed.Steps != direct.Steps {
			t.Fatalf("K7 parity mismatch: direct=(%v %#x steps=%d %v) replay=(%v %#x steps=%d %v)",
				direct.Status, direct.ScheduleHash, direct.Steps, direct.FP64Err,
				replayed.Status, replayed.ScheduleHash, replayed.Steps, replayed.FP64Err)
		}
	})

	t.Run("k8_plan_matches_evalk8", func(t *testing.T) {
		wBug := compileOrSkip(t, K8DetKernel(false, 4096, true))
		wFix := compileOrSkip(t, K8DetKernel(true, 4096, true))
		// Find a tape that catches buggy K8 via DecodeTensor(DTypeFP8E4M3).
		var caught []byte
		for b0 := range 32 {
			tp := []byte{byte(b0), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}
			o, err := EvalK8FP8E4M3(ctx, wBug, tp)
			if err != nil {
				t.Fatalf("EvalK8: %v", err)
			}
			if o.FP64Err != nil {
				caught = tp
				break
			}
		}
		if caught == nil {
			t.Fatal("failed to find K8 catching tape")
		}
		plan := DecodeK8RouteAPlan(caught)
		rBug, err := ReplayOnHostemu(ctx, wBug, plan)
		if err != nil {
			t.Fatalf("ReplayOnHostemu(K8 bug): %v", err)
		}
		if rBug.FP64Err == nil {
			t.Fatal("K8 bug replay unexpectedly passed")
		}
		rFix, err := ReplayOnHostemu(ctx, wFix, plan)
		if err != nil {
			t.Fatalf("ReplayOnHostemu(K8 fix): %v", err)
		}
		if rFix.Status != hostemu.DetOK || rFix.FP64Err != nil || len(rFix.Hazards) != 0 {
			t.Fatalf("K8 fix replay failed: status=%v fp64=%v hazards=%d", rFix.Status, rFix.FP64Err, len(rFix.Hazards))
		}
	})
}

func TestRouteAK3RaggedOOBHostReplay(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	// Find a tape where DecodeK3RouteAPlan yields a ragged Cols (not a multiple of 32).
	var raggedTape []byte
	var raggedPlan RouteAPlan
	for b1 := range 16 {
		tp := []byte{0, byte(b1), 0, 7, 11, 13, 17, 19}
		p := DecodeK3RouteAPlan(tp)
		if int(p.Scalars[0])%32 != 0 {
			raggedTape = tp
			raggedPlan = p
			break
		}
	}
	if raggedTape == nil {
		t.Fatal("failed to find ragged K3 tape")
	}

	// Buggy K3 under ASan must catch exact-size OOB on the ragged tail.
	wBug := compileOrSkip(t, K3DetKernel(false, 4096, false, "-fsanitize=address"))
	_, bugErr := ReplayOnHostemu(ctx, wBug, raggedPlan)
	if bugErr == nil {
		t.Fatalf("expected ASan OOB on buggy K3 (n=%d grid.x=%d), got nil", raggedPlan.Scalars[0], raggedPlan.Grid.X)
	}
	if !strings.Contains(bugErr.Error(), "AddressSanitizer") && !strings.Contains(bugErr.Error(), "heap-buffer-overflow") {
		t.Fatalf("expected AddressSanitizer error for buggy K3, got: %v", bugErr)
	}

	// Fixed K3 passes the exact same ragged tape with 0 hazards and exact FP64.
	wFix := compileOrSkip(t, K3DetKernel(true, 4096, false, "-fsanitize=address"))
	fixOut, err := ReplayOnHostemu(ctx, wFix, raggedPlan)
	if err != nil {
		t.Fatalf("ReplayOnHostemu(K3 fix): %v", err)
	}
	if fixOut.Status != hostemu.DetOK || fixOut.FP64Err != nil || len(fixOut.Hazards) != 0 {
		t.Fatalf("K3 fix failed: status=%v fp64=%v hazards=%d", fixOut.Status, fixOut.FP64Err, len(fixOut.Hazards))
	}
}

func TestRouteAK4SafeGridGuard(t *testing.T) {
	t.Parallel()

	// Tape picking SMCount=48 (index 1 in {188, 48}): with spinHang=true,
	// grid.x=48 < 64 would hang hardware and must be marked GPUSafe=false.
	unsafePlan := DecodeK4RouteAPlan([]byte{0, 0, 1}, true, 48)
	if unsafePlan.Grid.X != 48 {
		t.Fatalf("grid.x = %d, want 48", unsafePlan.Grid.X)
	}
	if err := CheckPlanGPUSafety(unsafePlan, 48); !errors.Is(err, ErrUnsafeGPUPlan) {
		t.Fatalf("CheckPlanGPUSafety(spinHang grid=48) = %v, want ErrUnsafeGPUPlan", err)
	}

	// Tape picking SMCount=188 with residentBlocks=48 also exceeds resident capacity.
	oversubPlan := DecodeK4RouteAPlan([]byte{0, 0, 0}, true, 48)
	if oversubPlan.Grid.X != 188 {
		t.Fatalf("grid.x = %d, want 188", oversubPlan.Grid.X)
	}
	if err := CheckPlanGPUSafety(oversubPlan, 48); !errors.Is(err, ErrUnsafeGPUPlan) {
		t.Fatalf("CheckPlanGPUSafety(spinHang grid=188 resident=48) = %v, want ErrUnsafeGPUPlan", err)
	}

	// Non-spinning K4 or cooperative grid <= residentBlocks passes guard.
	safePlan := DecodeK4RouteAPlan([]byte{0, 0, 1}, false, 48)
	if err := CheckPlanGPUSafety(safePlan, 48); err != nil {
		t.Fatalf("CheckPlanGPUSafety(safe K4) = %v, want nil", err)
	}
}
