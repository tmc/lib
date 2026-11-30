package gate7timing

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/experiment"
)

func config(t *testing.T, now time.Time) Config {
	t.Helper()
	return Config{
		Pins: Pins{Protocol: Digest{1}, Runner: Digest{2}, RouteA: Digest{3},
			NVBit: Digest{4}, Fixture: Digest{5}, Tools: Digest{6}},
		LeaseID: "lease-1", LeaseStart: now, ConstantSeed: 11, ShuffledSeed: 22,
		NullSeed: 33, Batch: 2, OutputDir: filepath.Join(t.TempDir(), "timing"),
	}
}

func completeArm(arm Arm) ArmReceipt {
	return ArmReceipt{
		Arm:    arm,
		RouteA: Process{Identity: arm.Instance + "/route-a", Completed: arm.Inputs, Reaped: true},
		NVBit:  Process{Identity: arm.Instance + "/nvbit", Completed: arm.Inputs, Reaped: true},
		Joined: arm.Inputs, FirstOrdinal: 1, LastOrdinal: arm.Inputs,
		Witness: Digest{7}, Artifacts: Digest{8}, Finalized: true,
	}
}

func TestRunQualificationSchedule(t *testing.T) {
	now := time.Now()
	cfg := config(t, now)
	wantArms := []experiment.Arm{
		experiment.Guided, experiment.Constant, experiment.Constant, experiment.Guided,
		experiment.Guided, experiment.Shuffled, experiment.Shuffled, experiment.Guided,
		experiment.Constant, experiment.Constant,
	}
	var gotArms []experiment.Arm
	var gotSeeds []uint64
	r, err := run(t.Context(), cfg, func(_ context.Context, arm Arm, dir string) (ArmReceipt, error) {
		gotArms = append(gotArms, arm.Selector)
		gotSeeds = append(gotSeeds, arm.Seed)
		if arm.Inputs != 4 || arm.Batch != 2 || arm.Pins != cfg.Pins {
			t.Fatalf("wrong arm request %+v", arm)
		}
		entries, err := os.ReadDir(dir)
		if err != nil || len(entries) != 0 || filepath.Base(dir) != arm.Instance {
			t.Fatalf("arm directory %q not fresh: %v, %v", dir, entries, err)
		}
		now = now.Add(time.Second)
		return completeArm(arm), nil
	}, func() time.Time { return now }, 4)
	if err != nil || r.Failure != "" || r.Planned != 10 || r.Validated != 10 ||
		r.Joined != 40 || r.RouteA != 40 || r.NVBit != 40 {
		t.Fatalf("result = %+v, err = %v", r, err)
	}
	if !slices.Equal(gotArms, wantArms) {
		t.Fatalf("selectors = %v, want %v", gotArms, wantArms)
	}
	wantSeeds := []uint64{11, 11, 11, 11, 22, 22, 22, 22, 33, 33}
	if !slices.Equal(gotSeeds, wantSeeds) {
		t.Fatalf("seeds = %v, want %v", gotSeeds, wantSeeds)
	}
	manifest := encodeResult(t, r)
	closure := Closure{LeaseID: cfg.LeaseID, Evidence: Digest{9}, ArmManifest: sha256.Sum256(manifest), Released: true, InventoryVerified: true}
	for _, mutate := range []func(*Closure){
		func(c *Closure) { *c = Closure{} },
		func(c *Closure) { c.LeaseID = "different" },
		func(c *Closure) { c.ExitCode = 1 },
		func(c *Closure) { c.InventoryVerified = false },
		func(c *Closure) { c.ArmManifest = Digest{1} },
	} {
		bad := closure
		mutate(&bad)
		if err := verifyClosure(cfg, manifest, bad, 4); err == nil {
			t.Fatalf("accepted incomplete lease closure %+v", bad)
		}
	}
	if err := verifyClosure(cfg, manifest, closure, 4); err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name   string
		mutate func(*Result)
	}{
		{"changed_null_timing", func(r *Result) {
			r.Attempts[9].Elapsed += time.Second
			r.Attempts[9].EndSinceLease += time.Second
		}},
		{"reordered_arms", func(r *Result) { r.Attempts[1], r.Attempts[2] = r.Attempts[2], r.Attempts[1] }},
		{"wrong_aggregate", func(r *Result) { r.Joined-- }},
		{"reused_process", func(r *Result) { r.Attempts[8].Receipt.RouteA.Identity = r.Attempts[0].Receipt.RouteA.Identity }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			bad := r
			bad.Attempts = slices.Clone(r.Attempts)
			tt.mutate(&bad)
			manifest := encodeResult(t, bad)
			closure.ArmManifest = sha256.Sum256(manifest)
			if err := verifyClosure(cfg, manifest, closure, 4); err == nil {
				t.Fatal("altered manifest passed verification")
			}
		})
	}

}

func encodeResult(t *testing.T, r Result) []byte {
	t.Helper()
	manifest, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	return manifest
}

func TestRunRejectsInvalidReceipt(t *testing.T) {
	for _, tt := range []struct {
		name   string
		at     int
		mutate func(*ArmReceipt)
		want   string
	}{
		{"wrong_instance", 2, func(r *ArmReceipt) { r.Instance = "gc-a1" }, "invalid or incomplete arm receipt"},
		{"missing_ordinal", 2, func(r *ArmReceipt) { r.LastOrdinal-- }, "invalid or incomplete arm receipt"},
		{"reused_child", 2, func(r *ArmReceipt) { r.NVBit.Identity = "gc-a1/nvbit" }, "invalid, reused"},
		{"same_child_roles", 2, func(r *ArmReceipt) { r.NVBit.Identity = r.RouteA.Identity }, "invalid, reused"},
		{"short_child", 2, func(r *ArmReceipt) { r.NVBit.Completed-- }, "invalid, reused"},
		{"uncollected_child", 2, func(r *ArmReceipt) { r.RouteA.Reaped = false }, "invalid, reused"},
		{"failed_exit", 2, func(r *ArmReceipt) { r.RouteA.ExitCode = 1 }, "invalid, reused"},
		{"missing_null", 10, func(r *ArmReceipt) { *r = ArmReceipt{} }, "invalid or incomplete arm receipt"},
		{"wrong_null_pin", 10, func(r *ArmReceipt) { r.Pins.NVBit = Digest{9} }, "invalid or incomplete arm receipt"},
		{"wrong_null_seed", 10, func(r *ArmReceipt) { r.Seed++ }, "invalid or incomplete arm receipt"},
		{"different_null", 10, func(r *ArmReceipt) { r.Witness = Digest{9} }, "null witnesses differ"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			now := time.Now()
			cfg := config(t, now)
			var calls int
			r, err := run(t.Context(), cfg, func(_ context.Context, arm Arm, _ string) (ArmReceipt, error) {
				calls++
				now = now.Add(time.Second)
				receipt := completeArm(arm)
				if calls == tt.at {
					tt.mutate(&receipt)
				}
				return receipt, nil
			}, func() time.Time { return now }, 4)
			if err == nil || !strings.Contains(err.Error(), tt.want) || r.Failure == "" ||
				calls != tt.at || len(r.Attempts) != tt.at || r.Planned != 10 {
				t.Fatalf("calls = %d, result = %+v, err = %v", calls, r, err)
			}
			manifest := encodeResult(t, r)
			closure := Closure{LeaseID: cfg.LeaseID, Evidence: Digest{9}, ArmManifest: sha256.Sum256(manifest), Released: true, InventoryVerified: true}
			if verifyClosure(cfg, manifest, closure, 4) == nil {
				t.Fatal("invalid sequence accepted closure")
			}
		})
	}
}

func TestRunNullTimingBand(t *testing.T) {
	for _, tt := range []struct {
		duration time.Duration
		wantErr  bool
	}{
		{1100 * time.Millisecond, false},
		{1100*time.Millisecond + time.Nanosecond, true},
	} {
		t.Run(fmt.Sprint(tt.duration), func(t *testing.T) {
			now := time.Now()
			cfg := config(t, now)
			r, err := run(t.Context(), cfg, func(_ context.Context, arm Arm, _ string) (ArmReceipt, error) {
				if arm.Instance == "null-2" {
					now = now.Add(tt.duration)
				} else {
					now = now.Add(time.Second)
				}
				return completeArm(arm), nil
			}, func() time.Time { return now }, 4)
			if (err != nil) != tt.wantErr || r.Validated != 10 || r.Joined != 40 {
				t.Fatalf("result = %+v, err = %v", r, err)
			}
		})
	}
}

func TestRunStopsAndPreservesAttempt(t *testing.T) {
	for _, tt := range []struct {
		name    string
		elapsed time.Duration
		want    string
		parent  bool
	}{
		{"stopped", stopAt, "deadline", false},
		{"late_reap", teardownAt, "teardown cutoff", false},
		{"parent_cancel", time.Second, "context canceled", true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			now := time.Now()
			cfg := config(t, now)
			parent, cancel := context.WithCancel(t.Context())
			defer cancel()
			var calls int
			r, err := run(parent, cfg, func(ctx context.Context, arm Arm, _ string) (ArmReceipt, error) {
				calls++
				if _, ok := ctx.Deadline(); !ok {
					t.Fatal("child run missing deadline")
				}
				if calls == 1 {
					now = now.Add(time.Second)
					return completeArm(arm), nil
				}
				if tt.parent {
					cancel()
					if err := ctx.Err(); !errors.Is(err, context.Canceled) {
						t.Fatalf("parent cancellation not visible to child: %v", err)
					}
				}
				now = cfg.LeaseStart.Add(tt.elapsed)
				receipt := completeArm(arm)
				receipt.Joined = 1
				return receipt, errors.New("runner retained partial evidence")
			}, func() time.Time { return now }, 4)
			if err == nil || !strings.Contains(err.Error(), tt.want) || calls != 2 ||
				r.Validated != 1 || r.Joined != 4 || len(r.Attempts) != 2 || r.Attempts[1].Receipt.Joined != 1 {
				t.Fatalf("calls = %d, result = %+v, err = %v", calls, r, err)
			}
		})
	}
}

func TestRunUsesFrozenBudgetAndRefusesOutputReuse(t *testing.T) {
	base := config(t, time.Now())
	protocol, err := CheckProtocol(FrozenProtocol())
	if err != nil {
		t.Fatal(err)
	}
	base.Pins.Protocol = protocol.Digest()
	cfg, err := protocol.Config(base.Pins, base.LeaseID, base.LeaseStart, base.OutputDir)
	if err != nil {
		t.Fatal(err)
	}
	probe := errors.New("host-only test stopped before launch")
	calls := 0
	runArm := func(_ context.Context, arm Arm, _ string) (ArmReceipt, error) {
		calls++
		if arm.Inputs != 100_000 {
			t.Fatalf("production budget = %d", arm.Inputs)
		}
		return ArmReceipt{}, probe
	}
	if r, err := Run(t.Context(), cfg, runArm); !errors.Is(err, probe) ||
		calls != 1 || r.Planned != 10 || r.Validated != 0 {
		t.Fatalf("calls = %d, result = %+v, err = %v", calls, r, err)
	}
	if r, err := Run(t.Context(), cfg, runArm); err == nil ||
		!strings.Contains(err.Error(), "directory") || calls != 1 || len(r.Attempts) != 0 {
		t.Fatalf("reused output: calls = %d, result = %+v, err = %v", calls, r, err)
	}
}

func TestRunCountsSetupAgainstLeaseWindow(t *testing.T) {
	now := time.Now()
	cfg := config(t, now.Add(-stopAt))
	r, err := run(t.Context(), cfg, func(context.Context, Arm, string) (ArmReceipt, error) {
		t.Fatal("expired setup started an arm")
		return ArmReceipt{}, nil
	}, func() time.Time { return now }, 4)
	if err == nil || !strings.Contains(err.Error(), "start window") ||
		r.Planned != 10 || r.Validated != 0 || len(r.Attempts) != 0 {
		t.Fatalf("result = %+v, err = %v", r, err)
	}
}
