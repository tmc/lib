package mega_test

import (
	"context"
	"fmt"
	"math"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	obs_iket "github.com/tmc/lib/nvidia/x/obs/iket"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

func syntheticRoleTrace(trainDur, serveDur, simDur uint64) *obs_iket.Trace {
	return &obs_iket.Trace{
		StringTable: []string{
			"train_Forward",
			"serve_DecodeProj",
			"sim_RaycastColumns",
		},
		LocationTable: []obs_iket.Location{
			{CTAID: [3]int{0, 0, 0}, WarpID: 0},
			{CTAID: [3]int{1, 0, 0}, WarpID: 0},
			{CTAID: [3]int{2, 0, 0}, WarpID: 0},
		},
		Launches: []obs_iket.Launch{
			{
				KernelName: "cudamega_partitioned_tri_worker_iket",
				GridDimX:   48, GridDimY: 1, GridDimZ: 1,
				BlockDimX: 128, BlockDimY: 1, BlockDimZ: 1,
				Ranges: []obs_iket.Range{
					{WarpLocIdxs: []int{0}, StartTs: 1000, EndTs: 1000 + trainDur, RangeNameIdx: 0},
					{WarpLocIdxs: []int{1}, StartTs: 1000, EndTs: 1000 + serveDur, RangeNameIdx: 1},
					{WarpLocIdxs: []int{2}, StartTs: 1000, EndTs: 1000 + simDur, RangeNameIdx: 2},
				},
			},
		},
	}
}

func TestRecommendRoleSplitIKET(t *testing.T) {
	baseSplit := mega.RoleSplit{
		TrainSMs:      36,
		ServeSMs:      8,
		SimSMs:        4,
		BlocksPerSM:   1,
		ThreadsPerCTA: 128,
	}

	prog, err := mega.DefaultPartitionedProgram(baseSplit, 6, 4, 3)
	if err != nil {
		t.Fatalf("DefaultPartitionedProgram: %v", err)
	}
	simTrace, err := prog.SimulateIKETTrace()
	if err != nil {
		t.Fatalf("SimulateIKETTrace: %v", err)
	}

	tests := []struct {
		name           string
		split          mega.RoleSplit
		trace          *obs_iket.Trace
		target         mega.RoleSplitTarget
		wantReason     string
		wantBottleneck mega.Role
		wantChanged    bool
		check          func(t *testing.T, r *mega.RoleRebalanceReceipt)
	}{
		{
			name:  "serve_p99_exceeded_from_simulated_trace",
			split: baseSplit,
			trace: simTrace,
			target: mega.RoleSplitTarget{
				TotalSMs:      48,
				MaxServeP99Ns: 100,
				MaxSimP99Ns:   1000,
			},
			wantReason:     "serve_p99_exceeded",
			wantBottleneck: mega.RoleServe,
			wantChanged:    true,
			check: func(t *testing.T, r *mega.RoleRebalanceReceipt) {
				if !(r.Recommended.ServeSMs > r.Original.ServeSMs) {
					t.Errorf("Recommended.ServeSMs = %d, want > %d", r.Recommended.ServeSMs, r.Original.ServeSMs)
				}
				if r.Recommended.TotalSMs() != r.Original.TotalSMs() {
					t.Errorf("TotalSMs = %d, want %d", r.Recommended.TotalSMs(), r.Original.TotalSMs())
				}
			},
		},
		{
			name:  "sim_p99_exceeded",
			split: baseSplit,
			trace: syntheticRoleTrace(2000, 300, 900),
			target: mega.RoleSplitTarget{
				TotalSMs:      48,
				MaxServeP99Ns: 1000,
				MaxSimP99Ns:   500,
			},
			wantReason:     "sim_p99_exceeded",
			wantBottleneck: mega.RoleSim,
			wantChanged:    true,
			check: func(t *testing.T, r *mega.RoleRebalanceReceipt) {
				if !(r.Recommended.SimSMs > r.Original.SimSMs) {
					t.Errorf("Recommended.SimSMs = %d, want > %d", r.Recommended.SimSMs, r.Original.SimSMs)
				}
				if r.Recommended.TotalSMs() != r.Original.TotalSMs() {
					t.Errorf("TotalSMs = %d, want %d", r.Recommended.TotalSMs(), r.Original.TotalSMs())
				}
			},
		},
		{
			name:  "reclaim_serve_headroom_to_train",
			split: baseSplit,
			trace: syntheticRoleTrace(4000, 100, 200),
			target: mega.RoleSplitTarget{
				TotalSMs:      48,
				MaxServeP99Ns: 500,
				MaxSimP99Ns:   500,
				MinServeSMs:   4,
			},
			wantReason:     "reclaim_serve_headroom_to_train",
			wantBottleneck: mega.RoleTrain,
			wantChanged:    true,
			check: func(t *testing.T, r *mega.RoleRebalanceReceipt) {
				if !(r.Recommended.TrainSMs > r.Original.TrainSMs) {
					t.Errorf("Recommended.TrainSMs = %d, want > %d", r.Recommended.TrainSMs, r.Original.TrainSMs)
				}
				if !(r.Recommended.ServeSMs < r.Original.ServeSMs) {
					t.Errorf("Recommended.ServeSMs = %d, want < %d", r.Recommended.ServeSMs, r.Original.ServeSMs)
				}
				if r.Recommended.ServeSMs < 4 {
					t.Errorf("Recommended.ServeSMs = %d, violated MinServeSMs=4", r.Recommended.ServeSMs)
				}
			},
		},
		{
			name:  "train_dominant_when_no_serve_headroom_rule",
			split: baseSplit,
			trace: syntheticRoleTrace(5000, 400, 200),
			target: mega.RoleSplitTarget{
				TotalSMs:      48,
				MaxServeP99Ns: 600,
				MaxSimP99Ns:   500,
				MinServeSMs:   4,
			},
			wantReason:     "train_dominant",
			wantBottleneck: mega.RoleTrain,
			wantChanged:    true,
			check: func(t *testing.T, r *mega.RoleRebalanceReceipt) {
				if r.Recommended.TrainSMs != r.Original.TrainSMs+1 {
					t.Errorf("Recommended.TrainSMs = %d, want %d", r.Recommended.TrainSMs, r.Original.TrainSMs+1)
				}
			},
		},
		{
			name:  "balanced_at_floor",
			split: baseSplit,
			trace: syntheticRoleTrace(1000, 600, 600),
			target: mega.RoleSplitTarget{
				TotalSMs:      48,
				MaxServeP99Ns: 1000,
				MaxSimP99Ns:   1000,
				MinServeSMs:   8,
			},
			wantReason:     "balanced",
			wantBottleneck: mega.RoleTrain,
			wantChanged:    false,
			check: func(t *testing.T, r *mega.RoleRebalanceReceipt) {
				if r.Recommended != r.Original {
					t.Errorf("Recommended = %+v, want unchanged %+v", r.Recommended, r.Original)
				}
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rec, err := mega.RecommendRoleSplitIKET(tc.split, tc.trace, tc.target)
			if err != nil {
				t.Fatalf("RecommendRoleSplitIKET: %v", err)
			}
			if rec.Reason != tc.wantReason {
				t.Errorf("Reason = %q, want %q", rec.Reason, tc.wantReason)
			}
			if rec.BottleneckRole != tc.wantBottleneck {
				t.Errorf("BottleneckRole = %v, want %v", rec.BottleneckRole, tc.wantBottleneck)
			}
			if rec.Changed != tc.wantChanged {
				t.Errorf("Changed = %v, want %v", rec.Changed, tc.wantChanged)
			}
			if err := rec.Recommended.Validate(); err != nil {
				t.Errorf("Recommended.Validate: %v", err)
			}
			tc.check(t, rec)
		})
	}

	errTests := []struct {
		name   string
		split  mega.RoleSplit
		trace  *obs_iket.Trace
		target mega.RoleSplitTarget
	}{
		{
			name:   "nil_trace",
			split:  baseSplit,
			trace:  nil,
			target: mega.RoleSplitTarget{TotalSMs: 48},
		},
		{
			name:   "mismatched_total_sms",
			split:  baseSplit,
			trace:  simTrace,
			target: mega.RoleSplitTarget{TotalSMs: 64},
		},
		{
			name:   "invalid_role_split",
			split:  mega.RoleSplit{TrainSMs: 0, ServeSMs: 8, SimSMs: 4, BlocksPerSM: 1, ThreadsPerCTA: 128},
			trace:  simTrace,
			target: mega.RoleSplitTarget{TotalSMs: 12},
		},
		{
			name:  "floors_exceed_total_sms",
			split: baseSplit,
			trace: simTrace,
			target: mega.RoleSplitTarget{
				TotalSMs:    48,
				MinTrainSMs: 40,
				MinServeSMs: 8,
				MinSimSMs:   4,
			},
		},
	}

	for _, tc := range errTests {
		t.Run("error_"+tc.name, func(t *testing.T) {
			if _, err := mega.RecommendRoleSplitIKET(tc.split, tc.trace, tc.target); err == nil {
				t.Fatalf("expected error for %s, got nil", tc.name)
			}
		})
	}

	if err := (mega.RoleSplitTarget{TotalSMs: 2}).Validate(); err == nil {
		t.Fatal("expected error for RoleSplitTarget{TotalSMs: 2}.Validate()")
	}
}

func ExampleRecommendRoleSplitIKET() {
	split := mega.RoleSplit{
		TrainSMs:      36,
		ServeSMs:      8,
		SimSMs:        4,
		BlocksPerSM:   1,
		ThreadsPerCTA: 128,
	}
	prog, err := mega.DefaultPartitionedProgram(split, 6, 4, 3)
	if err != nil {
		panic(err)
	}
	trace, err := prog.SimulateIKETTrace()
	if err != nil {
		panic(err)
	}
	rec, err := mega.RecommendRoleSplitIKET(split, trace, mega.RoleSplitTarget{
		TotalSMs:      48,
		MaxServeP99Ns: 100,
		MaxSimP99Ns:   1000,
	})
	if err != nil {
		panic(err)
	}
	fmt.Printf("reason=%s bottleneck=%s changed=%v serve_sms=%d->%d total_sms=%d\n",
		rec.Reason,
		rec.BottleneckRole,
		rec.Changed,
		rec.Original.ServeSMs,
		rec.Recommended.ServeSMs,
		rec.Recommended.TotalSMs(),
	)
	// Output:
	// reason=serve_p99_exceeded bottleneck=serve changed=true serve_sms=8->12 total_sms=48
}

func TestPartitionNativeAutotuneRoleSplitIKET(t *testing.T) {
	requirePartitionNativeGate(t)

	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("open device 0: %v", err)
	}
	defer func() {
		if err := dev.Close(); err != nil {
			t.Errorf("close device: %v", err)
		}
	}()

	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("create stream: %v", err)
	}
	defer func() {
		if err := stream.Close(); err != nil {
			t.Errorf("close stream: %v", err)
		}
	}()

	split := mega.RoleSplit{
		TrainSMs:      36,
		ServeSMs:      8,
		SimSMs:        4,
		BlocksPerSM:   1,
		ThreadsPerCTA: 128,
	}
	prog, err := mega.DefaultPartitionedProgram(split, 8, 6, 4)
	if err != nil {
		t.Fatalf("DefaultPartitionedProgram: %v", err)
	}

	initWeights := make([]float32, 64)
	for i := range initWeights {
		initWeights[i] = float32(math.Sin(float64(i+1)*0.23)) * 0.4
	}
	dataTokens := make([]int32, 32)
	for i := range dataTokens {
		dataTokens[i] = int32((i*7 + 5) % 31)
	}
	promptTokens := []int32{3, 11, 7, 19, 23, 5, 13, 29}

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	target := partitionNativeTarget(t, dev)
	splitTarget := mega.RoleSplitTarget{
		TotalSMs:      48,
		MaxServeP99Ns: 1,
		MinTrainSMs:   4,
		MinServeSMs:   2,
		MinSimSMs:     2,
	}
	profCfg := obs_iket.RingConfig{Rings: 64, Capacity: 4096}

	lastReceipt, history, err := mega.AutotunePartitionedRoleSplitIKET(
		ctx,
		dev,
		stream,
		target,
		prog,
		splitTarget,
		2,
		profCfg,
		initWeights,
		dataTokens,
		promptTokens,
	)
	if err != nil {
		t.Fatalf("AutotunePartitionedRoleSplitIKET(%s): %v", target, err)
	}
	if lastReceipt == nil || lastReceipt.Run == nil {
		t.Fatal("AutotunePartitionedRoleSplitIKET returned nil receipt")
	}
	if len(history) < 1 {
		t.Fatalf("len(history) = %d, want >= 1", len(history))
	}
	if !(history[0].Recommended.ServeSMs > history[0].Original.ServeSMs) {
		t.Errorf("round 0 ServeSMs = %d -> %d, want increase", history[0].Original.ServeSMs, history[0].Recommended.ServeSMs)
	}

	// Refusal control: rounds = 0 must be rejected.
	_, _, refusedErr := mega.AutotunePartitionedRoleSplitIKET(
		ctx,
		dev,
		stream,
		target,
		prog,
		splitTarget,
		0,
		profCfg,
		initWeights,
		dataTokens,
		promptTokens,
	)

	plantedCount := 0
	if history[0].Changed {
		plantedCount = 1
	}

	if err := cudatest.Assert(
		cudatest.Refused{
			Site:     "AutotunePartitionedRoleSplitIKET with rounds=0",
			Rejected: refusedErr != nil,
			Ran:      true,
		},
		cudatest.Planted{
			Site:     "MaxServeP99Ns=1 triggers RoleSplit rebalance",
			Reported: plantedCount,
			Ran:      true,
		},
	); err != nil {
		t.Fatal(err)
	}
	t.Logf("Native AutotunePartitionedRoleSplitIKET verified on %s: rounds=%d serve_sms=%d->%d reason=%s",
		target, len(history), history[0].Original.ServeSMs, history[len(history)-1].Recommended.ServeSMs, history[0].Reason)
}
