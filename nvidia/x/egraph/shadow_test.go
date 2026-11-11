package egraph

import (
	"context"
	"errors"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudagraph"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudatest"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

type mockShadowExecutor struct {
	mu        sync.Mutex
	latencies map[string]time.Duration
	calls     []string
	err       error
}

func (m *mockShadowExecutor) ExecuteShadow(ctx context.Context, s *cuda.Stream, cand TuningCandidate) (time.Duration, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.calls = append(m.calls, cand.Key())
	if m.err != nil {
		return 0, m.err
	}
	if dur, ok := m.latencies[cand.Key()]; ok {
		return dur, nil
	}
	return 50 * time.Microsecond, nil
}

type mockGraphUpdater struct {
	mu            sync.Mutex
	launchErr     error // returned by SetKernelNodeLaunch
	argErr        error // returned by UpdateKernelNode
	calls         []string
	gridUpdates   []driver.Dim3
	launchUpdates [][2]driver.Dim3 // grid, block
	paramUpdates  []driver.KernelNodeParams
	argUpdates    [][]any
	nodeUpdates   []cudagraph.KernelNodeUpdate
	node          mockNode // committed state
}

func (m *mockGraphUpdater) updates() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return len(m.gridUpdates) + len(m.launchUpdates) + len(m.paramUpdates) + len(m.argUpdates) + len(m.nodeUpdates)
}

// mockNode is the launch state a mockGraphUpdater commits, all or nothing.
type mockNode struct {
	grid, block driver.Dim3
	args        []any
}

func (m *mockGraphUpdater) commit(grid, block driver.Dim3, args []any) {
	if grid != (driver.Dim3{}) {
		m.node.grid = grid
	}
	if block != (driver.Dim3{}) {
		m.node.block = block
	}
	if len(args) > 0 {
		m.node.args = args
	}
}

func (m *mockGraphUpdater) SetKernelNodeLaunch(node *cudagraph.Node, grid, block driver.Dim3, args ...any) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.calls = append(m.calls, "launch")
	if m.launchErr != nil {
		return m.launchErr
	}
	m.launchUpdates = append(m.launchUpdates, [2]driver.Dim3{grid, block})
	if len(args) > 0 {
		m.argUpdates = append(m.argUpdates, args)
	}
	m.commit(grid, block, args)
	return nil
}

func (m *mockGraphUpdater) SetKernelNodeGrid(node *cudagraph.Node, grid driver.Dim3) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.calls = append(m.calls, "grid")
	m.gridUpdates = append(m.gridUpdates, grid)
	m.commit(grid, driver.Dim3{}, nil)
	return nil
}

func (m *mockGraphUpdater) SetKernelNodeParams(node *cudagraph.Node, params *driver.KernelNodeParams) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if params != nil {
		m.paramUpdates = append(m.paramUpdates, *params)
	}
	return nil
}

func (m *mockGraphUpdater) UpdateKernelNode(node *cudagraph.Node, grid driver.Dim3, args ...any) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.calls = append(m.calls, "args")
	if m.argErr != nil {
		return m.argErr
	}
	m.gridUpdates = append(m.gridUpdates, grid)
	m.argUpdates = append(m.argUpdates, args)
	m.commit(grid, driver.Dim3{}, args)
	return nil
}

func (m *mockGraphUpdater) ApplyKernelNodeUpdate(node *cudagraph.Node, update cudagraph.KernelNodeUpdate) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.nodeUpdates = append(m.nodeUpdates, update)
	return nil
}

func TestShadowStreamExecutionAndLatency(t *testing.T) {
	tests := []struct {
		name          string
		candidates    []TuningCandidate
		latencies     map[string]time.Duration
		repeatCount   int
		wantEvaluated int
		wantScores    map[string]time.Duration
	}{
		{
			name: "single candidate evaluation",
			candidates: []TuningCandidate{
				{
					Expr:       &Expr{Op: "fused_rmsnorm_gemv"},
					BlockDim:   128,
					GridDim:    4,
					KernelName: "Kernel_RMSNorm_Block128",
				},
			},
			latencies: map[string]time.Duration{
				"fused_rmsnorm_gemv::Kernel_RMSNorm_Block128::b128::g4::s0::srce3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855": 42 * time.Microsecond,
			},
			repeatCount:   1,
			wantEvaluated: 1,
			wantScores: map[string]time.Duration{
				"fused_rmsnorm_gemv::Kernel_RMSNorm_Block128::b128::g4::s0::srce3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855": 42 * time.Microsecond,
			},
		},
		{
			name: "multiple block geometries (block 128 vs block 256)",
			candidates: []TuningCandidate{
				{
					Expr:       &Expr{Op: "fused_swiglu_gemv"},
					BlockDim:   128,
					GridDim:    8,
					KernelName: "Kernel_SwiGLU_Block128",
				},
				{
					Expr:       &Expr{Op: "fused_swiglu_gemv"},
					BlockDim:   256,
					GridDim:    4,
					KernelName: "Kernel_SwiGLU_Block256",
				},
			},
			latencies: map[string]time.Duration{
				"fused_swiglu_gemv::Kernel_SwiGLU_Block128::b128::g8::s0::srce3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855": 60 * time.Microsecond,
				"fused_swiglu_gemv::Kernel_SwiGLU_Block256::b256::g4::s0::srce3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855": 38 * time.Microsecond,
			},
			repeatCount:   1,
			wantEvaluated: 2,
			wantScores: map[string]time.Duration{
				"fused_swiglu_gemv::Kernel_SwiGLU_Block128::b128::g8::s0::srce3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855": 60 * time.Microsecond,
				"fused_swiglu_gemv::Kernel_SwiGLU_Block256::b256::g4::s0::srce3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855": 38 * time.Microsecond,
			},
		},
		{
			name: "sub-byte dequantization fusion candidate",
			candidates: []TuningCandidate{
				{
					Expr:       &Expr{Op: "iq2_xxs_matvec"},
					BlockDim:   128,
					GridDim:    16,
					KernelName: "Kernel_IQ2XXS_Block128",
				},
			},
			latencies: map[string]time.Duration{
				"iq2_xxs_matvec::Kernel_IQ2XXS_Block128::b128::g16::s0::srce3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855": 25 * time.Microsecond,
			},
			repeatCount:   1,
			wantEvaluated: 1,
			wantScores: map[string]time.Duration{
				"iq2_xxs_matvec::Kernel_IQ2XXS_Block128::b128::g16::s0::srce3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855": 25 * time.Microsecond,
			},
		},
		{
			name: "tile sizing candidate",
			candidates: []TuningCandidate{
				{
					Expr:       &Expr{Op: "tile_swiglu"},
					BlockDim:   256,
					GridDim:    1,
					KernelName: "Kernel_TileSwiGLU_Block256",
				},
			},
			latencies: map[string]time.Duration{
				"tile_swiglu::Kernel_TileSwiGLU_Block256::b256::g1::s0::srce3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855": 31 * time.Microsecond,
			},
			repeatCount:   1,
			wantEvaluated: 1,
			wantScores: map[string]time.Duration{
				"tile_swiglu::Kernel_TileSwiGLU_Block256::b256::g1::s0::srce3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855": 31 * time.Microsecond,
			},
		},
		{
			name: "repeated evaluations track average latency",
			candidates: []TuningCandidate{
				{
					Expr:       &Expr{Op: "add"},
					BlockDim:   128,
					GridDim:    8,
					KernelName: "Kernel_Add",
				},
			},
			latencies: map[string]time.Duration{
				"add::Kernel_Add::b128::g8::s0::srce3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855": 10 * time.Microsecond,
			},
			repeatCount:   4,
			wantEvaluated: 1,
			wantScores: map[string]time.Duration{
				"add::Kernel_Add::b128::g8::s0::srce3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855": 10 * time.Microsecond,
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mockExec := &mockShadowExecutor{
				latencies: tt.latencies,
			}
			tuner, err := NewShadowTuner(nil,
				WithShadowExecutor(mockExec),
			)
			if err != nil {
				t.Fatalf("NewShadowTuner: %v", err)
			}
			defer tuner.Close()

			ctx := context.Background()
			repeats := tt.repeatCount
			if repeats <= 0 {
				repeats = 1
			}

			for i := 0; i < repeats; i++ {
				for _, cand := range tt.candidates {
					dur, err := tuner.Evaluate(ctx, cand)
					if err != nil {
						t.Fatalf("Evaluate(%s): %v", cand.Key(), err)
					}
					if dur <= 0 {
						t.Fatalf("Evaluate duration = %v, want > 0", dur)
					}
				}
			}

			pgo := tuner.PGO()
			if pgo == nil {
				t.Fatal("tuner.PGO() returned nil")
			}

			for key, wantScore := range tt.wantScores {
				gotScore, ok := pgo.Score(key)
				if !ok {
					t.Fatalf("pgo.Score(%q) not found", key)
				}
				if gotScore != wantScore {
					t.Errorf("pgo.Score(%q) = %v, want %v", key, gotScore, wantScore)
				}
				count := pgo.Count(key)
				if count != repeats {
					t.Errorf("pgo.Count(%q) = %d, want %d", key, count, repeats)
				}
			}
		})
	}
}

func TestMemoryThrottleGating(t *testing.T) {
	tests := []struct {
		name         string
		threshold    float64
		saturation   float64
		nilThrottle  bool
		nilSampler   bool
		wantErr      error
		wantExecuted bool
	}{
		{
			name:         "high DRAM saturation blocks execution",
			threshold:    0.80,
			saturation:   0.95,
			wantErr:      ErrThrottled,
			wantExecuted: false,
		},
		{
			name:         "exact threshold saturation blocks execution",
			threshold:    0.80,
			saturation:   0.80,
			wantErr:      ErrThrottled,
			wantExecuted: false,
		},
		{
			name:         "low DRAM saturation allows execution",
			threshold:    0.80,
			saturation:   0.40,
			wantErr:      nil,
			wantExecuted: true,
		},
		{
			name:         "zero saturation allows execution",
			threshold:    0.80,
			saturation:   0.0,
			wantErr:      nil,
			wantExecuted: true,
		},
		{
			name:         "nil throttle allows execution",
			nilThrottle:  true,
			wantErr:      nil,
			wantExecuted: true,
		},
		{
			name:         "nil sampler allows execution",
			threshold:    0.80,
			nilSampler:   true,
			wantErr:      nil,
			wantExecuted: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var throttle ThrottleGate
			if !tt.nilThrottle {
				if tt.nilSampler {
					throttle = &MemoryThrottle{Threshold: tt.threshold, Sampler: nil}
				} else {
					sat := tt.saturation
					throttle = NewMemoryThrottle(tt.threshold, func() float64 {
						return sat
					})
				}
			}

			mockExec := &mockShadowExecutor{}
			tuner, err := NewShadowTuner(nil,
				WithThrottle(throttle),
				WithShadowExecutor(mockExec),
			)
			if err != nil {
				t.Fatalf("NewShadowTuner: %v", err)
			}
			defer tuner.Close()

			cand := TuningCandidate{
				Expr:       &Expr{Op: "fused_rmsnorm_gemv"},
				BlockDim:   128,
				GridDim:    2,
				KernelName: "Kernel_Test",
			}

			ctx := context.Background()
			_, err = tuner.Evaluate(ctx, cand)

			if tt.wantErr != nil {
				if !errors.Is(err, tt.wantErr) {
					t.Fatalf("Evaluate() error = %v, want %v", err, tt.wantErr)
				}
			} else if err != nil {
				t.Fatalf("Evaluate() unexpected error: %v", err)
			}

			mockExec.mu.Lock()
			callCount := len(mockExec.calls)
			mockExec.mu.Unlock()

			if tt.wantExecuted && callCount != 1 {
				t.Errorf("callCount = %d, want 1", callCount)
			}
			if !tt.wantExecuted && callCount != 0 {
				t.Errorf("callCount = %d, want 0", callCount)
			}
		})
	}

	t.Run("dynamic transition from saturated to idle", func(t *testing.T) {
		currentSat := 0.95
		throttle := NewMemoryThrottle(0.80, func() float64 {
			return currentSat
		})

		mockExec := &mockShadowExecutor{}
		tuner, err := NewShadowTuner(nil,
			WithThrottle(throttle),
			WithShadowExecutor(mockExec),
		)
		if err != nil {
			t.Fatal(err)
		}
		defer tuner.Close()

		cand := TuningCandidate{
			Expr:       &Expr{Op: "fused_swiglu_gemv"},
			BlockDim:   256,
			KernelName: "Kernel_SwiGLU",
		}

		ctx := context.Background()
		// First attempt: bus saturated (0.95) -> should be throttled
		_, err = tuner.Evaluate(ctx, cand)
		if !errors.Is(err, ErrThrottled) {
			t.Fatalf("expected ErrThrottled at 0.95 saturation, got %v", err)
		}

		// Transition to idle (0.30) -> should succeed
		currentSat = 0.30
		dur, err := tuner.Evaluate(ctx, cand)
		if err != nil {
			t.Fatalf("expected success at 0.30 saturation, got %v", err)
		}
		if dur <= 0 {
			t.Fatalf("duration = %v, want > 0", dur)
		}

		if count := tuner.PGO().Count(cand.Key()); count != 1 {
			t.Errorf("PGO observation count = %d, want 1", count)
		}
	})

	t.Run("EvaluateCandidates throttles early", func(t *testing.T) {
		throttle := NewMemoryThrottle(0.80, func() float64 {
			return 0.90
		})
		tuner, err := NewShadowTuner(nil,
			WithThrottle(throttle),
			WithShadowExecutor(&mockShadowExecutor{}),
		)
		if err != nil {
			t.Fatal(err)
		}
		defer tuner.Close()

		cands := []TuningCandidate{
			{Expr: &Expr{Op: "add"}, BlockDim: 128, KernelName: "K1"},
			{Expr: &Expr{Op: "add"}, BlockDim: 256, KernelName: "K2"},
		}

		results, err := tuner.EvaluateCandidates(context.Background(), cands)
		if !errors.Is(err, ErrThrottled) {
			t.Fatalf("EvaluateCandidates err = %v, want ErrThrottled", err)
		}
		if len(results) != 0 {
			t.Errorf("len(results) = %d, want 0", len(results))
		}
	})
}

func TestPGOTrackerPlanPromotion(t *testing.T) {
	tests := []struct {
		name          string
		currentDur    time.Duration
		currentCount  int
		candDur       time.Duration
		candCount     int
		policy        PromotionPolicy
		wantPromotion bool
	}{
		{
			name:          "faster candidate promoted",
			currentDur:    100 * time.Microsecond,
			currentCount:  5,
			candDur:       70 * time.Microsecond,
			candCount:     3,
			policy:        PromotionPolicy{MinObservations: 1},
			wantPromotion: true,
		},
		{
			name:          "slower candidate rejected",
			currentDur:    100 * time.Microsecond,
			currentCount:  5,
			candDur:       120 * time.Microsecond,
			candCount:     3,
			policy:        PromotionPolicy{MinObservations: 1},
			wantPromotion: false,
		},
		{
			name:          "equal latency candidate rejected",
			currentDur:    100 * time.Microsecond,
			currentCount:  5,
			candDur:       100 * time.Microsecond,
			candCount:     3,
			policy:        PromotionPolicy{MinObservations: 1},
			wantPromotion: false,
		},
		{
			name:          "insufficient observations rejected",
			currentDur:    100 * time.Microsecond,
			currentCount:  5,
			candDur:       50 * time.Microsecond,
			candCount:     2,
			policy:        PromotionPolicy{MinObservations: 3},
			wantPromotion: false,
		},
		{
			name:          "sufficient observations promoted",
			currentDur:    100 * time.Microsecond,
			currentCount:  5,
			candDur:       50 * time.Microsecond,
			candCount:     3,
			policy:        PromotionPolicy{MinObservations: 3},
			wantPromotion: true,
		},
		{
			name:          "improvement below absolute threshold rejected",
			currentDur:    100 * time.Microsecond,
			currentCount:  5,
			candDur:       98 * time.Microsecond,
			candCount:     3,
			policy:        PromotionPolicy{MinObservations: 1, MinImprovement: 5 * time.Microsecond},
			wantPromotion: false,
		},
		{
			name:          "improvement meeting absolute threshold promoted",
			currentDur:    100 * time.Microsecond,
			currentCount:  5,
			candDur:       94 * time.Microsecond,
			candCount:     3,
			policy:        PromotionPolicy{MinObservations: 1, MinImprovement: 5 * time.Microsecond},
			wantPromotion: true,
		},
		{
			name:          "improvement below fractional threshold rejected",
			currentDur:    100 * time.Microsecond,
			currentCount:  5,
			candDur:       97 * time.Microsecond, // 3% improvement
			candCount:     3,
			policy:        PromotionPolicy{MinObservations: 1, ImprovementFrac: 0.05}, // requires 5%
			wantPromotion: false,
		},
		{
			name:          "improvement meeting fractional threshold promoted",
			currentDur:    100 * time.Microsecond,
			currentCount:  5,
			candDur:       90 * time.Microsecond, // 10% improvement
			candCount:     3,
			policy:        PromotionPolicy{MinObservations: 1, ImprovementFrac: 0.05},
			wantPromotion: true,
		},
		{
			name:          "unprofiled baseline candidate promoted with sufficient observations",
			currentDur:    0, // unprofiled
			currentCount:  0,
			candDur:       80 * time.Microsecond,
			candCount:     2,
			policy:        PromotionPolicy{MinObservations: 2},
			wantPromotion: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tracker := &PGOTracker{}
			current := TuningCandidate{
				Expr:       &Expr{Op: "fused_rmsnorm_gemv"},
				BlockDim:   128,
				GridDim:    4,
				KernelName: "Current",
			}
			candidate := TuningCandidate{
				Expr:       &Expr{Op: "fused_rmsnorm_gemv"},
				BlockDim:   256,
				GridDim:    2,
				KernelName: "Candidate",
			}

			for i := 0; i < tt.currentCount; i++ {
				tracker.Record(current.Key(), tt.currentDur)
			}
			for i := 0; i < tt.candCount; i++ {
				tracker.Record(candidate.Key(), tt.candDur)
			}

			tuner, err := NewShadowTuner(nil, WithPGOTracker(tracker))
			if err != nil {
				t.Fatalf("NewShadowTuner: %v", err)
			}
			defer tuner.Close()

			got := tuner.ShouldPromote(current, candidate, tt.policy)
			if got != tt.wantPromotion {
				t.Errorf("ShouldPromote() = %v, want %v", got, tt.wantPromotion)
			}
		})
	}
}

func TestHotSwapNodeBlockDim(t *testing.T) {
	errLaunch := errors.New("launch rejected")
	errArgs := errors.New("args rejected")
	type launch = [2]driver.Dim3
	tests := []struct {
		name        string
		launchErr   error
		argErr      error
		cand        TuningCandidate
		args        []any
		wantErr     error // matched with errors.Is; nil means success
		wantGeom    bool  // want *cudagraph.LaunchGeometryError
		wantCalls   []string
		wantGrids   []driver.Dim3
		wantLaunch  []launch
		wantArgSets int
	}{
		{
			name:       "block and grid in one update",
			cand:       TuningCandidate{BlockDim: 256, GridDim: 4},
			wantCalls:  []string{"launch"},
			wantLaunch: []launch{{driver.Dims(4, 1, 1), driver.Dims(256, 1, 1)}},
		},
		{
			name:       "block with zero grid keeps grid",
			cand:       TuningCandidate{BlockDim: 128},
			wantCalls:  []string{"launch"},
			wantLaunch: []launch{{{}, driver.Dims(128, 1, 1)}},
		},
		{
			name:      "zero block updates grid only",
			cand:      TuningCandidate{GridDim: 8},
			wantCalls: []string{"grid"},
			wantGrids: []driver.Dim3{driver.Dims(8, 1, 1)},
		},
		{
			name: "zero block and grid makes no update",
		},
		{
			name:        "args with block in one update",
			cand:        TuningCandidate{BlockDim: 128, GridDim: 8},
			args:        []any{int32(1)},
			wantCalls:   []string{"launch"},
			wantLaunch:  []launch{{driver.Dims(8, 1, 1), driver.Dims(128, 1, 1)}},
			wantArgSets: 1,
		},
		{
			name:        "args with zero block and grid",
			args:        []any{int32(1)},
			wantCalls:   []string{"args"},
			wantGrids:   []driver.Dim3{{}},
			wantArgSets: 1,
		},
		{
			name:      "args rejection",
			argErr:    errArgs,
			cand:      TuningCandidate{GridDim: 8},
			args:      []any{int32(1)},
			wantErr:   errArgs,
			wantCalls: []string{"args"},
		},
		{
			name:      "block rejection with args",
			launchErr: errLaunch,
			cand:      TuningCandidate{BlockDim: 128, GridDim: 8},
			args:      []any{int32(1)},
			wantErr:   errLaunch,
			wantCalls: []string{"launch"},
		},
		{
			name:      "block rejection",
			launchErr: errLaunch,
			cand:      TuningCandidate{BlockDim: 512, GridDim: 2},
			wantErr:   errLaunch,
			wantCalls: []string{"launch"},
		},
		{name: "block over 1024 threads", cand: TuningCandidate{BlockDim: 1025, GridDim: 8}, wantGeom: true},
		{name: "block over 1024 threads with args", cand: TuningCandidate{BlockDim: 2048}, args: []any{int32(1)}, wantGeom: true},
		{name: "block overflows uint32", cand: TuningCandidate{BlockDim: 1<<32 + 128}, wantGeom: true},
		{name: "grid over limit", cand: TuningCandidate{BlockDim: 128, GridDim: 1 << 31}, wantGeom: true},
		{name: "grid overflows uint32", cand: TuningCandidate{GridDim: 1<<32 + 8}, wantGeom: true},
		{name: "negative block", cand: TuningCandidate{BlockDim: -1, GridDim: 8}, wantErr: errAny},
		{name: "negative grid", cand: TuningCandidate{BlockDim: 128, GridDim: -1}, wantErr: errAny},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			prior := mockNode{grid: driver.Dims(2, 1, 1), block: driver.Dims(16, 16, 1), args: []any{int32(0)}}
			u := &mockGraphUpdater{launchErr: tt.launchErr, argErr: tt.argErr, node: prior}
			err := HotSwapNode(u, &cudagraph.Node{}, tt.cand, tt.args...)
			var ge *cudagraph.LaunchGeometryError
			switch {
			case tt.wantGeom:
				if !errors.As(err, &ge) {
					t.Fatalf("HotSwapNode error = %v, want *cudagraph.LaunchGeometryError", err)
				}
			case tt.wantErr == errAny:
				if err == nil {
					t.Fatal("HotSwapNode error = nil, want error")
				}
			case tt.wantErr != nil:
				if !errors.Is(err, tt.wantErr) {
					t.Fatalf("HotSwapNode error = %v, want %v", err, tt.wantErr)
				}
			default:
				if err != nil {
					t.Fatalf("HotSwapNode: %v", err)
				}
			}
			if !slices.Equal(u.calls, tt.wantCalls) {
				t.Errorf("calls = %v, want %v", u.calls, tt.wantCalls)
			}
			if !slices.Equal(u.gridUpdates, tt.wantGrids) {
				t.Errorf("grid updates = %v, want %v", u.gridUpdates, tt.wantGrids)
			}
			if !slices.Equal(u.launchUpdates, tt.wantLaunch) {
				t.Errorf("launch updates = %v, want %v", u.launchUpdates, tt.wantLaunch)
			}
			if len(u.argUpdates) != tt.wantArgSets {
				t.Errorf("arg updates = %d, want %d", len(u.argUpdates), tt.wantArgSets)
			}
			if len(u.paramUpdates)+len(u.nodeUpdates) != 0 {
				t.Errorf("unexpected param or node updates: %v %v", u.paramUpdates, u.nodeUpdates)
			}
			if err != nil && (u.node.grid != prior.grid || u.node.block != prior.block || !slices.Equal(u.node.args, prior.args)) {
				t.Errorf("failed update changed node: %+v, was %+v", u.node, prior)
			}
		})
	}
}

// errAny marks a test case that wants any non-nil error.
var errAny = errors.New("any error")

func TestInPlaceGraphNodeUpdate(t *testing.T) {
	node := &cudagraph.Node{}

	t.Run("HotSwapNode launch update", func(t *testing.T) {
		updater := &mockGraphUpdater{}
		cand := TuningCandidate{
			BlockDim: 256,
			GridDim:  8,
		}

		if err := HotSwapNode(updater, node, cand); err != nil {
			t.Fatalf("HotSwapNode: %v", err)
		}
		if len(updater.launchUpdates) != 1 {
			t.Fatalf("len(launchUpdates) = %d, want 1", len(updater.launchUpdates))
		}
		if got := updater.launchUpdates[0]; got[0].X != 8 || got[1].X != 256 {
			t.Errorf("launch = grid %v block %v, want grid 8 block 256", got[0], got[1])
		}
	})

	t.Run("HotSwapNode with args", func(t *testing.T) {
		updater := &mockGraphUpdater{}
		cand := TuningCandidate{
			BlockDim: 128,
			GridDim:  4,
		}
		arg1 := int32(1024)
		arg2 := float32(1e-5)

		if err := HotSwapNode(updater, node, cand, arg1, arg2); err != nil {
			t.Fatalf("HotSwapNode: %v", err)
		}
		if len(updater.argUpdates) != 1 {
			t.Fatalf("len(argUpdates) = %d, want 1", len(updater.argUpdates))
		}
		if len(updater.argUpdates[0]) != 2 {
			t.Fatalf("len(args) = %d, want 2", len(updater.argUpdates[0]))
		}
	})

	t.Run("HotSwapKernelNodeUpdates", func(t *testing.T) {
		updater := &mockGraphUpdater{}
		u1 := cudagraph.NewGridDimUpdate(0, driver.Dims(16, 1, 1))
		u2 := cudagraph.NewEnabledUpdate(0, true)

		if err := HotSwapKernelNodeUpdates(updater, node, u1, u2); err != nil {
			t.Fatalf("HotSwapKernelNodeUpdates: %v", err)
		}
		if len(updater.nodeUpdates) != 2 {
			t.Fatalf("len(nodeUpdates) = %d, want 2", len(updater.nodeUpdates))
		}
		if updater.nodeUpdates[0].Field != cudagraph.KernelNodeFieldGridDim {
			t.Errorf("update[0].Field = %v, want GridDim", updater.nodeUpdates[0].Field)
		}
		if updater.nodeUpdates[1].Field != cudagraph.KernelNodeFieldEnabled {
			t.Errorf("update[1].Field = %v, want Enabled", updater.nodeUpdates[1].Field)
		}
	})

	t.Run("PromoteAndApply promoted", func(t *testing.T) {
		updater := &mockGraphUpdater{}
		tracker := &PGOTracker{}
		current := TuningCandidate{BlockDim: 128, GridDim: 8, KernelName: "K_Slow"}
		candidate := TuningCandidate{BlockDim: 256, GridDim: 4, KernelName: "K_Fast"}

		tracker.Record(current.Key(), 100*time.Microsecond)
		tracker.Record(candidate.Key(), 60*time.Microsecond)

		tuner, err := NewShadowTuner(nil, WithPGOTracker(tracker))
		if err != nil {
			t.Fatal(err)
		}
		defer tuner.Close()

		promoted, err := tuner.PromoteAndApply(updater, node, current, candidate, PromotionPolicy{MinObservations: 1})
		if err != nil {
			t.Fatalf("PromoteAndApply error: %v", err)
		}
		if !promoted {
			t.Fatal("PromoteAndApply returned false, want true")
		}
		want := [][2]driver.Dim3{{driver.Dims(4, 1, 1), driver.Dims(256, 1, 1)}}
		if !slices.Equal(updater.launchUpdates, want) {
			t.Errorf("launchUpdates = %v, want %v", updater.launchUpdates, want)
		}
	})

	t.Run("PromoteAndApply refuses invalid geometry", func(t *testing.T) {
		updater := &mockGraphUpdater{}
		tracker := &PGOTracker{}
		current := TuningCandidate{BlockDim: 128, GridDim: 8, KernelName: "K_Slow"}
		candidate := TuningCandidate{BlockDim: 2048, GridDim: 4, KernelName: "K_Fast"}
		tracker.Record(current.Key(), 100*time.Microsecond)
		tracker.Record(candidate.Key(), 60*time.Microsecond)

		tuner, err := NewShadowTuner(nil, WithPGOTracker(tracker))
		if err != nil {
			t.Fatal(err)
		}
		defer tuner.Close()

		promoted, err := tuner.PromoteAndApply(updater, node, current, candidate, PromotionPolicy{MinObservations: 1})
		var ge *cudagraph.LaunchGeometryError
		if !errors.As(err, &ge) {
			t.Fatalf("PromoteAndApply error = %v, want *cudagraph.LaunchGeometryError", err)
		}
		if promoted {
			t.Error("PromoteAndApply returned true, want false")
		}
		if n := updater.updates(); n != 0 {
			t.Errorf("updates = %d, want 0", n)
		}
	})

	t.Run("PromoteAndApply rejected when candidate is slower", func(t *testing.T) {
		updater := &mockGraphUpdater{}
		tracker := &PGOTracker{}
		current := TuningCandidate{BlockDim: 128, GridDim: 8, KernelName: "K_Fast"}
		candidate := TuningCandidate{BlockDim: 256, GridDim: 4, KernelName: "K_Slow"}

		tracker.Record(current.Key(), 50*time.Microsecond)
		tracker.Record(candidate.Key(), 90*time.Microsecond)

		tuner, err := NewShadowTuner(nil, WithPGOTracker(tracker))
		if err != nil {
			t.Fatal(err)
		}
		defer tuner.Close()

		promoted, err := tuner.PromoteAndApply(updater, node, current, candidate, PromotionPolicy{MinObservations: 1})
		if err != nil {
			t.Fatalf("PromoteAndApply error: %v", err)
		}
		if promoted {
			t.Fatal("PromoteAndApply returned true, want false")
		}
		if len(updater.gridUpdates) != 0 {
			t.Errorf("gridUpdates count = %d, want 0", len(updater.gridUpdates))
		}
	})

	t.Run("nil error handling", func(t *testing.T) {
		cand := TuningCandidate{BlockDim: 128}
		if err := HotSwapNode(nil, node, cand); err == nil {
			t.Error("HotSwapNode(nil exec) expected error, got nil")
		}
		if err := HotSwapNode(&mockGraphUpdater{}, nil, cand); err == nil {
			t.Error("HotSwapNode(nil node) expected error, got nil")
		}
		if err := HotSwapKernelNodeUpdates(nil, node); err == nil {
			t.Error("HotSwapKernelNodeUpdates(nil exec) expected error, got nil")
		}
		if err := HotSwapKernelNodeUpdates(&mockGraphUpdater{}, nil); err == nil {
			t.Error("HotSwapKernelNodeUpdates(nil node) expected error, got nil")
		}
	})
}

func TestExtractCandidatePlans(t *testing.T) {
	eg := New()
	x := eg.Add(NewLeaf("x"))
	wNorm := eg.Add(NewLeaf("w_norm"))
	eps := eg.Add(NewLeaf("1e-5"))
	wQKV := eg.Add(NewLeaf("w_qkv"))

	norm := eg.Add(NewNode("rmsnorm", x, wNorm, eps))
	qkvProj := eg.Add(NewNode("gemv", norm, wQKV))

	rule := MustRewrite("fuse_rmsnorm_gemv",
		"(gemv (rmsnorm ?x ?w_n ?e) ?w_q)",
		"(fused_rmsnorm_gemv ?x ?w_n ?e ?w_q)",
	)
	Saturate(eg, []*Rewrite{rule}, 5)

	tests := []struct {
		name       string
		blockSizes []int
		wantMinLen int
	}{
		{
			name:       "specified block sizes 128 and 256",
			blockSizes: []int{128, 256},
			wantMinLen: 2,
		},
		{
			name:       "default block sizes when empty",
			blockSizes: nil,
			wantMinLen: 2,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			plans, err := ExtractCandidatePlans(eg, qkvProj, tt.blockSizes)
			if err != nil {
				t.Fatalf("ExtractCandidatePlans: %v", err)
			}
			if len(plans) < tt.wantMinLen {
				t.Fatalf("len(plans) = %d, want at least %d", len(plans), tt.wantMinLen)
			}
			hasBlock128 := false
			hasBlock256 := false
			for _, p := range plans {
				if p.BlockDim == 128 {
					hasBlock128 = true
				}
				if p.BlockDim == 256 {
					hasBlock256 = true
				}
			}
			if !hasBlock128 || !hasBlock256 {
				t.Errorf("missing expected block sizes: has128=%v, has256=%v", hasBlock128, hasBlock256)
			}
		})
	}

	if _, err := ExtractCandidatePlans(nil, qkvProj, nil); err == nil {
		t.Error("ExtractCandidatePlans(nil EGraph) expected error, got nil")
	}
}

func TestDeviceShadowExecutionIntegration(t *testing.T) {
	dev := cudatest.Require(t)
	defer dev.Close()

	const kernelSource = `
extern "C" __global__ void vectorAdd(float *a, float *b, float *c, int n) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) {
		c[i] = a[i] + b[i];
	}
}
`
	compiled, err := nvrtcx.Compile(kernelSource, nvrtcx.WithDeviceArch(dev), nvrtcx.WithNoCache())
	if err != nil {
		t.Fatal(err)
	}
	mod, err := compiled.Load(dev)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(mod.Close)

	fn, err := mod.Function("vectorAdd")
	if err != nil {
		t.Fatal(err)
	}

	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(stream.Close)

	// Test real ShadowTuner with isolated shadow stream and DeviceShadowExecutor
	tuner, err := NewShadowTuner(dev)
	if err != nil {
		t.Fatalf("NewShadowTuner: %v", err)
	}
	defer tuner.Close()

	cand := TuningCandidate{
		Expr:       &Expr{Op: "add"},
		BlockDim:   128,
		GridDim:    8,
		KernelName: "vectorAdd",
		CUDASource: kernelSource,
	}

	ctx := context.Background()
	dur, err := tuner.Evaluate(ctx, cand)
	if err != nil {
		t.Fatalf("tuner.Evaluate on real GPU: %v", err)
	}
	t.Logf("Measured GPU shadow latency for %s: %v", cand.Key(), dur)

	if score, ok := tuner.PGO().Score(cand.Key()); !ok || score <= 0 {
		t.Errorf("PGO Score = %v, %v, want > 0, true", score, ok)
	}

	// Test in-place graph update on real CUDA GraphExec.
	const n = 1024
	a := make([]float32, n)
	b := make([]float32, n)
	for i := range a {
		a[i] = float32(i)
		b[i] = float32(2 * i)
	}
	bufA, err := cudamem.Alloc[float32](dev, n)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(bufA.Free)

	bufB, err := cudamem.Alloc[float32](dev, n)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(bufB.Free)

	bufC, err := cudamem.Alloc[float32](dev, n)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(bufC.Free)

	if err := dev.WithContext(func() error {
		if err := bufA.CopyFromHost(a); err != nil {
			return err
		}
		if err := bufB.CopyFromHost(b); err != nil {
			return err
		}
		return bufC.CopyFromHost(make([]float32, n))
	}); err != nil {
		t.Fatal(err)
	}

	g, err := cudagraph.New(dev)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Destroy()

	// AddLaunch gives the graph, and every Exec instantiated from it, owned
	// argument storage; HotSwapNode's launch updates depend on it. The initial
	// grid covers only half of the vector, so the full result below is
	// produced only if a hot-swapped launch reached the executable graph.
	desc := cudalaunch.Description{
		Function: fn,
		Grid:     driver.Dims(n/256, 1, 1),
		Block:    driver.Dims(128, 1, 1),
	}
	node, err := g.AddLaunch(desc, []any{bufA, bufB, bufC, int32(n)})
	if err != nil {
		t.Fatal(err)
	}

	exec, err := g.Instantiate()
	if err != nil {
		t.Fatal(err)
	}
	defer exec.Destroy()

	readC := func() []float32 {
		t.Helper()
		if err := stream.Synchronize(ctx); err != nil {
			t.Fatalf("synchronize: %v", err)
		}
		got := make([]float32, n)
		if err := dev.WithContext(func() error { return bufC.CopyToHost(got) }); err != nil {
			t.Fatal(err)
		}
		return got
	}

	clearC := func() {
		t.Helper()
		if err := dev.WithContext(func() error { return bufC.CopyFromHost(make([]float32, n)) }); err != nil {
			t.Fatal(err)
		}
	}
	checkC := func(when string, covered int) {
		t.Helper()
		got := readC()
		for i := range got {
			want := a[i] + b[i]
			if i >= covered {
				want = 0
			}
			if got[i] != want {
				t.Fatalf("c[%d] = %v %s, want %v", i, got[i], when, want)
			}
		}
	}

	// A candidate no device can launch is refused without changing the
	// node: the Exec still computes only the first half of the vector.
	err = HotSwapNode(exec, node, TuningCandidate{BlockDim: 2048, GridDim: n / 128})
	var ge *cudagraph.LaunchGeometryError
	if !errors.As(err, &ge) {
		t.Fatalf("HotSwapNode with block 2048 = %v, want *cudagraph.LaunchGeometryError", err)
	}
	if err := exec.Launch(stream); err != nil {
		t.Fatalf("launch after refused hot swap: %v", err)
	}
	checkC("after refused hot swap", n/2)

	// Doubling the block at the same grid covers the whole vector only if
	// the new block reached the executable graph.
	clearC()
	if err := HotSwapNode(exec, node, TuningCandidate{BlockDim: 256}); err != nil {
		t.Fatalf("HotSwapNode block 256 on real GraphExec: %v", err)
	}
	if err := exec.Launch(stream); err != nil {
		t.Fatalf("launch after block hot swap: %v", err)
	}
	checkC("after block hot swap", n)

	// The block update kept the owned arguments: a grid-only update that
	// halves the grid at block 256 still launches and covers half.
	clearC()
	if err := HotSwapNode(exec, node, TuningCandidate{GridDim: n / 512}); err != nil {
		t.Fatalf("HotSwapNode grid after block hot swap: %v", err)
	}
	if err := exec.Launch(stream); err != nil {
		t.Fatalf("launch after grid hot swap: %v", err)
	}
	checkC("after grid hot swap", n/2)

	clearC()
	if err := HotSwapNode(exec, node, TuningCandidate{BlockDim: 128, GridDim: n / 128}); err != nil {
		t.Fatalf("HotSwapNode on real GraphExec: %v", err)
	}
	if err := exec.Launch(stream); err != nil {
		t.Fatalf("launch hot-swapped graph: %v", err)
	}
	checkC("after hot swap", n)
}

// CPU-controlled durations test bookkeeping, not measured GPU performance.
type scheduleIdentityExecutor struct{}

func (scheduleIdentityExecutor) ExecuteShadow(_ context.Context, _ *cuda.Stream, c TuningCandidate) (time.Duration, error) {
	if c.CUDASource == "load; issue; wait;" && c.SharedMem == 0 {
		return 20 * time.Microsecond, nil
	}
	return 10 * time.Microsecond, nil
}

func TestShadowScheduleIdentity(t *testing.T) {
	base := TuningCandidate{Expr: &Expr{Op: "tile_mma"}, KernelName: "same", BlockDim: 128, GridDim: 4, CUDASource: "load; issue; wait;"}
	for _, tc := range []struct {
		name   string
		change func(*TuningCandidate)
	}{
		{"source_order", func(c *TuningCandidate) { c.CUDASource = "load; wait; issue;" }},
		{"shared_allocation", func(c *TuningCandidate) { c.SharedMem = 65536 }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			other := base
			tc.change(&other)
			st, err := NewShadowTuner(nil, WithShadowExecutor(scheduleIdentityExecutor{}))
			if err != nil {
				t.Fatal(err)
			}
			defer st.Close()
			for _, c := range []TuningCandidate{base, other} {
				if _, err := st.Evaluate(context.Background(), c); err != nil {
					t.Fatal(err)
				}
			}
			if count := st.PGO().Count(base.Key()); count != 1 {
				t.Errorf("baseline observation count = %d, want 1; distinct schedules merged", count)
			}
			if count := st.PGO().Count(other.Key()); count != 1 {
				t.Errorf("candidate observation count = %d, want 1", count)
			}
			if score, ok := st.PGO().Score(base.Key()); !ok || score != 20*time.Microsecond {
				t.Errorf("baseline score = %v/%v, want 20us", score, ok)
			}
			if score, ok := st.PGO().Score(other.Key()); !ok || score != 10*time.Microsecond {
				t.Errorf("candidate score = %v/%v, want 10us", score, ok)
			}
			if !st.ShouldPromote(base, other, PromotionPolicy{MinObservations: 1}) {
				t.Error("distinct candidate's faster controlled duration was lost")
			}
			if st.ShouldPromote(other, base, PromotionPolicy{MinObservations: 1}) {
				t.Error("slower controlled baseline promoted")
			}
			copy := base
			if copy.Key() != base.Key() {
				t.Error("identical candidate changed key")
			}
		})
	}
}

func TestTuningCandidateKeySourceAndLaunch(t *testing.T) {
	base := TuningCandidate{Expr: &Expr{Op: "tile_mma"}, KernelName: "same", BlockDim: 128, GridDim: 4, CUDASource: "source"}
	for _, tc := range []struct {
		name   string
		change func(*TuningCandidate)
	}{
		{"source", func(c *TuningCandidate) { c.CUDASource += "\n" }},
		{"shared", func(c *TuningCandidate) { c.SharedMem++ }},
		{"block", func(c *TuningCandidate) { c.BlockDim++ }},
		{"grid", func(c *TuningCandidate) { c.GridDim++ }},
		{"name", func(c *TuningCandidate) { c.KernelName += "x" }},
		{"expression", func(c *TuningCandidate) { c.Expr = &Expr{Op: "other"} }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			other := base
			tc.change(&other)
			if other.Key() == base.Key() {
				t.Fatal("different candidate has same key")
			}
		})
	}
}
