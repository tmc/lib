package hotreload_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda/hotreload"
)

func TestSlotRegistryAndGatherTopK(t *testing.T) {
	reg := hotreload.NewSlotRegistry()
	slot := hotreload.GatherTopKSlot()
	if err := reg.Register(slot); err != nil {
		t.Fatalf("Register(GatherTopKSlot): %v", err)
	}
	got, ok := reg.Get("gatherTopK")
	if !ok {
		t.Fatal("GatherTopK slot not found")
	}
	if got.DefaultFidelity != hotreload.FidelityTimingCUPTI {
		t.Errorf("DefaultFidelity = %q, want %q", got.DefaultFidelity, hotreload.FidelityTimingCUPTI)
	}
	if len(got.TrainShapes) == 0 || len(got.HeldOutShapes) == 0 {
		t.Fatalf("expected non-empty train (%d) and held-out (%d) shapes", len(got.TrainShapes), len(got.HeldOutShapes))
	}
	agentSlot := got.AgentView()
	if len(agentSlot.HeldOutShapes) != 0 {
		t.Fatalf("AgentView leaked %d held-out shapes", len(agentSlot.HeldOutShapes))
	}
	if len(reg.List()) != 1 {
		t.Fatalf("List len = %d, want 1", len(reg.List()))
	}

	// Valid candidate edit with different grid/block within bounds succeeds.
	launch := got.Launch
	launch.GridDim = [3]uint32{128, 1, 1}
	launch.BlockDim = [3]uint32{256, 1, 1}
	launch.SharedMem = 4096
	digest, err := reg.ValidateCandidate("gatherTopK", got.Source+"\n// tuned\n", launch)
	if err != nil {
		t.Fatalf("ValidateCandidate valid: %v", err)
	}
	if len(digest) != 64 {
		t.Fatalf("digest len = %d, want 64", len(digest))
	}

	// Signature tampering rejected.
	badSig := strings.Replace(got.Source, "int cols)", "long cols)", 1)
	if _, err := reg.ValidateCandidate("gatherTopK", badSig, launch); err == nil || !strings.Contains(err.Error(), "signature lock") {
		t.Fatalf("bad signature err = %v, want signature lock error", err)
	}

	// ParamSizes tampering rejected.
	badParams := launch
	badParams.ParamSizes = []uint{8, 8, 8, 4}
	if _, err := reg.ValidateCandidate("gatherTopK", got.Source, badParams); err == nil || !strings.Contains(err.Error(), "param_sizes") {
		t.Fatalf("bad param_sizes err = %v, want param_sizes error", err)
	}

	// Launch bounds violations rejected.
	badBlock := launch
	badBlock.BlockDim = [3]uint32{2048, 1, 1}
	if _, err := reg.ValidateCandidate("gatherTopK", got.Source, badBlock); err == nil || !strings.Contains(err.Error(), "launch bounds") {
		t.Fatalf("bad block err = %v, want launch bounds error", err)
	}

	badSmem := launch
	badSmem.SharedMem = 1 << 20
	if _, err := reg.ValidateCandidate("gatherTopK", got.Source, badSmem); err == nil || !strings.Contains(err.Error(), "shared_mem") {
		t.Fatalf("bad shared_mem err = %v, want shared_mem error", err)
	}

	// L5 ValidateSource still enforced (rejects arbitrary #include).
	badInclude := "#include \"/etc/passwd\"\n" + got.Source
	if _, err := reg.ValidateCandidate("gatherTopK", badInclude, launch); err == nil || !strings.Contains(err.Error(), "absolute path") {
		t.Fatalf("bad include err = %v, want absolute path error", err)
	}
}

func makeABBABlocks(n int, aNS, bNS int64, throttle uint64) []hotreload.ABBABlock {
	blocks := make([]hotreload.ABBABlock, n)
	for i := range n {
		jitter := int64((i % 3) * 10)
		blocks[i] = hotreload.ABBABlock{
			A1: hotreload.Sample{DurationNS: aNS + jitter, ClockMHz: 2100, PowerW: 120, ThrottleReasons: throttle},
			B1: hotreload.Sample{DurationNS: bNS + jitter, ClockMHz: 2100, PowerW: 120, ThrottleReasons: throttle},
			B2: hotreload.Sample{DurationNS: bNS + jitter + 5, ClockMHz: 2100, PowerW: 120, ThrottleReasons: throttle},
			A2: hotreload.Sample{DurationNS: aNS + jitter + 5, ClockMHz: 2100, PowerW: 120, ThrottleReasons: throttle},
		}
	}
	return blocks
}

func TestScoreABBA(t *testing.T) {
	if sched := hotreload.BuildABBASchedule(2); strings.Join(sched, "") != "ABBAABBA" {
		t.Fatalf("BuildABBASchedule(2) = %v, want ABBAABBA", sched)
	}

	cfg := hotreload.ScorerConfig{
		ScorerUID:    1001,
		WorkerUID:    1002,
		ScorerDigest: "scorer-sha",
		ProbeDigest:  "probe-sha",
	}

	t.Run("significant win", func(t *testing.T) {
		res := hotreload.ScoreABBA(cfg, hotreload.ScoreRequest{
			SlotName:            "gatherTopK",
			BaselineDeviceArch:  "sm_121a",
			CandidateDeviceArch: "sm_121a",
			ReferenceDigest:     "ref-sha",
			CandidateDigest:     "cand-sha",
			Train: []hotreload.ShapeMeasurement{
				{ShapeName: "decode_bs1_k8", ParityPassed: true, Blocks: makeABBABlocks(6, 9700, 8200, 0)},
			},
			HeldOut: []hotreload.ShapeMeasurement{
				{ShapeName: "heldout_bs16_k8", HeldOut: true, ParityPassed: true, Blocks: makeABBABlocks(4, 15000, 12800, 0)},
			},
		})
		if res.Verdict != hotreload.VerdictSignificantWin || res.Outcome != hotreload.OutcomeHelped {
			t.Fatalf("got verdict=%q outcome=%q reason=%q, want significant_win/helped", res.Verdict, res.Outcome, res.Reason)
		}
		if !res.ParityPassed || !res.HeldOutPassed {
			t.Fatalf("expected parity and held-out pass: %+v", res)
		}
		if res.MeanSpeedupPct < 10 || res.ScorerDigest != "scorer-sha" || res.ProbeDigest != "probe-sha" || res.ReferenceDigest != "ref-sha" {
			t.Fatalf("unexpected score details: %+v", res)
		}
	})

	t.Run("parity failure hard rejects", func(t *testing.T) {
		res := hotreload.ScoreABBA(cfg, hotreload.ScoreRequest{
			BaselineDeviceArch:  "sm_121a",
			CandidateDeviceArch: "sm_121a",
			Train: []hotreload.ShapeMeasurement{
				{ShapeName: "decode_bs1_k8", ParityPassed: true, Blocks: makeABBABlocks(4, 9700, 7000, 0)},
			},
			HeldOut: []hotreload.ShapeMeasurement{
				{ShapeName: "heldout_odd_rows", HeldOut: true, ParityPassed: false, MaxErr: 0.25, Blocks: makeABBABlocks(4, 9700, 7000, 0)},
			},
		})
		if res.Verdict != hotreload.VerdictInvalid || res.Outcome != hotreload.OutcomeInvalid || res.ParityPassed {
			t.Fatalf("expected hard invalid on parity failure, got %+v", res)
		}
	})

	t.Run("throttled samples rejected", func(t *testing.T) {
		res := hotreload.ScoreABBA(cfg, hotreload.ScoreRequest{
			BaselineDeviceArch:  "sm_121a",
			CandidateDeviceArch: "sm_121a",
			Train: []hotreload.ShapeMeasurement{
				{ShapeName: "decode_bs1_k8", ParityPassed: true, Blocks: makeABBABlocks(4, 9700, 7000, 0x8)},
			},
			HeldOut: []hotreload.ShapeMeasurement{
				{ShapeName: "heldout_bs16_k8", HeldOut: true, ParityPassed: true, Blocks: makeABBABlocks(2, 15000, 12000, 0x8)},
			},
		})
		if res.Verdict != hotreload.VerdictInvalid || res.ThrottledSamples == 0 || res.RejectedBlocks != 6 {
			t.Fatalf("expected throttle rejection, got %+v", res)
		}
	})

	t.Run("cross-device comparison rejected", func(t *testing.T) {
		res := hotreload.ScoreABBA(cfg, hotreload.ScoreRequest{
			BaselineDeviceArch:  "sm_121a",
			CandidateDeviceArch: "sm_103a",
			Train: []hotreload.ShapeMeasurement{
				{ShapeName: "decode_bs1_k8", ParityPassed: true, Blocks: makeABBABlocks(6, 9700, 7000, 0)},
			},
			HeldOut: []hotreload.ShapeMeasurement{
				{ShapeName: "heldout_bs16_k8", HeldOut: true, ParityPassed: true, Blocks: makeABBABlocks(4, 15000, 12000, 0)},
			},
		})
		if res.Verdict != hotreload.VerdictInvalid || !strings.Contains(res.Reason, "cross-device") {
			t.Fatalf("expected cross-device rejection, got %+v", res)
		}
	})

	t.Run("UID isolation enforced", func(t *testing.T) {
		uidCases := []struct {
			name      string
			scorerUID int
			workerUID int
		}{
			{name: "zero scorer UID", scorerUID: 0, workerUID: 1000},
			{name: "zero worker UID", scorerUID: 1000, workerUID: 0},
			{name: "both zero UIDs", scorerUID: 0, workerUID: 0},
			{name: "equal UIDs", scorerUID: 1000, workerUID: 1000},
		}
		for _, tc := range uidCases {
			t.Run(tc.name, func(t *testing.T) {
				badCfg := cfg
				badCfg.ScorerUID = tc.scorerUID
				badCfg.WorkerUID = tc.workerUID
				res := hotreload.ScoreABBA(badCfg, hotreload.ScoreRequest{
					BaselineDeviceArch:  "sm_121a",
					CandidateDeviceArch: "sm_121a",
					Train: []hotreload.ShapeMeasurement{
						{ShapeName: "decode_bs1_k8", ParityPassed: true, Blocks: makeABBABlocks(6, 9700, 7000, 0)},
					},
					HeldOut: []hotreload.ShapeMeasurement{
						{ShapeName: "heldout_bs16_k8", HeldOut: true, ParityPassed: true, Blocks: makeABBABlocks(4, 15000, 12000, 0)},
					},
				})
				if res.Verdict != hotreload.VerdictInvalid || res.Outcome != hotreload.OutcomeInvalid || !strings.Contains(res.Reason, "UID") {
					t.Fatalf("expected UID isolation rejection, got %+v", res)
				}
			})
		}
	})

	t.Run("missing held-out shapes rejected", func(t *testing.T) {
		res := hotreload.ScoreABBA(cfg, hotreload.ScoreRequest{
			BaselineDeviceArch:  "sm_121a",
			CandidateDeviceArch: "sm_121a",
			Train: []hotreload.ShapeMeasurement{
				{ShapeName: "decode_bs1_k8", ParityPassed: true, Blocks: makeABBABlocks(6, 9700, 7000, 0)},
			},
		})
		if res.Verdict != hotreload.VerdictInvalid || res.Outcome != hotreload.OutcomeInvalid || res.HeldOutPassed {
			t.Fatalf("expected invalid/HeldOutPassed=false on missing held-out shapes, got %+v", res)
		}
		if !strings.Contains(res.Reason, "missing held-out shapes") {
			t.Fatalf("expected missing held-out shapes reason, got %q", res.Reason)
		}
	})

	t.Run("heterogeneous mixed-direction shapes do not score significant win", func(t *testing.T) {
		// Exact repro: 8 blocks 10us->8us (+20%, -2us) + 8 blocks 1ms->1.01ms (-1%, +10us).
		// MeanSpeedupPct is +9.50% while MeanDeltaNS is +4us (slower per pair).
		res := hotreload.ScoreABBA(cfg, hotreload.ScoreRequest{
			BaselineDeviceArch:  "sm_121a",
			CandidateDeviceArch: "sm_121a",
			Train: []hotreload.ShapeMeasurement{
				{ShapeName: "small_10us", ParityPassed: true, Blocks: makeABBABlocks(8, 10_000, 8_000, 0)},
			},
			HeldOut: []hotreload.ShapeMeasurement{
				{ShapeName: "large_1ms", HeldOut: true, ParityPassed: true, Blocks: makeABBABlocks(8, 1_000_000, 1_010_000, 0)},
			},
		})
		if res.Verdict != hotreload.VerdictWithinNoise || res.Outcome != hotreload.OutcomeNoEffect {
			t.Fatalf("expected within_noise/no_effect for heterogeneous mixed-direction shapes, got %+v", res)
		}
		if res.MeanDeltaNS <= 0 {
			t.Fatalf("expected positive MeanDeltaNS (slower), got %v", res.MeanDeltaNS)
		}
	})

	t.Run("within noise and regression", func(t *testing.T) {
		noise := hotreload.ScoreABBA(cfg, hotreload.ScoreRequest{
			BaselineDeviceArch:  "sm_121a",
			CandidateDeviceArch: "sm_121a",
			Train: []hotreload.ShapeMeasurement{
				{ShapeName: "decode_bs1_k8", ParityPassed: true, Blocks: makeABBABlocks(6, 9700, 9680, 0)},
			},
			HeldOut: []hotreload.ShapeMeasurement{
				{ShapeName: "heldout_bs16_k8", HeldOut: true, ParityPassed: true, Blocks: makeABBABlocks(4, 15000, 14980, 0)},
			},
		})
		if noise.Verdict != hotreload.VerdictWithinNoise || noise.Outcome != hotreload.OutcomeNoEffect {
			t.Fatalf("expected within_noise/no_effect, got %+v", noise)
		}

		reg := hotreload.ScoreABBA(cfg, hotreload.ScoreRequest{
			BaselineDeviceArch:  "sm_121a",
			CandidateDeviceArch: "sm_121a",
			Train: []hotreload.ShapeMeasurement{
				{ShapeName: "decode_bs1_k8", ParityPassed: true, Blocks: makeABBABlocks(6, 9700, 11200, 0)},
			},
			HeldOut: []hotreload.ShapeMeasurement{
				{ShapeName: "heldout_bs16_k8", HeldOut: true, ParityPassed: true, Blocks: makeABBABlocks(4, 15000, 17300, 0)},
			},
		})
		if reg.Verdict != hotreload.VerdictSignificantRegression || reg.Outcome != hotreload.OutcomeHurt {
			t.Fatalf("expected significant_regression/hurt, got %+v", reg)
		}
	})
}

func TestRatchetPromotionRefutationAndFaultRecovery(t *testing.T) {
	reg := hotreload.NewSlotRegistry()
	slot := hotreload.GatherTopKSlot()
	if err := reg.Register(slot); err != nil {
		t.Fatal(err)
	}

	sess := hotreload.NewSessionWithRunID("ratchet-run-1", "GB10 (sm_121a)", 32768)
	var restarts atomic.Int32
	var gateCalls atomic.Int32

	r := hotreload.NewRatchet(hotreload.RatchetConfig{
		Session:        sess,
		Registry:       reg,
		AttemptTimeout: 50 * time.Millisecond,
		FaultRecovery: hotreload.FaultRecovery{
			MaxRestarts: 2,
			RestartFunc: func(ctx context.Context, reason string) error {
				restarts.Add(1)
				return nil
			},
		},
		PromotionGate: func(ctx context.Context, h hotreload.Hypothesis, score hotreload.ScoreResult) error {
			gateCalls.Add(1)
			if h.Key == "gate-fail" {
				return errors.New("compute-sanitizer: racecheck error")
			}
			return nil
		},
	})

	// Seed a previously refuted key and verify enqueue rejects it.
	r.SeedRefuted("already-tried")
	if err := r.Enqueue(hotreload.Hypothesis{ID: "H0", Key: "already-tried", SlotName: "gatherTopK", Source: slot.Source, Launch: slot.Launch}); !errors.Is(err, hotreload.ErrHypothesisRefuted) {
		t.Fatalf("Enqueue(refuted) = %v, want ErrHypothesisRefuted", err)
	}

	// Queue: 1) illegal address fault -> triggers restart, preserves RunID & monotonic gen;
	//        2) significant win blocked by promotion gate -> refuted, best unchanged;
	//        3) significant win passing promotion gate -> advances best & serving gen.
	for _, h := range []hotreload.Hypothesis{
		{ID: "H1", Key: "poison-kernel", SlotName: "gatherTopK", Source: slot.Source + "\n// h1\n", Launch: slot.Launch},
		{ID: "H2", Key: "gate-fail", SlotName: "gatherTopK", Source: slot.Source + "\n// h2\n", Launch: slot.Launch},
		{ID: "H3", Key: "vectorize-float4", SlotName: "gatherTopK", Source: slot.Source + "\n// h3\n", Launch: slot.Launch},
	} {
		if err := r.Enqueue(h); err != nil {
			t.Fatalf("Enqueue(%s): %v", h.ID, err)
		}
	}

	attempts, err := r.RunAll(context.Background(), func(ctx context.Context, h hotreload.Hypothesis, best hotreload.BestState) (hotreload.ScoreResult, error) {
		if h.Key == "poison-kernel" {
			return hotreload.ScoreResult{}, errors.New("cudaErrorIllegalAddress: warp illegal memory access")
		}
		return hotreload.ScoreResult{
			Verdict:        hotreload.VerdictSignificantWin,
			Outcome:        hotreload.OutcomeHelped,
			ParityPassed:   true,
			HeldOutPassed:  true,
			MeanSpeedupPct: 18.5,
			DeviceArch:     "sm_121a",
		}, nil
	})
	if err != nil {
		t.Fatalf("RunAll: %v", err)
	}
	if len(attempts) != 3 {
		t.Fatalf("attempts = %d, want 3", len(attempts))
	}
	if restarts.Load() != 1 || r.Restarts() != 1 {
		t.Fatalf("restarts = %d/%d, want 1", restarts.Load(), r.Restarts())
	}
	if !attempts[0].RecoveredFault || attempts[0].Promoted || attempts[0].GenerationID != 1 {
		t.Fatalf("attempt 0 unexpected: %+v", attempts[0])
	}
	if attempts[1].Promoted || attempts[1].GenerationID != 2 || !r.IsRefuted("gate-fail") {
		t.Fatalf("attempt 1 unexpected: %+v", attempts[1])
	}
	if !attempts[2].Promoted || attempts[2].GenerationID != 3 || !strings.HasPrefix(attempts[2].StagingRef, "refs/staging/ratchet-run-1/gen-3-") {
		t.Fatalf("attempt 2 unexpected: %+v", attempts[2])
	}
	if sess.RunID() != "ratchet-run-1" || sess.ServingGenerationID() != 3 {
		t.Fatalf("session state after recovery/promotion: run=%q serving=%d", sess.RunID(), sess.ServingGenerationID())
	}
	if gateCalls.Load() != 2 {
		t.Fatalf("promotion gate calls = %d, want 2", gateCalls.Load())
	}
	if r.Best().GenerationID != 3 {
		t.Fatalf("best gen = %d, want 3", r.Best().GenerationID)
	}
}

func TestLazyPaneCacheSingleflightAndLiveViewEndpoint(t *testing.T) {
	cache := hotreload.NewLazyPaneCache(4)
	var calls atomic.Int32
	gate := make(chan struct{})

	cache.Register(1, "SASS", func(ctx context.Context) (hotreload.Pane, error) {
		calls.Add(1)
		<-gate
		return hotreload.Pane{Text: "/*0000*/ EXIT;\n", Note: "decoded lazily"}, nil
	})

	const workers = 8
	var wg sync.WaitGroup
	errs := make(chan error, workers)
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			p, err := cache.Get(context.Background(), 1, "SASS")
			if err != nil {
				errs <- err
				return
			}
			if p.Name != "SASS" || !strings.Contains(p.Text, "EXIT;") {
				errs <- errors.New("unexpected pane text")
			}
		}()
	}
	time.Sleep(10 * time.Millisecond)
	close(gate)
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatalf("concurrent Get: %v", err)
	}
	if calls.Load() != 1 {
		t.Fatalf("provider called %d times under singleflight, want 1", calls.Load())
	}

	// Register gen 2 and verify lazy diff against cached gen 1.
	cache.Register(2, "SASS", func(ctx context.Context) (hotreload.Pane, error) {
		return hotreload.Pane{Text: "/*0000*/ NOP;\n/*0010*/ EXIT;\n"}, nil
	})

	lv := hotreload.NewLiveView(hotreload.LiveViewConfig{
		AllowUnauthenticatedLoopback: true,
		PaneCache:                    cache,
	})
	sess := hotreload.NewSessionWithRunID("lazy-run", "GB10", 1024)
	g1 := sess.BeginAttempt("sha1")
	g1.Status, g1.ParityPassed = hotreload.StatusOK, true
	_ = sess.Record(g1, nil)
	g2 := sess.BeginAttempt("sha2")
	g2.Status, g2.ParityPassed = hotreload.StatusOK, true
	snap := sess.Record(g2, nil)
	if err := lv.Publish(snap); err != nil {
		t.Fatal(err)
	}

	rr := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/api/pane?gen=2&name=SASS", nil)
	req.Host = "127.0.0.1:8090"
	lv.ServeHTTP(rr, req)
	if rr.Code != http.StatusOK {
		t.Fatalf("GET /api/pane status = %d body=%q, want 200", rr.Code, rr.Body.String())
	}
	var got hotreload.Pane
	if err := json.Unmarshal(rr.Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if got.Name != "SASS" || !strings.Contains(got.Diff, "+ /*0000*/ NOP;") {
		t.Fatalf("unexpected lazy pane response: %+v", got)
	}
}

func TestIsContextPoisonErrorDriverSentinels(t *testing.T) {
	tests := []struct {
		name string
		err  error
		want bool
	}{
		{name: "ErrIllegalAddress", err: driver.ErrIllegalAddress, want: true},
		{name: "wrapped ErrIllegalAddress", err: fmt.Errorf("launch: %w", driver.ErrIllegalAddress), want: true},
		{name: "ErrAssert", err: driver.ErrAssert, want: true},
		{name: "wrapped ErrAssert", err: fmt.Errorf("sync: %w", driver.ErrAssert), want: true},
		{name: "ErrLaunchTimeout", err: driver.ErrLaunchTimeout, want: true},
		{name: "wrapped ErrLaunchTimeout", err: fmt.Errorf("kernel: %w", driver.ErrLaunchTimeout), want: true},
		{name: "ErrContextIsDestroyed", err: driver.ErrContextIsDestroyed, want: true},
		{name: "wrapped ErrContextIsDestroyed", err: fmt.Errorf("ctx: %w", driver.ErrContextIsDestroyed), want: true},
		{name: "non-poison driver error", err: driver.ErrInvalidValue, want: false},
		{name: "wrapped non-poison driver error", err: fmt.Errorf("arg: %w", driver.ErrInvalidValue), want: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := hotreload.IsContextPoisonError(tt.err); got != tt.want {
				t.Errorf("IsContextPoisonError(%v) = %v, want %v", tt.err, got, tt.want)
			}
		})
	}
}
