package pdsim

import (
	"math"
	"strings"
	"testing"
)

// parityRouter sends even request IDs to GPU 1 and odd ones to GPU 0.
type parityRouter struct{}

func (parityRouter) Name() string { return "parity" }

func (parityRouter) Route(req RequestSpec, loads []GPULoad) int { return 1 - req.ID%2 }

func clockConfig(perGPU bool, r Router) SimConfig {
	cfg := DefaultSimConfig(nil, LevelNode, 2)
	cfg.Router = r
	cfg.PerGPUClocks = perGPU
	return cfg
}

// TestPerGPUClocksAgreeOnBalancedArms checks that on a balanced arm,
// identical requests spread round robin, the per-GPU clocks and the
// lockstep step agree: both GPUs carry the same rows, so the slowest GPU
// is every GPU.
func TestPerGPUClocksAgreeOnBalancedArms(t *testing.T) {
	reqs := GenerateServebenchSet("clk", 1, 1, 256, FixedDist(256), FixedDist(64))
	lock := RunClosedLoop(clockConfig(false, RoundRobinRouter{}), NewStaticMixedPolicy(), reqs, 32)
	per := RunClosedLoop(clockConfig(true, RoundRobinRouter{}), NewStaticMixedPolicy(), reqs, 32)
	if per.Error != "" || per.NumRequests != len(reqs) || lock.NumRequests != len(reqs) {
		t.Fatalf("per-GPU %d (%q), lockstep %d of %d requests", per.NumRequests, per.Error, lock.NumRequests, len(reqs))
	}
	within := func(name string, a, b, tol float64) {
		if math.Abs(a-b) > tol*math.Max(math.Abs(a), math.Abs(b)) {
			t.Errorf("%s: per-GPU %g, lockstep %g: differ by more than %g%%", name, a, b, 100*tol)
		}
	}
	within("tok/s", per.ThroughputTokPerSec, lock.ThroughputTokPerSec, 0.02)
	within("itl p50", per.ITLP50MS, lock.ITLP50MS, 0.001)
	within("ttft p50", per.TTFTP50MS, lock.TTFTP50MS, 0.02)
}

// TestPerGPUClocksSeparateLightGPU checks that on an imbalanced arm the
// light GPU's requests run at their own pace: with per-GPU clocks their
// ITL is what it is with the heavy GPU's requests absent, while the
// lockstep step makes them wait for the heavy GPU's prefill.
func TestPerGPUClocksSeparateLightGPU(t *testing.T) {
	var reqs, light []RequestSpec
	for i := range 32 {
		r := RequestSpec{ID: i, PromptTokens: 2000, OutputTokens: 2}
		if i%2 == 0 {
			r.PromptTokens, r.OutputTokens = 8, 30
			light = append(light, r)
		}
		reqs = append(reqs, r)
	}
	alone := RunOpenLoop(clockConfig(true, parityRouter{}), NewStaticMixedPolicy(), light)
	per := RunOpenLoop(clockConfig(true, parityRouter{}), NewStaticMixedPolicy(), reqs)
	lock := RunOpenLoop(clockConfig(false, parityRouter{}), NewStaticMixedPolicy(), reqs)
	for _, m := range []SimMetrics{alone, per, lock} {
		if m.Error != "" || m.NumRequests == 0 {
			t.Fatalf("run failed: %d requests, %q", m.NumRequests, m.Error)
		}
	}
	if math.Abs(per.ITLP50MS-alone.ITLP50MS) > 1e-9 {
		t.Errorf("per-GPU itl p50 %g, light GPU alone %g: the heavy GPU slowed the light one", per.ITLP50MS, alone.ITLP50MS)
	}
	if lock.ITLP50MS < 1.5*per.ITLP50MS {
		t.Errorf("lockstep itl p50 %g, per-GPU %g: want lockstep to show the heavy GPU's steps", lock.ITLP50MS, per.ITLP50MS)
	}
}

func TestPerGPUClocksRefuse(t *testing.T) {
	reqs := GenerateServebenchSet("clk", 1, 1, 8, FixedDist(64), FixedDist(8))
	planned := clockConfig(true, RoundRobinRouter{})
	planned.Planner = newPlanner(t, DefaultL4Llama1BCostModel(), 40)
	one := clockConfig(true, RoundRobinRouter{})
	one.NumGPUs = 1
	tests := []struct {
		name   string
		cfg    SimConfig
		policy Policy
		want   string
	}{
		{"no router", clockConfig(true, nil), NewStaticMixedPolicy(), "router"},
		{"one GPU", one, NewStaticMixedPolicy(), "two GPUs"},
		{"role split", clockConfig(true, RoundRobinRouter{}), NewStaticRoleSplitPolicy(1, 1, 0), "mixed"},
		{"planner", planned, NewStaticMixedPolicy(), "single-GPU"},
		{"dynamic policy", clockConfig(true, RoundRobinRouter{}), NewReactivePolicy(), "static"},
	}
	for _, tt := range tests {
		if m := RunClosedLoop(tt.cfg, tt.policy, reqs, 4); !strings.Contains(m.Error, tt.want) || m.NumRequests != 0 {
			t.Errorf("%s: %d requests, error %q, want %q", tt.name, m.NumRequests, m.Error, tt.want)
		}
	}
}

func TestPerGPUClocksCapAndEnvelope(t *testing.T) {
	reqs := GeneratePoisson(1, 200, 64, FixedDist(1500), FixedDist(16))
	wide := DefaultL4Llama1BCostModel()
	wide.MaxStepRows = 2048
	cfg := clockConfig(true, LeastLoadedRouter{})
	cfg.Model = wide
	m := RunCappedOpenLoop(cfg, NewStaticMixedPolicy(), reqs, 4)
	if m.Error != "" || m.NumRequests != len(reqs) {
		t.Fatalf("capped run: %d of %d requests, %q", m.NumRequests, len(reqs), m.Error)
	}
	// The cap holds arrivals back, and their TTFT counts the wait.
	cfg.Model = wide
	if open := RunOpenLoop(cfg, NewStaticMixedPolicy(), reqs); m.TTFTP99MS <= open.TTFTP99MS {
		t.Errorf("ttft p99 capped %g, uncapped %g: want the cap's wait counted", m.TTFTP99MS, open.TTFTP99MS)
	}
	if m.ExtrapolatedSteps == 0 || m.EnvelopeOwed {
		t.Errorf("wide steps: extrapolated %d owed %v, want them counted", m.ExtrapolatedSteps, m.EnvelopeOwed)
	}
	cfg.Model = DefaultL4Llama1BCostModel()
	if m := RunCappedOpenLoop(cfg, NewStaticMixedPolicy(), reqs, 4); m.ExtrapolatedSteps != 0 {
		t.Errorf("512-row steps: %d extrapolated, want none", m.ExtrapolatedSteps)
	}
}

// TestPerGPUClocksSlotBound checks that each GPU admits by the serving
// rule: with more clients than slots, every GPU fills its MaxBatch slots
// and never exceeds them.
func TestPerGPUClocksSlotBound(t *testing.T) {
	cfg := clockConfig(true, RoundRobinRouter{})
	cfg.MaxBatch = 3
	peak := make([]int, 2)
	cfg.ObserveStep = func(r StepRecord) { peak[r.GPU] = max(peak[r.GPU], r.Running) }
	m := RunClosedLoop(cfg, NewStaticMixedPolicy(), GenerateServebenchSet("slots", 1, 1, 48, FixedDist(700), FixedDist(16)), 18)
	if m.Error != "" || m.NumRequests != 48 {
		t.Fatalf("run: %d requests, %q", m.NumRequests, m.Error)
	}
	if peak[0] != 3 || peak[1] != 3 {
		t.Fatalf("peak running per GPU %v, want [3 3]", peak)
	}
}
