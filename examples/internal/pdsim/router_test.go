package pdsim

import "testing"

func TestRouters(t *testing.T) {
	loads := []GPULoad{{Queued: 2, Active: 3}, {Queued: 1, Active: 1}, {Queued: 0, Active: 2}}
	tests := []struct {
		router Router
		id     int
		want   int
	}{
		{RoundRobinRouter{}, 0, 0},
		{RoundRobinRouter{}, 4, 1},
		{LeastLoadedRouter{}, 0, 1},
		{LeastLoadedRouter{}, 7, 1},
		{PinnedRouter{GPU: 2}, 5, 2},
	}
	for _, tt := range tests {
		if got := tt.router.Route(RequestSpec{ID: tt.id}, loads); got != tt.want {
			t.Errorf("%s.Route(id=%d) = %d, want %d", tt.router.Name(), tt.id, got, tt.want)
		}
	}
	if got := (LeastLoadedRouter{}).Route(RequestSpec{}, []GPULoad{{Active: 1}, {Active: 1}}); got != 0 {
		t.Errorf("least-loaded tie = %d, want 0", got)
	}
}

// TestRouterSetsPerGPUBatches checks that the simulator steps each GPU's
// routed requests: pinning every request to one GPU of two must run slower
// than balancing them.
func TestRouterSetsPerGPUBatches(t *testing.T) {
	reqs := FixedWorkloadPointSet(1, 2)
	run := func(r Router) SimMetrics {
		cfg := DefaultSimConfig(DefaultL4Llama1BCostModel(), LevelNode, 2)
		cfg.Router = r
		return RunClosedLoop(cfg, NewStaticRoleSplitPolicy(0, 0, 2), reqs, 64)
	}
	balanced := run(LeastLoadedRouter{})
	pinned := run(PinnedRouter{GPU: 0})
	if !(pinned.ThroughputTokPerSec < 0.8*balanced.ThroughputTokPerSec) {
		t.Errorf("pinned tok/s = %.0f, balanced %.0f: want pinned below 80%% of balanced",
			pinned.ThroughputTokPerSec, balanced.ThroughputTokPerSec)
	}
	if !(pinned.ITLP99MS > balanced.ITLP99MS) {
		t.Errorf("pinned itl p99 = %.1fms, balanced %.1fms: want pinned higher", pinned.ITLP99MS, balanced.ITLP99MS)
	}
}
