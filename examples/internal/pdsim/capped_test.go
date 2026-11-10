package pdsim

import (
	"fmt"
	"reflect"
	"testing"
)

// burst returns n requests that all arrive at time zero.
func burst(n int) []RequestSpec {
	reqs := FixedWorkloadPointSet(1, 1)[:n]
	for i := range reqs {
		reqs[i].ArrivalTime = 0
	}
	return reqs
}

func TestCappedOpenLoop(t *testing.T) {
	for _, level := range []ActuatorLevel{LevelGPU, LevelNode} {
		t.Run(level.String(), func(t *testing.T) {
			cfg := DefaultSimConfig(DefaultL4Llama1BCostModel(), level, 0)
			pol := NewStaticMixedPolicy()
			reqs := burst(16)

			open := RunOpenLoop(cfg, pol, reqs)
			wide := RunCappedOpenLoop(cfg, pol, reqs, 64)
			wide.Concurrency = open.Concurrency
			if !reflect.DeepEqual(wide, open) {
				t.Errorf("cap 64 over 16 requests differs from no cap:\n%+v\n%+v", wide, open)
			}

			// At cap 1 the burst is served one request at a time, and
			// the last request's TTFT includes 15 requests' service.
			one := RunCappedOpenLoop(cfg, pol, reqs, 1)
			serial := RunClosedLoop(cfg, pol, reqs, 1)
			perReq := serial.DurationSec * 1000 / float64(len(reqs))
			if one.TTFTP99MS < 0.9*14*perReq {
				t.Errorf("cap 1: ttft p99 %.0fms, want at least 14 requests' service (%.0fms each) of admission wait",
					one.TTFTP99MS, perReq)
			}
			if one.ITLP99MS > serial.ITLP99MS+0.5 {
				t.Errorf("cap 1: itl p99 %.2fms, serial %.2fms: want one request in flight at a time",
					one.ITLP99MS, serial.ITLP99MS)
			}
			if !(open.TTFTP99MS < one.TTFTP99MS) {
				t.Errorf("no cap ttft p99 %.0fms, cap 1 %.0fms: want the cap to add wait", open.TTFTP99MS, one.TTFTP99MS)
			}
		})
	}
}

// recorder wraps a policy and records the most decoding requests it saw.
type recorder struct {
	Policy
	maxActive int
}

func (r *recorder) Decide(st ClusterState) Allocation {
	r.maxActive = max(r.maxActive, st.ActiveDecodeSeqs)
	return r.Policy.Decide(st)
}

// TestOverloadReachesTTFT offers about 1.5x what the node can serve. A
// request may start prefill only while fewer than MaxBatch per decoding
// GPU run, so the decoding set never exceeds that, the backlog waits
// before its first token, and TTFT p99 grows past a second. Without the
// bound, prefill runs ahead of decode and TTFT hides the overload.
func TestOverloadReachesTTFT(t *testing.T) {
	tests := []struct {
		level     ActuatorLevel
		policy    Policy
		router    Router
		rate      float64
		decodeCap int // GPUs that decode
	}{
		{LevelGPU, NewStaticGreenSplitPolicy(16), nil, 45, 1},
		{LevelGPU, NewStaticMixedPolicy(), nil, 35, 1},
		{LevelNode, NewStaticRoleSplitPolicy(0, 0, 2), nil, 70, 2},
		{LevelNode, NewStaticRoleSplitPolicy(0, 0, 2), LeastLoadedRouter{}, 70, 2},
		{LevelNode, NewStaticRoleSplitPolicy(1, 1, 0), nil, 70, 1},
		{LevelNode, NewStaticRoleSplitPolicy(1, 0, 1), nil, 70, 1},
	}
	for _, tt := range tests {
		cfg := DefaultSimConfig(DefaultL4Llama1BCostModel(), tt.level, 0)
		cfg.Router = tt.router
		reqs := GeneratePoisson(1, tt.rate, 1024, UniformDist(200, 400), FixedDist(128))
		rec := &recorder{Policy: tt.policy}
		m := RunOpenLoop(cfg, rec, reqs)
		name := fmt.Sprintf("%s/%s router=%v at %.0f req/s", tt.level, tt.policy.Name(), tt.router, tt.rate)
		if m.ReqPerSec > 0.8*tt.rate || m.TTFTP99MS < 1000 {
			t.Errorf("%s: served %.1f req/s, ttft p99 %.0fms; want served below 80%% and ttft p99 over 1s",
				name, m.ReqPerSec, m.TTFTP99MS)
		}
		if limit := tt.decodeCap * cfg.MaxBatch; rec.maxActive > limit {
			t.Errorf("%s: %d requests decoding at once, want at most %d", name, rec.maxActive, limit)
		}
	}
}
