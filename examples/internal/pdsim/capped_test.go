package pdsim

import (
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
