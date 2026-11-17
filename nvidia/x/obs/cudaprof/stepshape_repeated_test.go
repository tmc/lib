package cudaprof

import (
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
	"testing"
	// kernel is one launch in a torch-like capture: its symbol, its grid, the
	// domain of the launch record it has ("runtime", "driver", or "" for none)
	// and the step range it was launched in.
)

type repeatedShapeKernel struct {
	symbol string
	grid   int
	domain string
	step   int
}

// torchCapture lays kernels out the way a PyTorch step does: one NVTX range
// per step on one thread, each kernel launched by one call inside it, the
// framework's through the runtime and a library's through the driver.
func torchCapture(t *testing.T, kernels []repeatedShapeKernel) timeline.Records {
	t.Helper()
	var r timeline.Records
	steps := map[int]bool{}
	for i, k := range kernels {
		c := uint32(i + 1)
		at := int64(1000*k.step + 10*i)
		r.Activities = append(r.Activities, timeline.Activity{Journal: "j", Name: k.symbol, Start: at + 5000, End: at + 5005, Correlation: c, Grid: [3]int{k.grid, 1, 1}, Block: [3]int{128, 1, 1}})
		if k.domain != "" {
			r.Calls = append(r.Calls, timeline.Call{Journal: "j", Process: 1, Thread: 2, Domain: k.domain, Correlation: c, Start: at + 1, End: at + 2})
		}
		if !steps[k.step] {
			steps[k.step] = true
			token, dtype, cache := k.step, "float32", 0
			text, err := obsprofcore.Encode(obsprofcore.Metadata{Phase: "decode", Token: &token, Operation: "backward", DType: &dtype, CacheLength: &cache})
			if err != nil {
				t.Fatal(err)
			}
			r.Ranges = append(r.Ranges, timeline.Range{Journal: "j", Process: 1, Thread: 2, Name: text, Start: int64(1000 * k.step), End: int64(1000*k.step + 999)})
		}
	}
	return r
}

// backward is one step of a cuDNN backward call: nine FFT launches with one
// geometry, a framework fill through the runtime, and a cuBLAS GEMM through
// the driver.
func backward(step, ffts int) []repeatedShapeKernel {
	var ks []repeatedShapeKernel
	for range ffts {
		ks = append(ks, repeatedShapeKernel{"fft2d_r2c_32x32", 4, "runtime", step})
	}
	return append(ks, repeatedShapeKernel{"FillFunctor", 1, "runtime", step}, repeatedShapeKernel{"cutlass_80_sgemm", 8, "driver", step})
}

func steps(n, ffts int) []repeatedShapeKernel {
	var ks []repeatedShapeKernel
	for s := range n {
		ks = append(ks, backward(s, ffts)...)
	}
	return ks
}

func TestRepeatedAndSplitDomains(t *testing.T) {
	for _, tt := range []struct {
		name         string
		base, target []repeatedShapeKernel
		domain       string
		pass         bool
		unevaluable  bool
		groups       int
		reason       string // of every unmatched kernel, if any
	}{
		{"repeated, equal counts, launch domain", steps(2, 9), steps(2, 9), "launch", true, false, 6, ""},
		{"repeated, counts differ", steps(2, 9), append(steps(1, 9), backward(1, 8)...), "launch", false, false, 5, ReasonCounts},
		{"split domains seen through driver", steps(2, 9), steps(2, 9), "driver", false, true, 2, ReasonUnavailable},
		{"split domains seen through runtime", steps(2, 9), steps(2, 9), "runtime", false, true, 4, ReasonUnavailable},
		{"repeated, symbols differ", steps(1, 9), append(append(steps(1, 8)[:7], repeatedShapeKernel{"fft2d_r2c_16x16", 4, "runtime", 0}), steps(1, 9)[8:]...), "launch", false, true, 2, ReasonAmbiguous},
		{"no record, the same in both", append(steps(1, 9), repeatedShapeKernel{"orphan", 2, "", 0}), append(steps(1, 9), repeatedShapeKernel{"orphan", 2, "", 0}), "launch", false, true, 3, ReasonUnavailable},
		{"no record, different kernels", append(steps(1, 9), repeatedShapeKernel{"orphan", 2, "", 0}), append(steps(1, 9), repeatedShapeKernel{"orphan", 3, "", 0}), "launch", false, false, 3, ReasonUnavailable},
		{"no record in one arm only", append(steps(1, 9), repeatedShapeKernel{"orphan", 2, "", 0}), steps(1, 9), "launch", false, false, 3, ReasonUnavailable},
		{"a real difference beside missing evidence", append(steps(1, 9), repeatedShapeKernel{"orphan", 2, "", 0}, repeatedShapeKernel{"extra", 2, "runtime", 0}), append(steps(1, 9), repeatedShapeKernel{"orphan", 2, "", 0}), "launch", false, false, 3, ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			base, target := torchCapture(t, tt.base), torchCapture(t, tt.target)
			got := CompareShapes(base, target, tt.domain)
			if got.Pass != tt.pass || got.Unevaluable != tt.unevaluable || len(got.Groups) != tt.groups {
				t.Fatalf("pass %v unevaluable %v groups %d, want %v %v %d; failures %v, unmatched %v", got.Pass, got.Unevaluable, len(got.Groups), tt.pass, tt.unevaluable, tt.groups, got.Failures, got.Unmatched)
			}
			for _, l := range append(got.BaseUnmatched, got.TargetUnmatched...) {
				if tt.reason != "" && l.Reason != tt.reason {
					t.Errorf("%s unmatched as %q, want %q", l.RawSymbol, l.Reason, tt.reason)
				}
			}
			n := [2]int{}
			for _, v := range got.Unmatched {
				n[0] += v[0]
				n[1] += v[1]
			}
			if n != [2]int{len(got.BaseUnmatched), len(got.TargetUnmatched)} {
				t.Errorf("unmatched_by_reason %v sums to %v, want %d/%d", got.Unmatched, n, len(got.BaseUnmatched), len(got.TargetUnmatched))
			}
			for _, g := range got.Groups {
				if g.Multiset != (len(g.Base) > 1) || len(g.Base) != len(g.Target) {
					t.Errorf("group %+v: multiset %v with %d/%d launches", g.Identity, g.Multiset, len(g.Base), len(g.Target))
				}
			}
		})
	}
}

// TestRepeatedMatchKeepsEveryLaunch: a multiset group holds every launch of
// its identity from both captures, so the duration distributions are over
// all of them, and no launch is counted twice.
func TestRepeatedMatchKeepsEveryLaunch(t *testing.T) {
	got := CompareShapes(torchCapture(t, steps(3, 9)), torchCapture(t, steps(3, 9)), "launch")
	if !got.Pass {
		t.Fatalf("failures %v", got.Failures)
	}
	var base, target int
	for _, g := range got.Groups {
		base += g.BaseDurations.Count
		target += g.TargetDurations.Count
	}
	if base != 33 || target != 33 {
		t.Errorf("groups hold %d/%d launches, want 33/33", base, target)
	}
}
