package main

import (
	"io"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaevidence"
	"github.com/tmc/lib/nvidia/x/cudaprof/marker"
	"github.com/tmc/lib/nvidia/x/cudaprof/timeline"
)

// torchStep is one annotated training step as step 7's campaign B saw it:
// ffts identical FFT launches from one cuDNN backward call and a framework
// fill, both through the runtime, a cuBLAS GEMM through the driver, and
// orphans kernels with no launch record at all.
func torchStep(t *testing.T, r *timeline.Records, step, ffts, orphans int) {
	t.Helper()
	at := int64(10000 * step)
	token, dtype, cache := step, "float32", 0
	text, err := marker.Encode(marker.Metadata{Phase: "decode", Token: &token, Operation: "backward", DType: &dtype, CacheLength: &cache})
	if err != nil {
		t.Fatal(err)
	}
	r.Ranges = append(r.Ranges, timeline.Range{Journal: "j", Process: 1, Thread: 2, Name: text, Start: at, End: at + 9999})
	add := func(name string, grid int, domain string) {
		c := uint32(len(r.Activities) + 1)
		i := int64(len(r.Activities) % 1000)
		r.Activities = append(r.Activities, timeline.Activity{Journal: "j", Name: name, Start: at + 5000 + 4*i, End: at + 5002 + 4*i, Correlation: c, Grid: [3]int{grid, 1, 1}, Block: [3]int{128, 1, 1}})
		if domain != "" {
			r.Calls = append(r.Calls, timeline.Call{Journal: "j", Process: 1, Thread: 2, Domain: domain, Correlation: c, Start: at + 1 + 2*i, End: at + 2 + 2*i})
		}
	}
	for range ffts {
		add("fft2d_r2c_32x32", 4, "runtime")
	}
	add("FillFunctor", 1, "runtime")
	add("cutlass_80_sgemm", 8, "driver")
	for range orphans {
		add("orphan", 2, "")
	}
}

func torchSteps(t *testing.T, n, ffts, orphans int) timeline.Records {
	var r timeline.Records
	for s := range n {
		torchStep(t, &r, s, ffts, orphans)
	}
	return r
}

// TestCampaignShapeGateOnTorch replays the shape of step 7's campaign B,
// whose every block failed "unmatched kernels remain" with identical
// unmatched sets in both arms. Kernels split across launch domains and
// repeated identities now match; what still lacks evidence, identically in
// both arms, makes the campaign UNQUALIFIED with its counts in the
// receipt, and only a real shape difference fails.
func TestCampaignShapeGateOnTorch(t *testing.T) {
	tests := []struct {
		name     string
		domain   string
		ffts     [2]int // base, target
		orphans  [2]int
		want     cudaevidence.Verdict
		measured bool
		counts   string // in each block's shape_unevaluable, or the failure
	}{
		{"launch domain, repeats equal", "launch", [2]int{9, 9}, [2]int{0, 0}, cudaevidence.Complete, true, ""},
		{"driver domain alone", "driver", [2]int{9, 9}, [2]int{0, 0}, cudaevidence.Unqualified, true, "matched 2 of 22 base and 2 of 22 target kernels in 2 identities (0 repeated); required evidence unavailable 20/20"},
		{"runtime domain alone", "runtime", [2]int{9, 9}, [2]int{0, 0}, cudaevidence.Unqualified, true, "matched 20 of 22 base and 20 of 22 target kernels in 4 identities (2 repeated); required evidence unavailable 2/2"},
		{"no launch record, identically", "launch", [2]int{9, 9}, [2]int{2, 2}, cudaevidence.Unqualified, true, "required evidence unavailable 4/4"},
		{"repeat count differs", "launch", [2]int{9, 8}, [2]int{0, 0}, cudaevidence.Fail, false, "matched 4 of 22 base and 4 of 20 target kernels in 4 identities (0 repeated); launch counts differ 18/16"},
		{"no launch record, not identically", "launch", [2]int{9, 9}, [2]int{2, 1}, cudaevidence.Fail, false, "required evidence unavailable 4/2"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			o := testCampaignOptions(t)
			o.domain = tt.domain
			o.shape = campaignShape(o.domain)
			o.measure = func(_ string, arm int) (campaignMeasurement, error) {
				return campaignMeasurement{Records: torchSteps(t, 2, tt.ffts[arm], tt.orphans[arm]), WindowNanos: int64(100 + 10*arm)}, nil
			}
			err := runCampaign(o, io.Discard, io.Discard)
			r := readCampaignReport(t, o)
			if r.Verdict == nil || r.Verdict.Verdict != tt.want {
				t.Fatalf("verdict %+v, want %s", r.Verdict, tt.want)
			}
			if (err == nil) != (tt.want == cudaevidence.Complete) {
				t.Errorf("err = %v with verdict %s", err, r.Verdict.Verdict)
			}
			if len(r.Blocks) != 6 || r.Stopped != "" {
				t.Errorf("%d blocks, stopped %q: want all 6 run", len(r.Blocks), r.Stopped)
			}
			if measured := r.Effect.Status == cudaevidence.StatusMeasured; measured != tt.measured {
				t.Errorf("effect %+v, measured %v", r.Effect, tt.measured)
			}
			reasons := strings.Join(r.Verdict.Reasons, "\n")
			for _, b := range r.Blocks {
				unevaluable := strings.Join(b.ShapeUnevaluable, "\n")
				switch tt.want {
				case cudaevidence.Unqualified:
					if len(b.ShapeUnevaluable) != 2 || !strings.Contains(unevaluable, tt.counts) || len(b.Excluded) != 0 {
						t.Errorf("block %d: shape_unevaluable %q, excluded %q; want both pairs, with %q, and the block measured", b.Number, unevaluable, b.Excluded, tt.counts)
					}
					if !strings.Contains(reasons, "in 6 of 6 blocks, shape gate cannot be evaluated for every kernel") {
						t.Errorf("reasons %q", reasons)
					}
				case cudaevidence.Fail:
					if len(b.ShapeUnevaluable) != 0 || !strings.Contains(strings.Join(b.Excluded, "\n"), tt.counts) {
						t.Errorf("block %d: excluded %q, want the shape failure with %q", b.Number, b.Excluded, tt.counts)
					}
				default:
					if len(b.ShapeUnevaluable)+len(b.Excluded) != 0 {
						t.Errorf("block %d: shape_unevaluable %q, excluded %q", b.Number, b.ShapeUnevaluable, b.Excluded)
					}
				}
			}
			if tt.want != cudaevidence.Fail && strings.Contains(reasons, "shape gate: ") {
				t.Errorf("an unevaluable gate reported as a failure: %q", reasons)
			}
		})
	}
}
