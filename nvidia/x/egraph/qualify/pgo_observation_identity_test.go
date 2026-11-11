package qualify

import (
	"reflect"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
)

func TestPGOMatchObservationIdentity(t *testing.T) {
	obs := []KernelObservation{{Name: "other", DurationNs: 1}, {Name: "wanted", DurationNs: 2}}
	tests := []struct {
		name, kernel string
		idx          int
		used         []bool
		wantIndex    int
	}{
		{"unmatched named", "missing", 0, []bool{false, false}, -1},
		{"named selects matching index", "wanted", 0, []bool{false, false}, 1},
		{"named ignores positional index", "wanted", -1, []bool{false, false}, 1},
		{"anonymous positional", "", 0, []bool{false, false}, 0},
		{"anonymous negative index", "", -1, []bool{false, false}, -1},
		{"anonymous large index", "", 2, []bool{false, false}, -1},
		{"named short bookkeeping", "wanted", 0, []bool{false}, -1},
		{"anonymous short bookkeeping", "", 0, []bool{false}, -1},
		{"nil bookkeeping", "wanted", 0, nil, -1},
		{"consumed name no positional fallback", "wanted", 0, []bool{false, true}, -1},
		{"consumed positional", "", 0, []bool{true, false}, -1},
		{"oversized bookkeeping preserved", "wanted", 0, []bool{false, false, true}, 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			used := slices.Clone(tt.used)
			before := slices.Clone(used)
			got, ok := MatchObservation(tt.kernel, tt.idx, obs, used)
			if ok != (tt.wantIndex >= 0) {
				t.Fatalf("match=%v observation=%+v", ok, got)
			}
			if tt.wantIndex < 0 {
				if got != (KernelObservation{}) || !slices.Equal(used, before) {
					t.Fatalf("unmatched input changed state: observation=%+v used=%v", got, used)
				}
				return
			}
			if !reflect.DeepEqual(got, obs[tt.wantIndex]) {
				t.Fatalf("got %+v, want %+v", got, obs[tt.wantIndex])
			}
			before[tt.wantIndex] = true
			if !slices.Equal(used, before) {
				t.Fatalf("used=%v, want %v", used, before)
			}
		})
	}
}

func TestPGOMatchObservationVariantNames(t *testing.T) {
	for _, name := range []string{"wanted_launch", "wanted_launch_c", "wanted_wgmma", "_Z6wantedPfi"} {
		used := []bool{false}
		got, ok := MatchObservation("wanted", 0, []KernelObservation{{Name: name}}, used)
		if !ok || got.Name != name || !used[0] {
			t.Fatalf("supported name %q no longer matches", name)
		}
	}
	for _, name := range []string{"", "missing"} {
		if _, ok := MatchObservation(name, 0, nil, nil); ok {
			t.Fatal("empty observation matched")
		}
	}
}

func TestPGOPlanRejectsUnrelatedNamedObservation(t *testing.T) {
	b := cudalower.NewBuilder()
	x := b.Input("x", cudalower.BF16, 2, 256)
	w := b.Input("w", cudalower.BF16, 64, 256)
	y := b.MatMul(x, w)
	ss := b.ReduceSum(b.Map(cudalower.MustLambda("(mul $0 $0)"), y))
	expr, err := cudalower.Optimize(b.G, b.Map(cudalower.MustLambda("(mul $0 (rsqrt (add (div $1 64) 1e-5)))"), y, ss))
	if err != nil {
		t.Fatal(err)
	}
	plan, err := cudalower.Compile(expr, "identity_gate", cudalower.BF16)
	if err != nil {
		t.Fatal(err)
	}
	if len(plan.Kernels) != 2 || plan.Kernels[0].GEMM == nil {
		t.Fatalf("unexpected plan %+v", plan)
	}
	for _, matched := range []bool{false, true} {
		name := "unrelated_kernel"
		if matched {
			name = plan.Kernels[0].GEMM.Name
		}
		refined, mega, actions, err := RefinePlan(plan, ProfileReceipt{Observations: []KernelObservation{{Name: name, DurationNs: 5000, LaunchGapNs: 2000}}})
		if err != nil {
			t.Fatal(err)
		}
		if matched {
			if mega == nil || len(actions) == 0 {
				t.Fatal("matched launch observation no longer guides refinement")
			}
		} else if mega != nil || len(actions) != 0 || !reflect.DeepEqual(refined, plan) {
			t.Fatalf("unrelated observation changed plan: mega=%v actions=%v", mega != nil, actions)
		}
	}
}
