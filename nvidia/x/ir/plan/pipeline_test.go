package plan

import (
	"errors"
	"fmt"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudakernel "github.com/tmc/lib/nvidia/x/cuda/kernel"
	cudair "github.com/tmc/lib/nvidia/x/ir/graph"
)

type span struct{ start, finish float64 }

// simulate runs sched the way the device would: each stream runs its ops
// in submission order, a run takes dur(stage, microbatch), a record marks
// its event complete when the stream reaches it, and a wait holds its
// stream until the latest record of the event submitted before it has
// completed, or not at all if none was.
func simulate(sched []pipelineOp, dur func(s, b int) float64) map[[2]int]span {
	clock := make(map[int]float64)
	recorded := make(map[int]float64)
	spans := make(map[[2]int]span)
	for _, op := range sched {
		switch op.kind {
		case opRun:
			start := clock[op.stream]
			clock[op.stream] = start + dur(op.stage, op.mb)
			spans[[2]int{op.stage, op.mb}] = span{start, clock[op.stream]}
		case opRecord:
			recorded[op.event] = clock[op.stream]
		case opWait:
			if t, ok := recorded[op.event]; ok && t > clock[op.stream] {
				clock[op.stream] = t
			}
		}
	}
	return spans
}

// checkPipelineOrder reports the first violation of the pipeline's two
// rules: stage s of microbatch b starts after stage s-1 of b and stage s
// of b-1 have finished.
func checkPipelineOrder(spans map[[2]int]span, stages, microbatches int) error {
	if len(spans) != stages*microbatches {
		return fmt.Errorf("%d runs, want %d", len(spans), stages*microbatches)
	}
	for s := range stages {
		for b := range microbatches {
			sp, ok := spans[[2]int{s, b}]
			if !ok {
				return fmt.Errorf("stage %d microbatch %d did not run", s, b)
			}
			if s > 0 && sp.start < spans[[2]int{s - 1, b}].finish {
				return fmt.Errorf("stage %d microbatch %d started at %v before stage %d finished at %v", s, b, sp.start, s-1, spans[[2]int{s - 1, b}].finish)
			}
			if b > 0 && sp.start < spans[[2]int{s, b - 1}].finish {
				return fmt.Errorf("stage %d microbatch %d started at %v before microbatch %d finished at %v", s, b, sp.start, b-1, spans[[2]int{s, b - 1}].finish)
			}
		}
	}
	return nil
}

func overlapped(spans map[[2]int]span) bool {
	for k, a := range spans {
		for l, b := range spans {
			if k[0] != l[0] && a.start < b.finish && b.start < a.finish {
				return true
			}
		}
	}
	return false
}

func checkSchedule(sched []pipelineOp, stages, microbatches int) error {
	for seed := range uint64(64) {
		r := rand.New(rand.NewPCG(seed, uint64(stages*16+microbatches)))
		durs := make(map[[2]int]float64)
		dur := func(s, b int) float64 {
			k := [2]int{s, b}
			if _, ok := durs[k]; !ok {
				durs[k] = 1 + r.Float64()*9
			}
			return durs[k]
		}
		if err := checkPipelineOrder(simulate(sched, dur), stages, microbatches); err != nil {
			return fmt.Errorf("seed %d: %w", seed, err)
		}
	}
	return nil
}

func TestPipelineScheduleOrder(t *testing.T) {
	for stages := 1; stages <= 4; stages++ {
		for microbatches := 1; microbatches <= 5; microbatches++ {
			sched := pipelineSchedule(stages, microbatches)
			if err := checkSchedule(sched, stages, microbatches); err != nil {
				t.Errorf("%d stages, %d microbatches: %v", stages, microbatches, err)
			}
			// The schedule must not serialize what the rules let overlap.
			even := simulate(sched, func(int, int) float64 { return 1 })
			if want := stages > 1 && microbatches > 1; overlapped(even) != want {
				t.Errorf("%d stages, %d microbatches: overlap %v, want %v", stages, microbatches, !want, want)
			}
		}
	}
}

// TestPipelineScheduleMutations checks that the order check fails when a
// schedule drops either rule.
func TestPipelineScheduleMutations(t *testing.T) {
	const stages, microbatches = 3, 3
	mutations := []struct {
		name   string
		mutate func([]pipelineOp) []pipelineOp
	}{
		{"drop stage waits", func(sched []pipelineOp) []pipelineOp {
			var out []pipelineOp
			for _, op := range sched {
				if op.kind != opWait {
					out = append(out, op)
				}
			}
			return out
		}},
		{"stream per microbatch", func(sched []pipelineOp) []pipelineOp {
			for i := range sched {
				// Keep each microbatch's record and wait on the stream
				// of the run they bracket.
				mb := sched[i].mb
				if sched[i].kind != opRun {
					mb = sched[i].event / (stages - 1)
				}
				sched[i].stream = sched[i].stream*microbatches + mb
			}
			return sched
		}},
	}
	for _, m := range mutations {
		t.Run(m.name, func(t *testing.T) {
			sched := m.mutate(pipelineSchedule(stages, microbatches))
			if err := checkSchedule(sched, stages, microbatches); err == nil {
				t.Fatal("order check accepted a schedule without the rule")
			} else {
				t.Logf("rejected: %v", err)
			}
		})
	}
}

func TestRunPipelineScheduleStopsAtFailure(t *testing.T) {
	const stages, microbatches = 3, 3
	sched := pipelineSchedule(stages, microbatches)
	boom := errors.New("injected")
	for fs := range stages {
		for fb := range microbatches {
			var log []string
			ops := pipelineOps{
				run: func(stream, s, b int) error {
					log = append(log, fmt.Sprintf("run %d/%d", s, b))
					if s == fs && b == fb {
						return boom
					}
					return nil
				},
				record: func(stream, e int) error { log = append(log, fmt.Sprintf("record %d", e)); return nil },
				wait:   func(stream, e int) error { log = append(log, fmt.Sprintf("wait %d", e)); return nil },
			}
			if err := runPipelineSchedule(sched, ops); !errors.Is(err, boom) {
				t.Fatalf("failure at %d/%d: err=%v", fs, fb, err)
			}
			last := fmt.Sprintf("run %d/%d", fs, fb)
			if log[len(log)-1] != last {
				t.Errorf("failure at %d/%d: submissions continued: %s", fs, fb, strings.Join(log, ", "))
			}
			// Every later stage of the failed microbatch, and every
			// later microbatch, is absent.
			for _, entry := range log[:len(log)-1] {
				var s, b int
				if n, _ := fmt.Sscanf(entry, "run %d/%d", &s, &b); n == 2 && (b > fb || (b == fb && s >= fs)) {
					t.Errorf("failure at %d/%d: %s ran before it", fs, fb, entry)
				}
			}
		}
	}
}

// chainPlan compiles, without a device, a plan of steps unary steps.
func chainPlan(t *testing.T, steps int) (*ExecutablePlan, func(in, out driver.DevicePtr) *Bindings) {
	t.Helper()
	g := cudair.NewGraph()
	n := g.AddInput("x", []int{64}, cudair.Float32)
	for range steps {
		n = g.AddUnary("neg", n)
	}
	if err := g.SetOutputs(n); err != nil {
		t.Fatal(err)
	}
	snap, err := g.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	p, err := Compile(snap)
	if err != nil {
		t.Fatal(err)
	}
	out := n.Name
	return p, func(in, o driver.DevicePtr) *Bindings {
		b := NewBindings()
		if err := b.SetInput("x", in, 256, nil); err != nil {
			t.Fatal(err)
		}
		if err := b.SetOutput(out, o, 256, nil); err != nil {
			t.Fatal(err)
		}
		return b
	}
}

func TestCheckPipeline(t *testing.T) {
	stream := &cuda.Stream{}
	p, bind := chainPlan(t, 3)
	one := []*Bindings{bind(0x1000, 0x2000)}
	two := []*Bindings{bind(0x1000, 0x2000), bind(0x1000, 0x3000)}
	for _, tc := range []struct {
		name   string
		plan   *ExecutablePlan
		stages []Stage
		mbs    []*Bindings
		want   string
	}{
		{"ok", p, []Stage{{1, stream}, {2, stream}}, two, ""},
		{"vendor matmul", &ExecutablePlan{steps: []StepPlan{{NodeName: "mm", Backend: BackendCuBLASLt}}}, []Stage{{1, stream}}, one, "step mm selects"},
		{"finite worker", &ExecutablePlan{megaArtifact: &cudakernel.Artifact{}}, []Stage{{1, stream}}, one, "finite worker"},
		{"no stages", p, nil, one, "no stages"},
		{"empty stage", p, []Stage{{0, stream}, {3, stream}}, one, "stage 0 has 0 steps"},
		{"no stream", p, []Stage{{3, nil}}, one, "stage 0 has no stream"},
		{"short", p, []Stage{{2, stream}}, one, "cover 2 steps, plan has 3"},
		{"long", p, []Stage{{3, stream}, {1, stream}}, one, "cover 4 steps, plan has 3"},
		{"no microbatches", p, []Stage{{3, stream}}, nil, "no microbatches"},
		{"nil microbatch", p, []Stage{{3, stream}}, []*Bindings{one[0], nil}, "microbatch 1 has nil bindings"},
		{"unbound microbatch", p, []Stage{{3, stream}}, []*Bindings{one[0], NewBindings()}, "microbatch 1"},
		{"shared output", p, []Stage{{3, stream}}, []*Bindings{one[0], bind(0x4000, 0x2000)}, "microbatch 0 output"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			bounds, err := tc.plan.checkPipeline(tc.stages, tc.mbs)
			if tc.want == "" {
				if err != nil || !slices.Equal(bounds, []int{0, 1, 3}) {
					t.Fatalf("bounds=%v err=%v", bounds, err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err=%v, want %q", err, tc.want)
			}
		})
	}
}

func TestDisjointMicrobatches(t *testing.T) {
	mb := func(in, out uint64) *Bindings {
		b := NewBindings()
		b.inputs["x"] = BufferBinding{DevicePtr: driver.DevicePtr(in), Bytes: 256}
		b.outputs["y"] = BufferBinding{DevicePtr: driver.DevicePtr(out), Bytes: 256}
		return b
	}
	if err := disjointMicrobatches([]*Bindings{mb(0x1000, 0x2000), mb(0x1000, 0x3000)}); err != nil {
		t.Fatalf("shared input refused: %v", err)
	}
	if err := disjointMicrobatches([]*Bindings{mb(0x1000, 0x2000), mb(0x1000, 0x2080)}); !errors.Is(err, ErrOverlappingOutputs) {
		t.Fatalf("overlapping outputs: %v", err)
	}
	if err := disjointMicrobatches([]*Bindings{mb(0x1000, 0x2000), mb(0x2000, 0x3000)}); !errors.Is(err, ErrOverlappingOutputs) {
		t.Fatalf("output read by another microbatch: %v", err)
	}
}
