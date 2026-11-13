package autotune_test

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/autotune"
)

// learnEnv, when set, makes TestDaemonLearnsAcrossProcesses run as a child
// that prints one learning run and exits.
const learnEnv = "AUTOTUNE_LEARN_CHILD"

// learnMarker prefixes the child's result line in the test output.
const learnMarker = "learned: "

// learnedStep is what one [autotune.Daemon.Step] learned.
type learnedStep struct {
	Trials  []string
	Weights autotune.ScheduleWeights
}

// learned is the result of one learning run: what each step sampled and
// learned, and the online model it left.
type learned struct {
	Steps []learnedStep
	Model json.RawMessage
}

// learn runs two daemon steps over candidates whose predicted costs tie
// after the first trial, so that what is sampled next, and so what the
// weights learn, rests on how the daemon breaks the tie.
func learn() (learned, error) {
	twin, err := autotune.TwinForTarget("sm_100a")
	if err != nil {
		return learned{}, err
	}
	cands := []autotune.ScheduleCandidate{
		{Name: "base", Stages: 2, CTAGroup: 1, AnalyticalCostUS: 10},
		// a and b differ only in tile size, which the weights do not
		// price: after base they tie at 12us.
		{Name: "a", Stages: 3, CTAGroup: 1, TileN: 128, AnalyticalCostUS: 12},
		{Name: "b", Stages: 3, CTAGroup: 1, TileN: 256, AnalyticalCostUS: 12},
		{Name: "c", Stages: 3, CTAGroup: 2, Swizzle128B: true, AnalyticalCostUS: 12},
		{Name: "d", Stages: 3, CTAGroup: 1, UseSparse2to4: true, AnalyticalCostUS: 12},
	}
	dev := &synthetic{
		us: map[string]float64{"base": 30, "a": 21.25, "b": 22.5, "c": 19.75, "d": 20.125},
		stalls: map[string]autotune.StallHistogram{
			"base": mbarrier(0.60),
			"a":    {TotalSamples: 1000, MIOThrottle: 400},
			"b":    {TotalSamples: 1000, MathThrottle: 400},
			"c":    {TotalSamples: 1000, WaitTMEM: 100, MIOThrottle: 50},
			"d":    {TotalSamples: 1000, LongScoreboard: 100, MathThrottle: 50},
		},
		metrics: map[string]autotune.RangeMetrics{},
	}
	d, err := autotune.NewDaemon(autotune.DaemonConfig{Twin: twin, ShapeKey: "block", MaxTrials: 2, Builder: knobBuilder{twin}}, dev)
	if err != nil {
		return learned{}, err
	}
	var out learned
	for i := range 2 {
		res, err := d.Step(context.Background(), cands)
		if err != nil {
			return learned{}, fmt.Errorf("step %d: %w", i+1, err)
		}
		var s learnedStep
		for _, tr := range res.Trials {
			s.Trials = append(s.Trials, tr.Candidate.Name)
		}
		s.Weights = res.Weights
		out.Steps = append(out.Steps, s)
	}
	out.Model, err = json.Marshal(d.Model())
	if err != nil {
		return learned{}, err
	}
	return out, nil
}

// TestDaemonLearnsAcrossProcesses runs the same learning in separate
// processes and checks that each learns the same weights and online model,
// byte for byte. Go randomizes map iteration order per process and per
// loop, so a learning step that depends on it differs between processes
// even where one process repeats itself.
func TestDaemonLearnsAcrossProcesses(t *testing.T) {
	if os.Getenv(learnEnv) != "" {
		got, err := learn()
		if err != nil {
			t.Fatal(err)
		}
		js, err := json.Marshal(got)
		if err != nil {
			t.Fatal(err)
		}
		fmt.Printf("%s%s\n", learnMarker, js)
		return
	}

	want, err := learn()
	if err != nil {
		t.Fatal(err)
	}
	// The tie between a and b goes to the name that sorts first.
	wantSteps := []learnedStep{
		{Trials: []string{"base", "a"}, Weights: autotune.ScheduleWeights{PreferStages: 3, PreferCTAGroup: 2, PreferSwizzle128B: true}},
		{Trials: []string{"c", "b"}, Weights: autotune.ScheduleWeights{PreferStages: 3, PreferCTAGroup: 2, PreferSwizzle128B: true, PreferSparse2to4: true}},
	}
	if !slices.EqualFunc(want.Steps, wantSteps, func(a, b learnedStep) bool {
		return slices.Equal(a.Trials, b.Trials) && a.Weights == b.Weights
	}) {
		t.Fatalf("in process: learned %+v, want %+v", want.Steps, wantSteps)
	}
	wantJS, err := json.Marshal(want)
	if err != nil {
		t.Fatal(err)
	}

	const procs = 9
	for i := range procs {
		cmd := exec.Command(os.Args[0], "-test.run=^TestDaemonLearnsAcrossProcesses$", "-test.count=1")
		cmd.Env = append(os.Environ(), learnEnv+"=1")
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("process %d: %v\n%s", i, err, out)
		}
		_, line, ok := bytes.Cut(out, []byte(learnMarker))
		if !ok {
			t.Fatalf("process %d: no %q line in output:\n%s", i, learnMarker, out)
		}
		line, _, _ = bytes.Cut(line, []byte("\n"))
		if !bytes.Equal(line, wantJS) {
			t.Errorf("process %d learned\n\t%s\nwant\n\t%s", i, line, wantJS)
		}
	}
}
