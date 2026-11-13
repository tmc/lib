package iteration

import (
	"regexp"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

// TestSetAside checks that an iteration overlapping an interval set aside
// is measured and not steady. Iteration 2 of five lacks its matmul, as an
// iteration whose sampled launches were dropped does.
func TestSetAside(t *testing.T) {
	marker := regexp.MustCompile(`^mlx::core::cu::gather<float, int, 1, 2`)
	records := steps(6)
	var kept []timeline.Activity
	for _, a := range records.Activities {
		if a.Name == "matmul" && a.Start == 220 {
			continue
		}
		kept = append(kept, a)
	}
	records.Activities = kept

	// The control: read whole, iteration 2 launched fewer kernels and the
	// launch gate fails.
	c, err := Analyze(records, Options{Marker: marker})
	if err != nil {
		t.Fatal(err)
	}
	if c.Gate.Pass || c.SetAsideIterations != 0 || c.Steady.Iterations != 5 {
		t.Errorf("nothing set aside: gate pass %v, %d set aside, %d steady; want a failed gate, 0, 5", c.Gate.Pass, c.SetAsideIterations, c.Steady.Iterations)
	}

	r, err := Analyze(records, Options{Marker: marker, SetAside: []timeline.Span{{Start: 215, End: 265}}})
	if err != nil {
		t.Fatal(err)
	}
	if !r.Gate.Pass {
		t.Errorf("gate failed: %v", r.Gate.Failures)
	}
	if r.SetAsideIterations != 1 || r.Steady.Iterations != 4 || r.Steady.Launches != 8 {
		t.Errorf("%d set aside, %d steady with %d launches; want 1, 4, 8", r.SetAsideIterations, r.Steady.Iterations, r.Steady.Launches)
	}
	for _, it := range r.Iterations {
		if want := it.Index == 2; it.SetAside != want || it.Steady == want {
			t.Errorf("iteration %d: set aside %v, steady %v", it.Index, it.SetAside, it.Steady)
		}
	}

	// An interval that ends where an iteration begins is not in it.
	e, err := Analyze(records, Options{Marker: marker, SetAside: []timeline.Span{{Start: 210, End: 300}}})
	if err != nil {
		t.Fatal(err)
	}
	if e.SetAsideIterations != 1 || !e.Iterations[3].Steady {
		t.Errorf("interval ending at iteration 3's start: %d set aside, iteration 3 steady %v; want 1, true", e.SetAsideIterations, e.Iterations[3].Steady)
	}

	// A warm-up iteration is not counted as set aside, and with every
	// later iteration set aside there is nothing to report.
	a, err := Analyze(records, Options{Marker: marker, Skip: 1, SetAside: []timeline.Span{{Start: 50, End: 450}}})
	if err != nil {
		t.Fatal(err)
	}
	if a.SetAsideIterations != 4 || a.Iterations[0].SetAside || a.Gate.Pass || !strings.Contains(strings.Join(a.Gate.Failures, ";"), "none is steady") {
		t.Errorf("all set aside: %d set aside, warm-up set aside %v, gate %+v", a.SetAsideIterations, a.Iterations[0].SetAside, a.Gate)
	}
}
