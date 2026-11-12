package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/cudacapture"
)

// caseJournal builds the journal of a capture one record at a time. Times
// are device nanoseconds.
type caseJournal struct {
	b      *journalBuilder
	corr   uint32
	marker int
}

func newCaseJournal() *caseJournal { return &caseJournal{b: newJournalBuilder()} }

// kernel appends one eager kernel launch.
func (j *caseJournal) kernel(name string, start, dur int64) {
	j.corr++
	j.b.append(wire.KindActivity, map[string]any{
		"kind": "activity", "subtype": "kernel", "valid": true, "name": name,
		"start": start, "end": start + dur, "correlation": j.corr,
	})
}

// node appends a kernel that ran as a node of the replay of graph that the
// graph launch with correlation id corr made.
func (j *caseJournal) node(name string, graph, corr uint32, start, dur int64) {
	j.b.append(wire.KindActivity, map[string]any{
		"kind": "activity", "subtype": "kernel", "valid": true, "name": name,
		"start": start, "end": start + dur, "correlation": corr, "graph_id": graph,
	})
}

// nvtx appends the two markers of an NVTX range.
func (j *caseJournal) nvtx(name string, start, end int64) {
	j.marker++
	for _, m := range []struct {
		name  string
		flags int
		at    int64
	}{{name, 2, start}, {"", 4, end}} {
		j.b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "marker", "valid": true, "name": m.name,
			"marker_id": j.marker, "marker_flags": m.flags, "process_id": 1, "thread_id": 1, "start": m.at, "end": m.at,
		})
	}
}

func (j *caseJournal) capture(status map[string]any) *cudacapture.Capture {
	return testCapture(map[string][]byte{"capture.journal": j.b.finalize()}, status)
}

const us = 1000 // nanoseconds

// TestCaseWindowSum is regression case A4: a capture with a warmup window
// and a decode window, three kernels in each. Measured over the decode
// window, each kernel's launches and summed time are exactly the decode
// records', and the kernel total is their sum; measured over the whole
// capture, the warmup's slower launches are in every figure.
func TestCaseWindowSum(t *testing.T) {
	kernels := []struct {
		name           string
		warmup, decode int64 // ns per launch
	}{{"attention", 900, 100}, {"gemv", 700, 250}, {"k2", 500, 30}}
	j := newCaseJournal()
	at := int64(1000)
	launch := func(n int, dur func(i int) int64) (start, end int64) {
		start = at
		for i := range n {
			for k, kern := range kernels {
				_ = kern
				d := dur(k)
				j.kernel(kernels[k].name, at, d)
				at += d + 10
			}
			_ = i
		}
		return start, at
	}
	ws, we := launch(10, func(k int) int64 { return kernels[k].warmup })
	j.nvtx("warmup", ws-5, we)
	at += 1000
	ds, de := launch(100, func(k int) int64 { return kernels[k].decode })
	j.nvtx("decode", ds-5, de)
	cap := j.capture(completeStatus())

	all := regexp.MustCompile("")
	decode, err := kernelReport(cap, all, windowOpts("decode"), kernelOptions{})
	if err != nil {
		t.Fatal(err)
	}
	var total int64
	if len(decode.Kernels) != len(kernels) {
		t.Fatalf("%d kernels in the decode window, want %d", len(decode.Kernels), len(kernels))
	}
	for _, kern := range kernels {
		got := kernelNamed(t, decode, kern.name)
		if got.Launches != 100 || got.SummedNanos != 100*kern.decode || got.ExclusiveNanos != 100*kern.decode {
			t.Errorf("decode %s: %d launches, summed %d, exclusive %d; want 100, %d, %d", kern.name, got.Launches, got.SummedNanos, got.ExclusiveNanos, 100*kern.decode, 100*kern.decode)
		}
		if got.MaxNanos != kern.decode {
			t.Errorf("decode %s: max %d, want %d: a warmup launch is in the window", kern.name, got.MaxNanos, kern.decode)
		}
		total += 100 * kern.decode
	}
	if decode.Side.KernelNanos != total || decode.Side.KernelCount != 300 {
		t.Errorf("decode total = %d ns over %d launches, want %d over 300", decode.Side.KernelNanos, decode.Side.KernelCount, total)
	}
	warmup, err := kernelReport(cap, all, windowOpts("warmup"), kernelOptions{})
	if err != nil {
		t.Fatal(err)
	}
	whole, err := kernelReport(cap, all, compareOptions{phase: -1, allowUnresolved: true}, kernelOptions{})
	if err != nil {
		t.Fatal(err)
	}
	for _, kern := range kernels {
		w, a := kernelNamed(t, warmup, kern.name), kernelNamed(t, whole, kern.name)
		if w.Launches != 10 || w.SummedNanos != 10*kern.warmup {
			t.Errorf("warmup %s: %d launches, summed %d; want 10, %d", kern.name, w.Launches, w.SummedNanos, 10*kern.warmup)
		}
		if a.Launches != 110 || a.SummedNanos != 10*kern.warmup+100*kern.decode || a.MaxNanos != kern.warmup {
			t.Errorf("whole %s: %d launches, summed %d, max %d; want 110, %d, %d", kern.name, a.Launches, a.SummedNanos, a.MaxNanos, 10*kern.warmup+100*kern.decode, kern.warmup)
		}
	}
}

func kernelNamed(t *testing.T, r *KernelReport, name string) KernelStat {
	t.Helper()
	for _, k := range r.Kernels {
		if k.Kernel == name {
			return k
		}
	}
	t.Fatalf("no kernel %s in the report", name)
	return KernelStat{}
}

// TestUsageNamesTagFocus is the documentation half of case A4: the pprof
// label flags are in the help, with an anchored example and the reason a
// bare number matches nothing.
func TestUsageNamesTagFocus(t *testing.T) {
	for _, want := range []string{"-tags ", "-tagfocus=graph_id=^17$", "a bare number is read as a range", "cudaprof kernels -window NAME"} {
		if !strings.Contains(usage, want) {
			t.Errorf("usage does not contain %q", want)
		}
	}
}

// launchStatsCapture is the capture of regression case A5: k1 launched
// seven times for 10 to 70 us, the first four as the single node of four
// replays of graph 9; k2 three times for 5 us; k3 once for 1000 us.
func launchStatsCapture() *cudacapture.Capture {
	j := newCaseJournal()
	at := int64(1000 * us)
	for i := range int64(7) {
		d := (i + 1) * 10 * us
		if i < 4 {
			j.node("k1", 9, uint32(100+i), at, d)
		} else {
			j.kernel("k1", at, d)
		}
		at += d + us
	}
	for range 3 {
		j.kernel("k2", at, 5*us)
		at += 6 * us
	}
	j.kernel("k3", at, 1000*us)
	return j.capture(completeStatus())
}

// TestCaseLaunchStatistics is regression case A5.
func TestCaseLaunchStatistics(t *testing.T) {
	cap := launchStatsCapture()
	opts := compareOptions{phase: -1, allowUnresolved: true}
	want := []struct {
		kernel                         string
		launches                       int
		summed, mean, median, min, max int64
		whole                          bool
	}{
		{"k3", 1, 1000 * us, 1000 * us, 1000 * us, 1000 * us, 1000 * us, false},
		{"k1", 7, 280 * us, 40 * us, 40 * us, 10 * us, 70 * us, false},
		{"k2", 3, 15 * us, 5 * us, 5 * us, 5 * us, 5 * us, false},
	}
	for _, perStep := range []string{"", "4", "replays:9", "replays"} {
		t.Run("per-step "+perStep, func(t *testing.T) {
			r, err := kernelReport(cap, regexp.MustCompile(""), opts, kernelOptions{perStep: perStep})
			if err != nil {
				t.Fatal(err)
			}
			if len(r.Kernels) != len(want) {
				t.Fatalf("%d kernels, want %d", len(r.Kernels), len(want))
			}
			for i, w := range want {
				k := r.Kernels[i]
				if k.Kernel != w.kernel || k.Launches != w.launches || k.SummedNanos != w.summed || k.MeanNanos != w.mean ||
					k.MedianNanos != w.median || k.MinNanos != w.min || k.MaxNanos != w.max {
					t.Errorf("row %d = %s: %d launches, summed %d, mean %d, median %d, min %d, max %d; want %+v", i, k.Kernel, k.Launches, k.SummedNanos, k.MeanNanos, k.MedianNanos, k.MinNanos, k.MaxNanos, w)
				}
				if perStep == "" {
					if k.PerStep != nil {
						t.Errorf("%s: per-step figures without -per-step", k.Kernel)
					}
					continue
				}
				p := k.PerStep
				if p == nil || p.Steps != 4 || p.SumNanos != float64(w.summed)/4 || p.Launches != float64(w.launches)/4 || p.Whole != w.whole {
					t.Errorf("%s per step = %+v, want summed %d / 4 and launches %d / 4", k.Kernel, p, w.summed, w.launches)
				}
			}
			if perStep != "" && (r.Steps == nil || r.Steps.Steps != 4) {
				t.Errorf("steps = %+v, want 4", r.Steps)
			}
		})
	}
	// A graph the window never replayed is not a step count of zero.
	if _, err := kernelReport(cap, regexp.MustCompile(""), opts, kernelOptions{perStep: "replays:8"}); err == nil || !strings.Contains(err.Error(), "no such step") {
		t.Errorf("replays:8: error %v, want one saying the window holds no such step", err)
	}
}

// writeCaseCapture writes cap to dir/name and returns the path.
func writeCaseCapture(t *testing.T, dir, name string, cap *cudacapture.Capture) string {
	t.Helper()
	path := filepath.Join(dir, name)
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := cudacapture.Write(f, cap); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	return path
}

// launches is n launches of one kernel, each dur ns long.
type launches struct {
	kernel string
	n      int
	dur    int64
}

// serialCapture launches each group in turn, 1 us apart, in a profiler
// range that holds them all.
func serialCapture(groups ...launches) *cudacapture.Capture {
	j := newCaseJournal()
	at := int64(1000 * us)
	for _, g := range groups {
		for range g.n {
			j.kernel(g.kernel, at, g.dur)
			at += g.dur + us
		}
	}
	return j.capture(phaseStatus(999*us, uint64(at)))
}

// TestCaseCompareRatio is regression case A6. The base runs k1 100 times
// for 10 us, k2 10 times for 50 us and k3 5 times for 20 us. The target
// runs k1 for 9 us, runs k2 under the name k2b, drops k3 and adds k4; a
// second target also runs k1 120 times.
func TestCaseCompareRatio(t *testing.T) {
	dir := t.TempDir()
	base := writeCaseCapture(t, dir, "base.pprof", serialCapture(launches{"k1", 100, 10 * us}, launches{"k2", 10, 50 * us}, launches{"k3", 5, 20 * us}))
	target := writeCaseCapture(t, dir, "target.pprof", serialCapture(launches{"k1", 100, 9 * us}, launches{"k2b", 10, 50 * us}, launches{"k4", 5, 4 * us}))
	more := writeCaseCapture(t, dir, "target-more.pprof", serialCapture(launches{"k1", 120, 9 * us}, launches{"k2b", 10, 50 * us}, launches{"k4", 5, 4 * us}))
	rules := filepath.Join(dir, "ops.txt")
	if err := os.WriteFile(rules, []byte("^k2b?$ k2\n^(k1|k3|k4)$ \\1\n"), 0o666); err != nil {
		t.Fatal(err)
	}

	compare := func(t *testing.T, args ...string) *Comparison {
		t.Helper()
		var out bytes.Buffer
		if err := runCompareCommand(append([]string{"-json"}, args...), &out); err != nil {
			t.Fatal(err)
		}
		var c Comparison
		if err := json.Unmarshal(out.Bytes(), &c); err != nil {
			t.Fatal(err)
		}
		return &c
	}
	op := func(t *testing.T, c *Comparison, name string) CompareOp {
		t.Helper()
		for _, o := range c.Ops {
			if o.Op == name {
				return o
			}
		}
		t.Fatalf("no op %s", name)
		return CompareOp{}
	}
	ratio := func(r *float64) float64 {
		if r == nil {
			return -1
		}
		return *r
	}

	t.Run("per launch", func(t *testing.T) {
		c := compare(t, base, target)
		k1 := op(t, c, "k1")
		if k1.BaseLaunches != 100 || k1.TargetLaunches != 100 || k1.BaseMeanNanos != 10*us || k1.TargetMeanNanos != 9*us ||
			k1.DeltaMeanNanos != -us || ratio(k1.MeanRatio) != 0.9 || ratio(k1.MedianRatio) != 0.9 || k1.Presence != "both" {
			t.Errorf("k1 = %d/%d launches, mean %d/%d (%+d), ratios %v %v, %s; want 100/100, 10000/9000 (-1000), 0.9, 0.9, both",
				k1.BaseLaunches, k1.TargetLaunches, k1.BaseMeanNanos, k1.TargetMeanNanos, k1.DeltaMeanNanos, ratio(k1.MeanRatio), ratio(k1.MedianRatio), k1.Presence)
		}
		if k1.DeltaFromCountNanos != 0 || k1.DeltaFromPerLaunchNanos != -100*us {
			t.Errorf("k1 delta split = %d from count, %d per launch; want 0, %d", k1.DeltaFromCountNanos, k1.DeltaFromPerLaunchNanos, -100*us)
		}
		for name, want := range map[string]string{"k2": "base_only", "k2b": "target_only", "k3": "base_only", "k4": "target_only"} {
			o := op(t, c, name)
			if o.Presence != want || o.MeanRatio != nil || o.MedianRatio != nil {
				t.Errorf("%s: presence %s, ratios %v %v; want %s and no ratio", name, o.Presence, o.MeanRatio, o.MedianRatio, want)
			}
		}
		if k4 := op(t, c, "k4"); k4.TargetLaunches != 5 || k4.TargetMeanNanos != 4*us || k4.BaseLaunches != 0 {
			t.Errorf("k4 = %d/%d launches, target mean %d; want 0/5, 4000", k4.BaseLaunches, k4.TargetLaunches, k4.TargetMeanNanos)
		}
		if k1.BasePerStep != nil || k1.PerStepRatio != nil {
			t.Error("per-step figures without -per-step")
		}
	})

	t.Run("launch count change", func(t *testing.T) {
		// 20 more launches at the base's 10 us are +200 us from count; the
		// other -120 us is 120 launches each 1 us faster. The ratio of time
		// per launch does not move.
		k1 := op(t, compare(t, base, more), "k1")
		if k1.BaseLaunches != 100 || k1.TargetLaunches != 120 || ratio(k1.MeanRatio) != 0.9 {
			t.Errorf("k1 = %d/%d launches, ratio %v; want 100/120, 0.9", k1.BaseLaunches, k1.TargetLaunches, ratio(k1.MeanRatio))
		}
		if k1.DeltaFromCountNanos != 200*us || k1.DeltaFromPerLaunchNanos != -120*us || k1.DeltaExclusiveNanos != 80*us {
			t.Errorf("k1 delta = %d: %d from count, %d per launch; want %d: %d, %d", k1.DeltaExclusiveNanos, k1.DeltaFromCountNanos, k1.DeltaFromPerLaunchNanos, 80*us, 200*us, -120*us)
		}
	})

	t.Run("per step", func(t *testing.T) {
		c := compare(t, "-per-step", "10", base, more)
		k1 := op(t, c, "k1")
		b, tg := k1.BasePerStep, k1.TargetPerStep
		if b == nil || tg == nil || b.SumNanos != 100*us || tg.SumNanos != 108*us || b.Launches != 10 || tg.Launches != 12 || ratio(k1.PerStepRatio) != 1.08 {
			t.Errorf("k1 per step = %+v, %+v, ratio %v; want 100000 and 108000 ns, 10 and 12 launches, 1.08", b, tg, ratio(k1.PerStepRatio))
		}
		k3 := op(t, c, "k3")
		if k3.BasePerStep == nil || k3.BasePerStep.SumNanos != 10*us || k3.BasePerStep.Whole || k3.TargetPerStep.SumNanos != 0 || k3.PerStepRatio != nil {
			t.Errorf("k3 per step = %+v, %+v, ratio %v; want 10000 ns not whole, 0, none", k3.BasePerStep, k3.TargetPerStep, k3.PerStepRatio)
		}
		if c.Base.Steps == nil || c.Base.Steps.Steps != 10 || c.Target.Steps.Steps != 10 {
			t.Errorf("steps = %+v, %+v; want 10 each", c.Base.Steps, c.Target.Steps)
		}
	})

	t.Run("per step, counted", func(t *testing.T) {
		// Each capture counts its own steps: k1 runs once a step, 100
		// steps in the base and 120 in the target. Per step the target
		// then costs 9 us to the base's 10, where the totals rose.
		c := compare(t, "-per-step", "kernel:^k1$", base, more)
		if c.Base.Steps == nil || c.Base.Steps.Steps != 100 || c.Target.Steps == nil || c.Target.Steps.Steps != 120 {
			t.Fatalf("steps = %+v, %+v; want 100 and 120", c.Base.Steps, c.Target.Steps)
		}
		k1 := op(t, c, "k1")
		b, tg := k1.BasePerStep, k1.TargetPerStep
		if b.SumNanos != 10*us || tg.SumNanos != 9*us || b.Launches != 1 || tg.Launches != 1 || !b.Whole || !tg.Whole || ratio(k1.PerStepRatio) != 0.9 {
			t.Errorf("k1 per step = %+v, %+v, ratio %v; want 10000 and 9000 ns, 1 launch each, 0.9", b, tg, ratio(k1.PerStepRatio))
		}
		if !strings.Contains(strings.Join(c.Notes, "\n"), "base holds 100 steps and target 120") {
			t.Errorf("no note that the step counts differ: %q", c.Notes)
		}
	})

	t.Run("rename rule", func(t *testing.T) {
		k2 := op(t, compare(t, "-ops", rules, base, target), "k2")
		if k2.Presence != "both" || ratio(k2.MeanRatio) != 1 || k2.BaseLaunches != 10 || k2.TargetLaunches != 10 {
			t.Errorf("k2 under a rule joining k2b = %s, ratio %v, %d/%d launches; want both, 1, 10/10", k2.Presence, ratio(k2.MeanRatio), k2.BaseLaunches, k2.TargetLaunches)
		}
	})

	t.Run("golden", func(t *testing.T) {
		for _, tt := range []struct {
			golden string
			args   []string
		}{
			{"compare-ratio.txt", []string{base, target}},
			{"compare-ratio-per-step.txt", []string{"-per-step", "10", base, more}},
		} {
			var first, second bytes.Buffer
			if err := runCompareCommand(tt.args, &first); err != nil {
				t.Fatal(err)
			}
			if err := runCompareCommand(tt.args, &second); err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(first.Bytes(), second.Bytes()) {
				t.Errorf("%s: two runs wrote different bytes", tt.golden)
			}
			got := bytes.ReplaceAll(first.Bytes(), []byte(dir), []byte("DIR"))
			checkGolden(t, filepath.Join("testdata", "kernels", tt.golden), got)
		}
	})
}

// TestCaseReplayOverlap is regression case B1 through the command: one
// replay of three nodes at [0,10), [8,20) and [20,25) us has a kernel sum
// of 27 us over a device span of 25 us, the 2 us being overlap.
func TestCaseReplayOverlap(t *testing.T) {
	j := newCaseJournal()
	const base = 1000 * us
	j.node("k0", 3, 7, base, 10*us)
	j.node("k1", 3, 7, base+8*us, 12*us)
	j.node("k2", 3, 7, base+20*us, 5*us)
	r, err := kernelReport(j.capture(completeStatus()), regexp.MustCompile(""), compareOptions{phase: -1, allowUnresolved: true}, kernelOptions{perStep: "replays:3"})
	if err != nil {
		t.Fatal(err)
	}
	if len(r.Graphs) != 1 {
		t.Fatalf("%d graphs, want 1", len(r.Graphs))
	}
	g := r.Graphs[0]
	if g.GraphID != 3 || g.Replays != 1 || g.Nodes != 3 || g.KernelSumNanos != 27*us || g.SpanSumNanos != 25*us || g.KernelBusyNanos != 25*us || g.KernelOverlapNanos != 2*us || g.IdleNanos != 0 {
		t.Errorf("graph = %+v; want sum 27000, span 25000, busy 25000, overlap 2000, idle 0", g)
	}
	// The exclusive partition charges the overlap once: it sums to the span.
	if r.Side.KernelNanos != 25*us {
		t.Errorf("exclusive kernel time = %d, want %d", r.Side.KernelNanos, 25*us)
	}
	var text bytes.Buffer
	if err := r.write(&text); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"overlap", "kernel sum = span + overlap - idle", "27000", "25000", "2000"} {
		if !strings.Contains(text.String(), want) {
			t.Errorf("report does not contain %q:\n%s", want, text.String())
		}
	}
}

// TestCaseCoverageLine is regression case B2: the device is busy 60 us of a
// 100 us span; of the 40 us idle, a host API call is in flight for 30 and
// none for 10.
func TestCaseCoverageLine(t *testing.T) {
	build := func(api bool, dropped int) *cudacapture.Capture {
		j := newCaseJournal()
		const base = 1000 * us
		// Records are journaled as they complete, not in start order.
		j.kernel("k1", base+30*us, 20*us) // [30,50)
		j.kernel("k0", base, 20*us)       // [0,20)
		j.kernel("k2", base+80*us, 20*us) // [80,100)
		if api {
			// In flight over [45,80): 5 us of it under k1, 30 us idle.
			j.b.api(base+45*us, base+80*us, 99)
			// One that began before the first record and one after the
			// last cover no idle between launches.
			j.b.api(base-50*us, base+5*us, 98)
			j.b.api(base+100*us, base+400*us, 97)
		}
		status := completeStatus()
		status["dropped_records"] = dropped
		return j.capture(status)
	}
	tests := []struct {
		name    string
		api     bool
		dropped int
		want    *recordSpan
		has     []string
		lacks   []string
	}{
		{"attributed", true, 0,
			&recordSpan{Span: 100 * time.Microsecond, Busy: 60 * time.Microsecond, IdleHostAPI: 30 * time.Microsecond, IdleNoHost: 10 * time.Microsecond, APICalls: 3},
			[]string{"busy 60µs of their 100µs span", "idle between launches 30µs (host API in flight), 10µs with no host activity"}, []string{"dropped"}},
		// A capture that dropped records has gaps that may hold a dropped
		// launch, so its idle is not split.
		{"dropped", true, 5, nil,
			[]string{"5 records dropped", "idle between launches is not measured"}, []string{"host API in flight", "busy 60µs"}},
		{"no host records", false, 0,
			&recordSpan{Span: 100 * time.Microsecond, Busy: 60 * time.Microsecond, IdleNoHost: 40 * time.Microsecond},
			[]string{"idle between launches 40µs (no host API call was recorded, so the idle is not attributed)"}, []string{"host API in flight", "no host activity"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := captureCoverage(build(tt.api, tt.dropped))
			switch r := c.Records; {
			case (r == nil) != (tt.want == nil), r != nil && *r != *tt.want:
				t.Fatalf("record span = %+v, want %+v", r, tt.want)
			case r != nil && r.Span != r.Busy+r.IdleHostAPI+r.IdleNoHost:
				t.Errorf("span %v != busy %v + idle %v + %v", r.Span, r.Busy, r.IdleHostAPI, r.IdleNoHost)
			}
			if c.Dropped != uint64(tt.dropped) || !c.DroppedKnown {
				t.Errorf("dropped = %d (known %v), want %d", c.Dropped, c.DroppedKnown, tt.dropped)
			}
			line := c.String()
			for _, s := range tt.has {
				if !strings.Contains(line, s) {
					t.Errorf("coverage line lacks %q:\n%s", s, line)
				}
			}
			for _, s := range tt.lacks {
				if strings.Contains(line, s) {
					t.Errorf("coverage line contains %q:\n%s", s, line)
				}
			}
		})
	}
}

// cubinHeader is the ELF header of a CUDA module image built for sm, in the
// CUDA 13 layout.
func cubinHeader(sm uint32) []byte {
	h := make([]byte, 64)
	copy(h, "\x7fELF")
	h[4], h[5], h[6], h[7], h[8] = 2, 1, 1, 0x41, 8 // 64-bit, little-endian, CUDA OS ABI, ABI version 8
	binary.LittleEndian.PutUint16(h[18:], 190)      // EM_CUDA
	binary.LittleEndian.PutUint32(h[48:], sm<<8)
	return h
}

// TestResolveArch checks where the architecture of a capture comes from:
// its provenance, else the module images it holds, else -arch, and never a
// flag that contradicts what the capture records.
func TestResolveArch(t *testing.T) {
	module := func(file string) cudacapture.Module {
		return cudacapture.Module{ID: file, Code: cudacapture.CodeFiles{CUBIN: file}}
	}
	prov := []byte(`{"compute_capability":"12.1"}`)
	tests := []struct {
		name        string
		files       map[string][]byte
		modules     []cudacapture.Module
		flag        string
		arch, basis string
		wantErr     string
	}{
		{name: "nothing"},
		{name: "provenance", files: map[string][]byte{"capture-provenance.json": prov}, arch: "sm_121", basis: "capture provenance"},
		{name: "images", files: map[string][]byte{"a.cubin": cubinHeader(121), "b.cubin": cubinHeader(121)}, modules: []cudacapture.Module{module("a.cubin"), module("b.cubin")}, arch: "sm_121", basis: "module images"},
		{name: "images disagree", files: map[string][]byte{"a.cubin": cubinHeader(121), "b.cubin": cubinHeader(120)}, modules: []cudacapture.Module{module("a.cubin"), module("b.cubin")}},
		{name: "image that records none", files: map[string][]byte{"a.cubin": cubinHeader(0), "b.cubin": []byte("not an image")}, modules: []cudacapture.Module{module("a.cubin"), module("b.cubin")}},
		{name: "provenance over images", files: map[string][]byte{"capture-provenance.json": prov, "a.cubin": cubinHeader(120)}, modules: []cudacapture.Module{module("a.cubin")}, arch: "sm_121", basis: "capture provenance"},
		{name: "flag", flag: "gb10", arch: "sm_121", basis: "-arch"},
		{name: "flag agrees", files: map[string][]byte{"capture-provenance.json": prov}, flag: "sm_121a", arch: "sm_121", basis: "-arch"},
		{name: "flag contradicts provenance", files: map[string][]byte{"capture-provenance.json": prov}, flag: "sm_100", wantErr: "capture provenance say sm_121"},
		{name: "flag contradicts images", files: map[string][]byte{"a.cubin": cubinHeader(121)}, modules: []cudacapture.Module{module("a.cubin")}, flag: "sm_100", wantErr: "module images say sm_121"},
		{name: "unknown flag", flag: "sm_999", wantErr: "sm_999"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			arch, basis, err := resolveArch(&cudacapture.Capture{Files: tt.files, Modules: tt.modules}, tt.flag)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("error = %v, want one containing %q", err, tt.wantErr)
				}
				return
			}
			if err != nil || arch != tt.arch || basis != tt.basis {
				t.Errorf("resolveArch = %q, %q, %v; want %q, %q", arch, basis, err, tt.arch, tt.basis)
			}
		})
	}
}

// TestCaseLedger is regression case B4: the ledger names the capture, the
// cudaprof and agent that made it and each kernel's cost, and two runs
// write the same bytes.
func TestCaseLedger(t *testing.T) {
	status := completeStatus()
	status["capability"] = map[string]any{"kind": "capability", "agent_revision": "a1b2c3", "producer": map[string]any{"revision": "d4e5f6"}}
	j := newCaseJournal()
	at := int64(1000 * us)
	for _, g := range []launches{{"k1", 4, 10 * us}, {"k2", 2, 30 * us}} {
		for range g.n {
			j.kernel(g.kernel, at, g.dur)
			at += g.dur + 10*us
		}
	}
	path := writeCaseCapture(t, t.TempDir(), "ledger.pprof", j.capture(status))
	sum, err := fileSHA256(path)
	if err != nil {
		t.Fatal(err)
	}
	var first, second bytes.Buffer
	if err := runKernelsCommand([]string{"-ledger", "-per-step", "2", path}, &first); err != nil {
		t.Fatal(err)
	}
	if err := runKernelsCommand([]string{"-ledger", "-per-step", "2", path}, &second); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(first.Bytes(), second.Bytes()) {
		t.Error("two runs wrote different ledgers")
	}
	// Six launches: busy 100 us of the 150 us from the first start to the
	// last end.
	made := "capture_sha256=" + sum + " cudaprof_revision=d4e5f6 agent_revision=a1b2c3"
	want := []string{
		"cudaprof-ledger-capture window=capture_span window_ns=150000 busy_ns=100000 coverage=0.6667 kernel_exclusive_ns=100000 kernel_launches=6 unresolved_ns=0 " + made + " report_revision=" + currentBuild().Revision,
		"cudaprof-ledger window=capture_span launches=2 sum_ns=60000 exclusive_ns=60000 mean_ns=30000 median_ns=30000 min_ns=30000 max_ns=30000 steps=2 launches_per_step=1 ns_per_step=30000.0 regs=unknown smem_static=unknown smem_dynamic=unknown threads=unknown blocks_per_sm=unknown code_bytes=unknown const_bytes=unknown reuse_median_bytes=0 reuse_max_bytes=0 " + made + " module_sha256=unknown source_sha256=unknown kernel=\"k2\"",
		"cudaprof-ledger window=capture_span launches=4 sum_ns=40000 exclusive_ns=40000 mean_ns=10000 median_ns=10000 min_ns=10000 max_ns=10000 steps=2 launches_per_step=2 ns_per_step=20000.0 regs=unknown smem_static=unknown smem_dynamic=unknown threads=unknown blocks_per_sm=unknown code_bytes=unknown const_bytes=unknown reuse_median_bytes=0 reuse_max_bytes=0 " + made + " module_sha256=unknown source_sha256=unknown kernel=\"k1\"",
	}
	got := strings.Split(strings.TrimRight(first.String(), "\n"), "\n")
	if len(got) != len(want) {
		t.Fatalf("%d ledger lines, want %d:\n%s", len(got), len(want), first.String())
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("line %d:\n got %s\nwant %s", i, got[i], want[i])
		}
	}
}
