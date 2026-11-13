package main

import (
	"bytes"
	"encoding/json"
	"regexp"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

// sampledCapture is a run of k0 and k1 in which the launch of k2 at
// 1040 us was sampled for hardware counters. The profiler ran its own
// kernel under k2's correlation id at 1900 us, and the next launch came
// 8 ms after the sample. The interval set aside runs from the start of the
// launch before k2, 1020 us, to the end of the launch after it, 9050 us.
//
//	k0   1000-1010       kept
//	k1   1020-1030       the launch before
//	k2   1040-1055       sampled
//	sampler_wait 1900-1981  the profiler's kernel, k2's correlation id
//	k1   9040-9050       the launch after
//	k0   9060-9070       kept
//	k1   9080-9090       kept
//
// metrics is the status's "metrics" object, or nil for none.
func sampledCapture(metrics map[string]any) *cudaprof.Capture {
	j := newCaseJournal()
	launch := func(name string, corr int, start, dur int64) {
		j.b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": name,
			"start": start * us, "end": (start + dur) * us, "correlation": corr,
		})
	}
	launch("k0", 1, 1000, 10)
	launch("k1", 2, 1020, 10)
	launch("k2", 3, 1040, 15)
	launch("sampler_wait", 3, 1900, 81)
	launch("k1", 4, 9040, 10)
	launch("k0", 5, 9060, 10)
	launch("k1", 6, 9080, 10)
	status := completeStatus()
	if metrics != nil {
		status["metrics"] = metrics
	}
	return j.capture(status)
}

// sampledMetrics is the status of sampledCapture as capture writes it.
func sampledMetrics() map[string]any {
	return map[string]any{
		"sampled": 1, "sets": 1, "launches_seen": 6,
		"set_aside": map[string]any{
			"records": 4, "nanos": 116 * us, "sampled": 1, "profiler_records": 1,
			"windows": []map[string]any{{"process": 4242, "start": 1020 * us, "end": 9050 * us}},
		},
	}
}

// TestCaseSetAside checks that a report leaves out the records and the time
// a sampled capture set aside, and that the same journal read without the
// status counts all of it.
func TestCaseSetAside(t *testing.T) {
	dir := t.TempDir()
	sampled := writeCaseCapture(t, dir, "sampled.pprof", sampledCapture(sampledMetrics()))
	plain := writeCaseCapture(t, dir, "plain.pprof", sampledCapture(nil))

	launches := func(r *KernelReport) map[string]int {
		m := make(map[string]int)
		for _, k := range r.Kernels {
			m[k.Kernel] = k.Launches
		}
		return m
	}
	same := func(got, want map[string]int) bool {
		if len(got) != len(want) {
			return false
		}
		for k, v := range want {
			if got[k] != v {
				return false
			}
		}
		return true
	}

	// The control: with no status the journal's seven records all count,
	// the profiler's kernel is a row, and the 8 ms is idle.
	c := kernelsJSON(t, plain)
	if want := map[string]int{"k0": 2, "k1": 3, "k2": 1, "sampler_wait": 1}; !same(launches(c), want) {
		t.Errorf("unsampled status: launches %v, want %v", launches(c), want)
	}
	if s := c.Side; s.SetAside != nil || s.WindowNanos != 8090*us || s.BusyNanos != 146*us || s.IdleNanos != 7944*us {
		t.Errorf("unsampled status: set aside %+v, window %d, busy %d, idle %d; want none, 8090000, 146000, 7944000", s.SetAside, s.WindowNanos, s.BusyNanos, s.IdleNanos)
	}

	r := kernelsJSON(t, sampled)
	if want := map[string]int{"k0": 2, "k1": 1}; !same(launches(r), want) {
		t.Errorf("launches %v, want %v: the sampled launch, the profiler's kernel and the launch either side are set aside", launches(r), want)
	}
	s := r.Side
	if s.SetAside == nil {
		t.Fatal("no set_aside in the report")
	}
	if a := s.SetAside; a.Sampled != 1 || a.Records != 4 || a.KernelNanos != 116*us || a.Intervals != 1 || a.IntervalNanos != 8030*us || a.WindowNanos != 8030*us {
		t.Errorf("set aside = %+v; want 1 sampled, 4 records, 116000 ns of kernels, 1 interval of 8030000 ns, all in the window", *a)
	}
	// The span 1000-9090 us less the 8030 us set aside is 60 us: three
	// kernels of 10 us and three gaps of 10 us.
	if s.WindowNanos != 60*us || s.BusyNanos != 30*us || s.IdleNanos != 30*us || s.KernelCount != 3 {
		t.Errorf("window %d, busy %d, idle %d, %d kernels; want 60000, 30000, 30000, 3", s.WindowNanos, s.BusyNanos, s.IdleNanos, s.KernelCount)
	}

	var text bytes.Buffer
	if err := runKernelsCommand([]string{sampled}, &text); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"sampled 1 launch(es) for hardware counters", "4 device record(s) (116000 ns of kernel time) in 1 interval(s) spanning 8030000 ns"} {
		if !strings.Contains(text.String(), want) {
			t.Errorf("report lacks %q:\n%s", want, text.String())
		}
	}
	if strings.Contains(text.String(), "sampler_wait") || strings.Contains(text.String(), "MAY REMAIN") {
		t.Errorf("report names the profiler's kernel or warns of remaining samples:\n%s", text.String())
	}
}

// TestCaseSetAsideUnlocated checks that a capture which sampled launches
// and does not say where is refused, by kernels and by compare.
func TestCaseSetAsideUnlocated(t *testing.T) {
	dir := t.TempDir()
	plain := writeCaseCapture(t, dir, "plain.pprof", sampledCapture(nil))
	noRecords := sampledMetrics()
	noRecords["set_aside"].(map[string]any)["windows"] = nil
	for name, metrics := range map[string]map[string]any{
		"no set_aside": {"sampled": 1, "sets": 1, "launches_seen": 6},
		"no windows":   noRecords,
	} {
		t.Run(name, func(t *testing.T) {
			path := writeCaseCapture(t, dir, strings.ReplaceAll(name, " ", "-")+".pprof", sampledCapture(metrics))
			var out bytes.Buffer
			if err := runKernelsCommand([]string{path}, &out); err == nil || !strings.Contains(err.Error(), "set_aside") {
				t.Errorf("kernels: err = %v, want a refusal naming set_aside", err)
			}
			for _, args := range [][]string{{path, plain}, {plain, path}} {
				if err := runCompareCommand(args, &out); err == nil || !strings.Contains(err.Error(), "set_aside") {
					t.Errorf("compare %v: err = %v, want a refusal naming set_aside", args, err)
				}
			}
		})
	}
}

func TestCaseSetAsideEmptyPhase(t *testing.T) {
	records := []rec{{subtype: "kernel", name: "sampled", start: 1050 * us, end: 1060 * us},
		{subtype: "kernel", name: "kept", start: 9060 * us, end: 9070 * us}}
	for _, tc := range []struct {
		name       string
		start, end uint64
		wantHint   bool
	}{
		{"counter sampling removed work", 1040 * us, 1070 * us, true},
		{"no work within set-aside range", 2000 * us, 3000 * us, false},
		{"removed launch straddles window", 1055 * us, 1070 * us, false},
		{"no work outside set-aside range", 9100 * us, 9200 * us, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			status := phaseStatus(tc.start, tc.end)
			status["metrics"] = sampledMetrics()
			path := writeCaseCapture(t, t.TempDir(), "empty.pprof", compareCapture(records, status))
			var out bytes.Buffer
			for _, warmup := range [][]string{nil, {"-warmup-ms", "0.01"}} {
				err := runKernelsCommand(append(warmup, path), &out)
				if err == nil || strings.Contains(err.Error(), "--metrics=off") != tc.wantHint {
					t.Fatalf("kernels %v: err = %v, want counter hint %t", warmup, err, tc.wantHint)
				}
			}
		})
	}
}

// TestCaseSetAsideRemaining checks the warning for a capture whose sampled
// launches were not all found.
func TestCaseSetAsideRemaining(t *testing.T) {
	for name, edit := range map[string]func(map[string]any){
		"unmatched":  func(a map[string]any) { a["unmatched"] = 2 },
		"incomplete": func(a map[string]any) { a["incomplete"] = true },
	} {
		t.Run(name, func(t *testing.T) {
			m := sampledMetrics()
			edit(m["set_aside"].(map[string]any))
			var text bytes.Buffer
			if err := runKernelsCommand([]string{writeCaseCapture(t, t.TempDir(), "c.pprof", sampledCapture(m))}, &text); err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(text.String(), "SAMPLED LAUNCHES MAY REMAIN IN THE FIGURES") {
				t.Errorf("no warning:\n%s", text.String())
			}
		})
	}
}

// TestCaseCompareSetAside compares a sampled capture with an unsampled one
// of the same workload. The unsampled one ran the same seven launches with
// no profiler kernel; it is not the same journal, whose unsampled reading
// TestCaseSetAside covers.
func TestCaseCompareSetAside(t *testing.T) {
	dir := t.TempDir()
	sampled := writeCaseCapture(t, dir, "sampled.pprof", sampledCapture(sampledMetrics()))
	plain := writeCaseCapture(t, dir, "plain.pprof", serialCapture(launches{"k0", 2, 10 * us}, launches{"k1", 1, 10 * us}))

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
	notes := func(c *Comparison, want string) int {
		var n int
		for _, note := range c.Notes {
			if strings.Contains(note, want) {
				n++
			}
		}
		return n
	}

	c := compare(t, sampled, plain)
	if notes(c, "only base sampled launches") != 1 || notes(c, "only target sampled") != 0 || notes(c, "base: the capture sampled 1 launch(es)") != 1 {
		t.Errorf("sampled base, unsampled target: notes %q", c.Notes)
	}
	for _, o := range c.Ops {
		if o.Op != "k0" && o.Op != "k1" {
			t.Errorf("op %s is compared: only k0 and k1 ran outside the interval set aside", o.Op)
		}
		if o.BaseLaunches != o.TargetLaunches {
			t.Errorf("%s: %d launches against %d; the sides ran the same launches outside the interval", o.Op, o.BaseLaunches, o.TargetLaunches)
		}
	}
	if c.Base.KernelNanos != 30*us || c.Base.SetAside == nil || c.Target.SetAside != nil {
		t.Errorf("base kernel time %d, set aside %v; target set aside %v", c.Base.KernelNanos, c.Base.SetAside, c.Target.SetAside)
	}

	if c := compare(t, plain, sampled); notes(c, "only target sampled launches") != 1 || notes(c, "only base sampled") != 0 {
		t.Errorf("unsampled base, sampled target: notes %q", c.Notes)
	}
	if c := compare(t, sampled, sampled); notes(c, "sampled launches for hardware counters: the two") != 0 || notes(c, "the capture sampled 1 launch(es)") != 2 {
		t.Errorf("both sampled: notes %q", c.Notes)
	}
	if c := compare(t, plain, plain); notes(c, "sampled") != 0 {
		t.Errorf("neither sampled: notes %q", c.Notes)
	}
}

func TestSetAsideTouches(t *testing.T) {
	// A status that counts no sample and lists intervals is read by its
	// intervals.
	m := &captureMetrics{SetAside: &metricsSetAside{Windows: []metricsWindow{
		{Process: 2, Start: 300, End: 400}, {Process: 1, Start: 100, End: 200}, {Process: 1, Start: 150, End: 250},
	}}}
	acts := []timeline.Activity{
		{Name: "before", Subtype: "kernel", Start: 50, End: 100},     // abuts the start
		{Name: "first", Subtype: "kernel", Start: 100, End: 110},     // bounds the interval
		{Name: "across", Subtype: "memcpy", Start: 90, End: 120},     // crosses its start
		{Name: "merged", Subtype: "kernel", Start: 210, End: 240},    // in the second window of process 1 only
		{Name: "last", Subtype: "kernel", Start: 240, End: 250},      // bounds the interval
		{Name: "after", Subtype: "kernel", Start: 250, End: 300},     // abuts two intervals
		{Name: "point in", Subtype: "kernel", Start: 400, End: 400},  // no duration, at an interval's end
		{Name: "point out", Subtype: "kernel", Start: 401, End: 401}, // no duration, past it
		{Name: "other", Subtype: "kernel", Start: 350, End: 360},     // in the interval of process 2
	}
	kept, aside, err := dropSetAside(m, acts, false)
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, a := range kept {
		names = append(names, a.Name)
	}
	if got, want := strings.Join(names, ","), "before,after,point out"; got != want {
		t.Errorf("kept %s, want %s", got, want)
	}
	// [100,250) and [300,400): six records, of which the memcpy is no kernel.
	if aside.Records != 6 || aside.Intervals != 2 || aside.IntervalNanos != 250 || aside.KernelNanos != 10+30+10+0+10 {
		t.Errorf("set aside = %+v; want 6 records, 2 intervals, 250 ns, 60 ns of kernels", *aside)
	}

	if kept, aside, err := dropSetAside(nil, acts, false); err != nil || aside != nil || len(kept) != len(acts) {
		t.Errorf("no metrics: kept %d, set aside %v, err %v", len(kept), aside, err)
	}
	if kept, aside, err := dropSetAside(&captureMetrics{LaunchesSeen: 9}, acts, false); err != nil || aside != nil || len(kept) != len(acts) {
		t.Errorf("nothing sampled: kept %d, set aside %v, err %v", len(kept), aside, err)
	}
	if _, _, err := dropSetAside(&captureMetrics{Sampled: 1, SetAside: &metricsSetAside{Windows: []metricsWindow{{Start: 9, End: 8}}}}, acts, false); err == nil {
		t.Error("a window that ends before it starts was accepted")
	}
}

// TestCaseSetAsideCoverage checks the split of the record span that every
// command's coverage line prints. Set aside, the span of sampledCapture is
// 30 us busy, 30 us idle and 8030 us set aside; read whole, the profiler's
// kernel is busy time and its wait is idle.
func TestCaseSetAsideCoverage(t *testing.T) {
	r := captureCoverage(sampledCapture(sampledMetrics())).Records
	if r == nil {
		t.Fatal("no record span")
	}
	if r.Span != 8090*us || r.Busy != 30*us || r.SetAside != 8030*us || r.IdleHostAPI+r.IdleNoHost != 30*us {
		t.Errorf("span %d, busy %d, set aside %d, idle %d; want 8090000, 30000, 8030000, 30000", r.Span, r.Busy, r.SetAside, r.IdleHostAPI+r.IdleNoHost)
	}
	if r.Span != r.Busy+r.IdleHostAPI+r.IdleNoHost+r.SetAside {
		t.Errorf("span %d is not the sum of its parts", r.Span)
	}
	if s := r.String(); !strings.Contains(s, "8.03ms of the span is set aside") || strings.Contains(s, "MAY REMAIN") {
		t.Errorf("coverage line: %s", s)
	}

	c := captureCoverage(sampledCapture(nil)).Records
	if c.Span != 8090*us || c.Busy != 146*us || c.SetAside != 0 || c.IdleHostAPI+c.IdleNoHost != 7944*us || strings.Contains(c.String(), "set aside") {
		t.Errorf("unsampled status: span %d, busy %d, set aside %d, idle %d: %s", c.Span, c.Busy, c.SetAside, c.IdleHostAPI+c.IdleNoHost, c)
	}

	// The coverage line refuses nothing, so a sampled capture that does
	// not say where is read whole and says so.
	u := captureCoverage(sampledCapture(map[string]any{"sampled": 1})).Records
	if u.Busy != 146*us || !strings.Contains(u.String(), "SAMPLED LAUNCHES MAY REMAIN") {
		t.Errorf("unlocated samples: busy %d: %s", u.Busy, u)
	}
}

// TestCaseSetAsideGaps checks cudaprof gaps on the same capture.
func TestCaseSetAsideGaps(t *testing.T) {
	r, err := analyzeGaps(sampledCapture(sampledMetrics()), gapOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if r.SetAsideRecords != 4 || r.SetAsideIntervals != 1 || r.Activities != 3 || len(r.Devices) != 1 {
		t.Fatalf("%d records in %d intervals set aside, %d activities, %d devices; want 4, 1, 3, 1", r.SetAsideRecords, r.SetAsideIntervals, r.Activities, len(r.Devices))
	}
	if s := r.Devices[0].Overall; s.SpanNanos != 60*us || s.ActiveNanos != 30*us || s.IdleNanos != 30*us || s.SetAsideNanos != 8030*us || s.GapCount != 3 {
		t.Errorf("span %d, active %d, idle %d, set aside %d, %d gaps; want 60000, 30000, 30000, 8030000, 3", s.SpanNanos, s.ActiveNanos, s.IdleNanos, s.SetAsideNanos, s.GapCount)
	}
	for _, k := range r.Kernels {
		if k.Name == "sampler_wait" || k.Name == "k2" {
			t.Errorf("the census lists %s", k.Name)
		}
	}

	c, err := analyzeGaps(sampledCapture(nil), gapOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if s := c.Devices[0].Overall; c.SetAsideRecords != 0 || s.SpanNanos != 8090*us || s.ActiveNanos != 146*us || s.IdleNanos != 7944*us || s.SetAsideNanos != 0 {
		t.Errorf("unsampled status: %d set aside, span %d, active %d, idle %d", c.SetAsideRecords, s.SpanNanos, s.ActiveNanos, s.IdleNanos)
	}
	if _, err := analyzeGaps(sampledCapture(map[string]any{"sampled": 1}), gapOptions{}); err == nil || !strings.Contains(err.Error(), "set_aside") {
		t.Errorf("unlocated samples: err = %v, want a refusal naming set_aside", err)
	}
}

// TestCaseSetAsideIterations checks cudaprof iterations on six iterations
// of 100 us, each a marker kernel m and a kernel k, in which k of
// iteration 2 was sampled: its neighbours are the m at 1200 us and the m
// at 1300 us, so the interval runs from 1200 to 1310 us.
func TestCaseSetAsideIterations(t *testing.T) {
	capture := func(metrics map[string]any) *cudaprof.Capture {
		j := newCaseJournal()
		for i := range int64(7) {
			at := (1000 + 100*i) * us
			j.kernel("m", at, 10*us)
			if i < 6 {
				j.kernel("k", at+20*us, 30*us)
			}
			if i == 2 {
				j.b.append(wire.KindActivity, map[string]any{
					"kind": "activity", "subtype": "kernel", "valid": true, "name": "sampler_wait",
					"start": at + 60*us, "end": at + 90*us, "correlation": j.corr,
				})
			}
		}
		status := completeStatus()
		if metrics != nil {
			status["metrics"] = metrics
		}
		return j.capture(status)
	}
	metrics := map[string]any{"sampled": 1, "set_aside": map[string]any{
		"records": 4, "sampled": 1, "windows": []map[string]any{{"process": 1, "start": 1200 * us, "end": 1310 * us}},
	}}
	marker := regexp.MustCompile(`^m$`)

	res, err := measureIterations(capture(metrics), marker, nil, iterationsOptions{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	r := res.Report
	// The markers at 1200 and 1300 us are set aside with the sample, so
	// five markers remain and the second iteration runs from 1100 to
	// 1400 us, over the interval: four iterations, three of them steady.
	if len(r.Iterations) != 4 || r.SetAsideIterations != 1 || !r.Iterations[1].SetAside || r.Steady.Iterations != 3 || !r.Gate.Pass {
		t.Errorf("%d iterations, %d set aside, iteration 1 set aside %v, %d steady, gate %+v; want 4, 1, true, 3, pass",
			len(r.Iterations), r.SetAsideIterations, len(r.Iterations) > 1 && r.Iterations[1].SetAside, r.Steady.Iterations, r.Gate)
	}
	if r.Steady.Launches != 6 || r.Steady.WindowNanos != 300*us || r.Steady.BusyNanos != 120*us {
		t.Errorf("steady: %d launches, window %d, busy %d; want 6, 300000, 120000", r.Steady.Launches, r.Steady.WindowNanos, r.Steady.BusyNanos)
	}
	for _, k := range r.Kernels {
		if strings.Contains(k.Kernel, "sampler_wait") {
			t.Errorf("steady kernels list %s", k.Kernel)
		}
	}
	if len(res.Notes) != 1 || !strings.Contains(res.Notes[0], "1 iteration(s) past the warm-up that overlap one are measured and not steady [1]") {
		t.Errorf("notes %q", res.Notes)
	}

	// The control: read whole, the profiler's kernel is a launch of
	// iteration 2 and the launch gate fails.
	c, err := measureIterations(capture(nil), marker, nil, iterationsOptions{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if c.Report.Gate.Pass || len(c.Report.Iterations) != 6 || len(c.Notes) != 0 {
		t.Errorf("unsampled status: gate pass %v, %d iterations, notes %q; want a failed gate, 6, none", c.Report.Gate.Pass, len(c.Report.Iterations), c.Notes)
	}
	if _, err := measureIterations(capture(map[string]any{"sampled": 1}), marker, nil, iterationsOptions{}, nil); err == nil || !strings.Contains(err.Error(), "set_aside") {
		t.Errorf("unlocated samples: err = %v, want a refusal naming set_aside", err)
	}

	// -include-sampled reads either sampled capture as the control does,
	// and says that it did.
	for _, m := range []map[string]any{metrics, {"sampled": 1}} {
		in, err := measureIterations(capture(m), marker, nil, iterationsOptions{includeSampled: true}, nil)
		if err != nil {
			t.Fatal(err)
		}
		if r := in.Report; r.Gate.Pass || len(r.Iterations) != 6 || r.SetAsideIterations != 0 {
			t.Errorf("-include-sampled: gate pass %v, %d iterations, %d set aside; want a failed gate, 6, 0", r.Gate.Pass, len(r.Iterations), r.SetAsideIterations)
		}
		if len(in.Notes) != 1 || !strings.HasPrefix(in.Notes[0], "-include-sampled: the capture sampled 1 launch(es)") {
			t.Errorf("-include-sampled: notes %q", in.Notes)
		}
	}
	if in, err := measureIterations(capture(nil), marker, nil, iterationsOptions{includeSampled: true}, nil); err != nil || len(in.Notes) != 0 {
		t.Errorf("-include-sampled on an unsampled capture: notes %v, err %v", in, err)
	}
}

func TestRemainNote(t *testing.T) {
	if n := remainNote(nil); n != "" {
		t.Errorf("no metrics: %q", n)
	}
	if n := remainNote(&captureMetrics{LaunchesSeen: 9}); n != "" {
		t.Errorf("nothing sampled: %q", n)
	}
	if n := remainNote(&captureMetrics{Sampled: 3}); !strings.Contains(n, "SAMPLED LAUNCHES MAY REMAIN") || !strings.Contains(n, "sampled 3 launch(es)") {
		t.Errorf("sampled: %q", n)
	}
}

// TestCaseIncludeSampled checks that -include-sampled reads a sampled
// capture whole, says so, and needs no interval to be recorded.
func TestCaseIncludeSampled(t *testing.T) {
	dir := t.TempDir()
	sampled := writeCaseCapture(t, dir, "sampled.pprof", sampledCapture(sampledMetrics()))
	unlocated := writeCaseCapture(t, dir, "unlocated.pprof", sampledCapture(map[string]any{"sampled": 1}))
	plain := writeCaseCapture(t, dir, "plain.pprof", sampledCapture(nil))

	for _, path := range []string{sampled, unlocated} {
		r := kernelsJSON(t, "-include-sampled", path)
		var wait int
		for _, k := range r.Kernels {
			if k.Kernel == "sampler_wait" {
				wait = k.Launches
			}
		}
		s := r.Side
		if wait != 1 || s.KernelCount != 7 || s.WindowNanos != 8090*us || s.BusyNanos != 146*us {
			t.Errorf("%s: %d launches of the profiler's kernel, %d kernels, window %d, busy %d; want 1, 7, 8090000, 146000", path, wait, s.KernelCount, s.WindowNanos, s.BusyNanos)
		}
		if a := s.SetAside; a == nil || !a.Included || a.Records != 0 || a.Sampled != 1 {
			t.Errorf("%s: set aside = %+v, want included, 1 sampled, no record dropped", path, a)
		}
		var text bytes.Buffer
		if err := runKernelsCommand([]string{"-include-sampled", path}, &text); err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(text.String(), "-include-sampled: the capture sampled 1 launch(es)") || strings.Contains(text.String(), "are set aside") {
			t.Errorf("%s: notes:\n%s", path, text.String())
		}
	}
	// A capture that sampled nothing reads the same with the flag and says
	// nothing about it.
	counted := writeCaseCapture(t, dir, "counted.pprof", sampledCapture(map[string]any{"launches_seen": 6}))
	for _, path := range []string{plain, counted} {
		if r := kernelsJSON(t, "-include-sampled", path); r.Side.SetAside != nil || r.Side.KernelCount != 7 {
			t.Errorf("%s: set aside %+v, %d kernels; want none, 7", path, r.Side.SetAside, r.Side.KernelCount)
		}
	}

	var out bytes.Buffer
	if err := runCompareCommand([]string{"-include-sampled", sampled, plain}, &out); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "base: -include-sampled") || strings.Contains(out.String(), "only base sampled") {
		t.Errorf("compare -include-sampled notes:\n%s", out.String())
	}

	for _, metrics := range []map[string]any{sampledMetrics(), {"sampled": 1}} {
		g, err := analyzeGaps(sampledCapture(metrics), gapOptions{includeSampled: true})
		if err != nil {
			t.Fatal(err)
		}
		if s := g.Devices[0].Overall; g.SetAsideRecords != 0 || g.Activities != 7 || s.ActiveNanos != 146*us || s.SetAsideNanos != 0 {
			t.Errorf("gaps: %d set aside, %d activities, active %d, set aside %d ns; want 0, 7, 146000, 0", g.SetAsideRecords, g.Activities, s.ActiveNanos, s.SetAsideNanos)
		}
	}
	for _, flag := range []string{"--include-sampled", "-include-sampled"} {
		if opts, err := parseGapsArgs([]string{flag, "c.pprof"}); err != nil || !opts.includeSampled {
			t.Errorf("gaps %s: %+v, %v", flag, opts, err)
		}
	}
	if opts, err := parseGapsArgs([]string{"c.pprof"}); err != nil || opts.includeSampled {
		t.Errorf("gaps with no flag: %+v, %v", opts, err)
	}
}
