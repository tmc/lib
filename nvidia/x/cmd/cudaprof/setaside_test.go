package main

import (
	"bytes"
	"encoding/json"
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
	kept, aside, err := dropSetAside(m, acts)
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

	if kept, aside, err := dropSetAside(nil, acts); err != nil || aside != nil || len(kept) != len(acts) {
		t.Errorf("no metrics: kept %d, set aside %v, err %v", len(kept), aside, err)
	}
	if kept, aside, err := dropSetAside(&captureMetrics{LaunchesSeen: 9}, acts); err != nil || aside != nil || len(kept) != len(acts) {
		t.Errorf("nothing sampled: kept %d, set aside %v, err %v", len(kept), aside, err)
	}
	if _, _, err := dropSetAside(&captureMetrics{Sampled: 1, SetAside: &metricsSetAside{Windows: []metricsWindow{{Start: 9, End: 8}}}}, acts); err == nil {
		t.Error("a window that ends before it starts was accepted")
	}
}
