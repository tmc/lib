package main

import (
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestCompareSummary(t *testing.T) {
	dir := t.TempDir()
	for i, name := range []string{"one", "two", "three", "four"} {
		start := uint64(1000)
		cap := compareCapture([]rec{{subtype: "kernel", name: "k", start: start, end: start + uint64(i+1)*1000000}}, phaseStatus(900, 6000000))
		writeTestCaptureFile(t, filepath.Join(dir, name+".pprof"), cap)
	}
	bad := phaseStatus(900, 6000000)
	bad["dropped_records"] = 1
	writeTestCaptureFile(t, filepath.Join(dir, "dropped.pprof"), compareCapture([]rec{{subtype: "kernel", name: "k", start: 1000, end: 2000}}, bad))
	if err := os.WriteFile(filepath.Join(dir, "groups.ops"), []byte("@launch 32,1,1 128,1,1 k group A\n.* group B\n"), 0600); err != nil {
		t.Fatal(err)
	}
	spec := filepath.Join(dir, "manifest.json")
	html := filepath.Join(dir, "summary.html")
	manifest := `{"title":"<script>","columns":["target","base"],"sections":[{"name":"test","ops":"groups.ops","captures":[["one.pprof","two.pprof"],["three.pprof","four.pprof"]]}]}`
	for _, tc := range []struct{ name, from, to string }{
		{"ok", "", ""},
		{"uneven", `,"two.pprof"`, ""},
		{"duplicate", "two.pprof", "one.pprof"},
		{"unknown", "captures", "capture"},
		{"duplicate field", `"columns":`, `"columns":["base","target"],"columns":`},
		{"aliased field", `"name":"test"`, `"name":"other","Name":"test"`},
		{"duplicate column", `"base"`, `"target"`},
		{"duplicate across columns", "four.pprof", "one.pprof"},
		{"invalid link", `"name":"test"`, `"name":"test","links":["..%2fbad.html"]`},
		{"trailing data", `]}]}`, `]}]} {}`},
		{"dropped", "one.pprof", "dropped.pprof"},
		{"bad link", `"name":"test"`, `"name":"test","links":["../bad.html"]`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if err := os.WriteFile(spec, []byte(strings.Replace(manifest, tc.from, tc.to, 1)), 0600); err != nil {
				t.Fatal(err)
			}
			var out strings.Builder
			err := runCompareCommand([]string{"-summary", spec, "-html", html}, &out)
			if tc.name != "ok" {
				if err == nil {
					t.Fatal("invalid manifest accepted")
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			b, err := os.ReadFile(html)
			if err != nil {
				t.Fatal(err)
			}
			for _, want := range []string{"group B", "1.50", "3.50", "-2.00"} {
				if !strings.Contains(out.String(), want) || !strings.Contains(string(b), want) {
					t.Fatalf("missing %s: %s", want, out.String())
				}
			}
			if strings.Contains(string(b), "<script>") {
				t.Error("unescaped title")
			}
		})
	}
}

func TestCompareSummaryFiles(t *testing.T) {
	dir := t.TempDir()
	file := func(name string) string { return filepath.Join(dir, name) }
	for _, name := range []string{"a", "b", "c", "d"} {
		cap := compareCapture([]rec{{subtype: "kernel", name: "k", start: 1000, end: 2000}}, phaseStatus(900, 3000))
		writeTestCaptureFile(t, file(name), cap)
	}
	const manifest = `{"columns":["new","old"],"sections":[{"name":"decode","ops":"groups","captures":[["a","b"],["c","d"]]}]}`
	write := func(name, text string) {
		t.Helper()
		if err := os.WriteFile(file(name), []byte(text), 0600); err != nil {
			t.Fatal(err)
		}
	}
	write("groups", "k op\n")
	write("runs", manifest)
	for _, tc := range []struct {
		name string
		link func(string, string) error
	}{
		{"symlink", os.Symlink},
		{"hardlink", os.Link},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if err := tc.link(file("a"), file(tc.name)); err != nil {
				t.Skipf("cannot create %s: %v", tc.name, err)
			}
			for _, old := range []string{"b", "c"} {
				write("alias", strings.Replace(manifest, `"`+old+`"`, `"`+tc.name+`"`, 1))
				err := runCompareCommand([]string{"-summary", file("alias")}, io.Discard)
				if err == nil || !strings.Contains(err.Error(), "repeated capture") {
					t.Errorf("replace %s: got %v, want repeated capture", old, err)
				}
			}
			err := runCompareCommand([]string{"-summary", file("runs"), "-html", file(tc.name)}, io.Discard)
			if err == nil || !strings.Contains(err.Error(), "overwrite input") {
				t.Fatalf("output alias: got %v, want collision", err)
			}
		})
	}
	cap := compareCapture([]rec{{subtype: "kernel", name: "k", start: 1000, end: 2000}}, phaseStatus(900, 3000))
	if err := cudaprof.WriteDir(file("capture"), cap); err != nil {
		t.Fatal(err)
	}
	write("directory", strings.Replace(manifest, `"a"`, `"capture"`, 1))
	if err := runCompareCommand([]string{"-summary", file("directory"), "-html", file("capture/manifest")}, io.Discard); err == nil || !strings.Contains(err.Error(), "inside capture") {
		t.Fatalf("output inside capture: got %v", err)
	}
	output := file("reports/new.html")
	if err := runCompareCommand([]string{"-summary", file("directory"), "-html", output}, io.Discard); err != nil {
		t.Fatalf("output beside capture: %v", err)
	}
	if _, err := os.Stat(output); err != nil {
		t.Fatal(err)
	}
	for _, suffix := range []string{"/", "/.", "/sub/.."} {
		path := output + filepath.FromSlash(suffix)
		if err := runCompareCommand([]string{"-summary", file("directory"), "-html", path}, io.Discard); err == nil {
			t.Errorf("accepted directory path %q as an output file", path)
		}
	}
	t.Run("directory alias", func(t *testing.T) {
		if err := os.Mkdir(file("capture/sub"), 0700); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(file("capture/sub"), file("latest")); err != nil {
			t.Skipf("cannot symlink directory: %v", err)
		}
		err := runCompareCommand([]string{"-summary", file("directory"), "-html", file("latest/new/reports/out.html")}, io.Discard)
		if err == nil || !strings.Contains(err.Error(), "inside capture") {
			t.Errorf("output through alias: got %v, want inside capture", err)
		}
		if _, err := os.Stat(file("capture/sub/new")); !os.IsNotExist(err) {
			t.Errorf("stat capture/sub/new: got %v, want no directory", err)
		}
	})
	for _, output := range []string{"a", "groups", "runs"} {
		err := runCompareCommand([]string{"-summary", file("runs"), "-html", file(output)}, io.Discard)
		if err == nil || !strings.Contains(err.Error(), "overwrite input") {
			t.Errorf("output %s: got %v, want collision", output, err)
		}
	}
	for _, args := range [][]string{
		{"base.pprof", "new.pprof"}, {"-allow-partial"}, {"-phase", "0"}, {"-max-records", "-1"},
	} {
		if err := runCompareCommand(append([]string{"-summary", file("runs")}, args...), io.Discard); err == nil {
			t.Errorf("accepted conflicting arguments %v", args)
		}
	}
}

func TestCompareSummaryMeans(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "manifest")
	spec := `{"columns":["new","old"],"sections":[{"name":"decode","captures":[["a","b"],["c","d"]]}]}`
	if err := os.WriteFile(path, []byte(spec), 0600); err != nil {
		t.Fatal(err)
	}
	write := func(name, op, device string) {
		t.Helper()
		cap := compareCapture([]rec{{subtype: "kernel", name: op, start: 1000, end: 2000}}, phaseStatus(900, 3000))
		if device != "" {
			cap.Files["capture-provenance.json"] = []byte(`{"device":"` + device + `"}`)
		}
		writeTestCaptureFile(t, filepath.Join(dir, name), cap)
	}
	write("a", "one", "")
	write("b", "two", "A")
	write("c", "two", "A")
	write("d", "two", "A")
	args := []string{"-summary", path, "-json"}
	var buf strings.Builder
	if err := runCompareCommand(args, &buf); err != nil {
		t.Fatal(err)
	}
	var r summaryReport
	if err := json.Unmarshal([]byte(buf.String()), &r); err != nil {
		t.Fatal(err)
	}
	table := r.Tables[0]
	if len(table.Rows) != 2 || table.TotalDeltaMS != 0 || table.TotalKernelMS[0] != .001 {
		t.Fatalf("unexpected totals %+v", table)
	}
	row := table.Rows[0]
	if row.Name != "one" || row.MS[0] != .0005 || row.MS[1] != 0 || row.TargetLaunches != .5 || row.TargetSharePct != 50 || row.DeltaSharePct != 50 {
		t.Fatalf("missing operation did not contribute zero: %+v", row)
	}
	if len(table.Unknowns) == 0 || table.Completeness[0].MemsetMS != nil || table.Completeness[0].ClocksRecorded {
		t.Fatalf("unknown measurements reported as observed: %+v", table.Completeness[0])
	}
	buf.Reset()
	if err := runCompareCommand(args[:2], &buf); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"0.50", "+0.0005", "-0.0005", "memsets unknown"} {
		if !strings.Contains(buf.String(), want) {
			t.Errorf("text omits %q", want)
		}
	}
	// A missing identity in the first repetition cannot mask a mismatch.
	write("d", "two", "B")
	if err := runCompareCommand(args, io.Discard); err == nil || !strings.Contains(err.Error(), "different devices") {
		t.Fatalf("different devices: got %v", err)
	}
}

func TestSummaryClocks(t *testing.T) {
	mhz := uint32(1450)
	sample := &gpuEdgeSample{Devices: []gpuReading{{SMClockMHz: &mhz}}}
	for _, tc := range []struct {
		name   string
		clocks *compareClocks
		want   bool
	}{
		{"both edges", &compareClocks{Start: sample, Stop: sample}, true},
		{"one edge", &compareClocks{Start: sample}, false},
		{"unavailable", &compareClocks{Start: sample, Stop: &gpuEdgeSample{Unavailable: "busy"}}, false},
		{"empty", &compareClocks{Start: sample, Stop: &gpuEdgeSample{}}, false},
		{"absent", nil, false},
	} {
		if got := summaryClocksRecorded(tc.clocks); got != tc.want {
			t.Errorf("%s: clocks recorded = %v, want %v", tc.name, got, tc.want)
		}
	}
}

func TestCompareSummaryHistory(t *testing.T) {
	dir := t.TempDir()
	path := func(name string) string { return filepath.Join(dir, name) }
	for i, name := range []string{"first", "second", "base"} {
		cap := compareCapture([]rec{{subtype: "kernel", name: "k", start: 1000, end: 1000 + uint64(i+1)*1e6}}, phaseStatus(900, 4000000))
		writeTestCaptureFile(t, path(name), cap)
	}
	write := func(name, text string) {
		t.Helper()
		if err := os.WriteFile(path(name), []byte(text), 0600); err != nil {
			t.Fatal(err)
		}
	}
	const cols = `"columns":["new","base"]`
	const d = `{"name":"decode","captures":[["second"],["base"]]}`
	const p = `{"name":"prefill","captures":[["first"],["base"]]}`
	const earlier = `{"commit":"abc",` + cols + `,"sections":[` + p + `,` + d + `]}`
	const entry = `{"label":"old","manifest":"old.json"}`
	const now = `{"history":[` + entry + `],` + cols + `,"sections":[` + d + `,` + p + `]}`
	write("old.json", earlier)
	write("current.json", now)
	args := []string{"-summary", path("current.json"), "-json", "-html", path("out.html")}
	var b strings.Builder
	if err := runCompareCommand(args, &b); err != nil {
		t.Fatal(err)
	}
	var r summaryReport
	if err := json.Unmarshal([]byte(b.String()), &r); err != nil {
		t.Fatal(err)
	}
	if len(r.History) != 2 || r.History[0].Commit != "abc" || !r.History[1].Current {
		t.Fatalf("unexpected history: %+v", r.History)
	}
	a, both := r.History[0].Sections[0], r.History[1].Sections[0]
	if a.Name != "decode" || a.TargetMS != 2 || a.StepDeltaMS != nil || both.StepDeltaMS == nil || *both.StepDeltaMS != 0 {
		t.Fatalf("zero change must differ from missing history: %+v", r.History)
	}
	html, err := os.ReadFile(path("out.html"))
	if err != nil || !strings.Contains(string(html), "Kernel time history") {
		t.Fatalf("history missing in HTML: %v", err)
	}
	for _, tc := range []struct{ name, prior, current, want string }{
		{"self", earlier, strings.Replace(now, "old.json", "current.json", 1), "repeated history"},
		{"cycle", strings.Replace(now, "old.json", "current.json", 1), now, "top-level"},
		{"duplicate", earlier, strings.Replace(now, entry, entry+","+strings.Replace(entry, `"old"`, `"other"`, 1), 1), "repeated history"},
		{"label", earlier, strings.Replace(now, `"old"`, `"new"`, 1), "duplicate history"},
		{"sections", strings.Replace(earlier, "prefill", "other", 1), now, "sections differ"},
		{"commit", earlier, strings.Replace(now, `"label"`, `"commit":"def","label"`, 1), "disagrees"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			write("current.json", tc.current)
			write("old.json", tc.prior)
			if err := runCompareCommand(args, io.Discard); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("got %v, want error containing %q", err, tc.want)
			}
		})
	}
	write("current.json", `{"columns":["earliest","new","base"],"sections":[{"name":"decode","captures":[["first"],["second"],["base"]]}]}`)
	b.Reset()
	if err := runCompareCommand(args, &b); err != nil {
		t.Fatal(err)
	}
	var multi summaryReport
	if err := json.Unmarshal([]byte(b.String()), &multi); err != nil {
		t.Fatal(err)
	}
	if len(multi.History) != 2 || multi.History[0].Sections[0].DeltaMS != -2 {
		t.Fatalf("unexpected implicit history: %+v", multi.History)
	}
	if step := multi.History[1].Sections[0].StepDeltaMS; step == nil || *step != 1 {
		t.Fatalf("wrong step for increasing kernel time: %+v", multi.History)
	}
}

func TestCompareSummaryBandwidth(t *testing.T) {
	dir := t.TempDir()
	for i, name := range []string{"target", "base"} {
		ns := uint64(i+1) * 2e6
		// The copy overlaps a kernel. Its exclusive duration cannot
		// establish a measured transfer rate.
		cap := compareCapture([]rec{
			{subtype: "kernel", name: "projection", start: 1000, end: 1000 + ns},
			{subtype: "memcpy", bytes: 1024, start: 2000, end: 2000 + ns},
		}, phaseStatus(900, 5000000))
		writeTestCaptureFile(t, filepath.Join(dir, name), cap)
	}
	const spec = `{
        "peak_gbps":400,
        "columns":["target","base"],
        "sections":[{
            "name":"decode",
            "captures":[["target"],["base"]],
            "bandwidth":{
                "estimated_bytes":{"*":500000000,"projection":400000000},
                "measured":{"projection":{"gbps":180.5,"source":"counter <run>"}}
            }
        }]
    }`
	manifest := filepath.Join(dir, "runs.json")
	html := filepath.Join(dir, "out.html")
	run := func(s string, flags ...string) (string, error) {
		t.Helper()
		if err := os.WriteFile(manifest, []byte(s), 0600); err != nil {
			t.Fatal(err)
		}
		var b strings.Builder
		err := runCompareCommand(append([]string{"-summary", manifest}, flags...), &b)
		return b.String(), err
	}
	out, err := run(spec, "-json", "-html", html)
	if err != nil {
		t.Fatal(err)
	}
	var r summaryReport
	if err := json.Unmarshal([]byte(out), &r); err != nil {
		t.Fatal(err)
	}
	tbl := r.Tables[0]
	if b := tbl.Bandwidth; b.EstimatedTargetGBps != 250 || b.EstimatedBaseGBps != 125 || b.MeasuredStatus != "unmeasured" || b.MeasuredGBps != 0 || strings.Contains(out, "measured_memcpy") {
		t.Fatalf("section bandwidth = %+v", b)
	}
	row := tbl.Rows[0]
	if len(row.TopKernels) != 1 || row.TopKernels[0].Name != "projection" || row.TopKernels[0].SharePct != 100 {
		t.Fatalf("top kernels = %+v", row.TopKernels)
	}
	if b := row.Bandwidth; b == nil || b.MeasuredStatus != "measured" || b.MeasuredGBps != 180.5 || b.MeasuredSource != "counter <run>" || b.EstimatedTargetGBps != 200 || b.EstimatedBaseGBps != 100 || b.EstimatedTargetPctPeak != 50 {
		t.Fatalf("operation bandwidth = %+v", b)
	}
	data, err := os.ReadFile(html)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(data), "counter &lt;run&gt;") || !strings.Contains(string(data), "180.5 GB/s") || !strings.Contains(string(data), "Unmeasured") {
		t.Error("HTML lost a measurement, its escaped source or its scope")
	}
	text, err := run(spec)
	if err != nil || !strings.Contains(text, "measured target 180.5 GB/s (counter <run>)") || !strings.Contains(text, "target bandwidth unmeasured") {
		t.Fatalf("unexpected text %q, %v", text, err)
	}
	for _, tc := range []struct{ name, from, to string }{
		{"unknown operation", `"projection":{`, `"absent":{`},
		{"unknown estimate", `"projection":400`, `"typo":400`},
		{"missing source", "counter <run>", ""},
		{"invalid rate", "180.5", "0"},
		{"nonpositive bytes", "500000000", "-1"},
		{"negative peak", `"peak_gbps":400`, `"peak_gbps":-1`},
		{"peak overflow", `"peak_gbps":400`, `"peak_gbps":1e-310`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := run(strings.Replace(spec, tc.from, tc.to, 1)); err == nil {
				t.Fatal("invalid bandwidth accepted")
			}
		})
	}
}

func TestSummaryMS(t *testing.T) {
	for _, tt := range []struct {
		ms   float64
		want string
	}{
		{0, "0.00"},
		{0.002656, "0.00266"},
		{0.005, "0.005"},
		{0.005728, "0.00573"},
		{0.1234, "0.123"},
		{1, "1.00"},
	} {
		if got := summaryMS(tt.ms); got != tt.want {
			t.Errorf("summaryMS(%g) = %q, want %q", tt.ms, got, tt.want)
		}
	}
}

func TestCompareDevice(t *testing.T) {
	for _, tt := range []struct {
		name, provenance string
		devices          []gpuDeviceTelemetry
		device, cc       string
	}{
		{"single", "{}", []gpuDeviceTelemetry{{Name: "NVIDIA GB10"}}, "NVIDIA GB10", "12.1"},
		{"ambiguous", "{}", []gpuDeviceTelemetry{{Name: "NVIDIA GB10"}, {Name: "NVIDIA H100"}}, "", ""},
		{"unlisted", "{}", []gpuDeviceTelemetry{{Name: "other"}}, "other", ""},
		{"explicit", `{"device":"other","compute_capability":"9.0","arch":"sm_80"}`, []gpuDeviceTelemetry{{Name: "NVIDIA GB10"}}, "other", "9.0"},
	} {
		cap := &cudaprof.Capture{Files: map[string][]byte{"capture-provenance.json": []byte(tt.provenance)}}
		name, cc := compareDevice(cap, &gpuTelemetrySummary{Devices: tt.devices})
		if name != tt.device || cc != tt.cc {
			t.Errorf("%s: got (%q, %q), want (%q, %q)", tt.name, name, cc, tt.device, tt.cc)
		}
	}
}
