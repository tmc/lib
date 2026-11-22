package main

import (
	"bytes"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/modelceiling"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/iteration"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

// testRecord is a constructed bandwidth record, not a measurement: one
// full-device sweep point whose median is gbps.
func testRecord(gbps float64) diag.BandwidthRecord {
	return diag.BandwidthRecord{
		Version:      diag.BandwidthRecordVersion,
		Host:         "host-a",
		Device:       "NVIDIA GB10",
		Architecture: "sm_121",
		Residency:    diag.DeviceResident,
		Driver:       13000,
		Commit:       "0123456789abcdef0123456789abcdef01234567",
		Date:         time.Date(2026, 11, 10, 12, 0, 0, 0, time.UTC),
		Method:       "constructed test record",
		TotalSMs:     48,
		BufferBytes:  4 << 30,
		GBps:         gbps,
		Sweep: []diag.BandwidthPoint{
			{SMs: 48, BytesInFlightPerSM: 65536, Runs: 5, MinGBps: gbps, MedianGBps: gbps, MaxGBps: gbps},
		},
	}
}

// modelCeilingIterations is a constructed report of four steady
// iterations. Per iteration the window is 200_000 ns, gemm has 20_000 ns
// of exclusive time and embed 10_000 ns. Summed and busy time differ from
// exclusive and window time so that dividing by the wrong one shows.
func modelCeilingIterations() *iteration.Report {
	return &iteration.Report{
		Steady: iteration.Totals{Iterations: 4, WindowNanos: 800_000, BusyNanos: 400_000},
		Groups: []iteration.Group{
			{Group: "gemm", Launches: 8, Exclusive: 80_000, Summed: 200_000},
			{Group: "embed", Launches: 4, Exclusive: 40_000, Summed: 60_000},
		},
	}
}

// modelCeilingReport is a constructed model report under a record of gbps
// GB/s, with one row at batch 1 and context 0. No capture group is named
// moe.
func modelCeilingReport(gbps float64) *modelceiling.Report {
	return &modelceiling.Report{
		Version: modelceiling.ReportVersion,
		Model:   "constructed",
		Record:  testRecord(gbps),
		Rows: []modelceiling.Row{{
			Batch:     1,
			Context:   0,
			Union:     modelceiling.UnionExpected,
			Ops:       []modelceiling.OpBytes{{Op: "embed", Bytes: 500_000}, {Op: "gemm", Bytes: 2_000_000}, {Op: "moe", Bytes: 1_500_000}},
			Kinds:     modelceiling.KindBytes{Dense: 4_000_000},
			StepBytes: 4_000_000,
		}},
	}
}

func sameRate(got, want modelceiling.OpRate) bool {
	eq := func(a, b float64) bool { return math.Abs(a-b) <= 1e-12*math.Abs(b) }
	return got.Op == want.Op && got.Bytes == want.Bytes && eq(got.Nanos, want.Nanos) && eq(got.GBps, want.GBps) && eq(got.Percent, want.Percent)
}

func TestModelCeilingFor(t *testing.T) {
	for _, tt := range []struct {
		gbps float64
		step modelceiling.OpRate
		ops  []modelceiling.OpRate
	}{
		{200,
			modelceiling.OpRate{Op: "step", Bytes: 4_000_000, Nanos: 200_000, GBps: 20, Percent: 10},
			[]modelceiling.OpRate{
				{Op: "embed", Bytes: 500_000, Nanos: 10_000, GBps: 50, Percent: 25},
				{Op: "gemm", Bytes: 2_000_000, Nanos: 20_000, GBps: 100, Percent: 50},
			}},
		{100,
			modelceiling.OpRate{Op: "step", Bytes: 4_000_000, Nanos: 200_000, GBps: 20, Percent: 20},
			[]modelceiling.OpRate{
				{Op: "embed", Bytes: 500_000, Nanos: 10_000, GBps: 50, Percent: 50},
				{Op: "gemm", Bytes: 2_000_000, Nanos: 20_000, GBps: 100, Percent: 100},
			}},
	} {
		got, err := modelCeilingFor(modelCeilingReport(tt.gbps), 1, -1, modelCeilingIterations())
		if err != nil {
			t.Fatal(err)
		}
		if got.Model != "constructed" || got.Batch != 1 || got.Context != 0 || got.Record.GBps != tt.gbps {
			t.Errorf("record %v: section is for model %q, batch %d, context %d, record %v", tt.gbps, got.Model, got.Batch, got.Context, got.Record.GBps)
		}
		if !sameRate(got.Step, tt.step) {
			t.Errorf("record %v: step = %+v, want %+v", tt.gbps, got.Step, tt.step)
		}
		if !slices.EqualFunc(got.Ops, tt.ops, sameRate) {
			t.Errorf("record %v: ops = %+v, want %+v", tt.gbps, got.Ops, tt.ops)
		}
		if want := []modelceiling.OpBytes{{Op: "moe", Bytes: 1_500_000}}; !slices.Equal(got.Missing, want) {
			t.Errorf("record %v: missing = %+v, want %+v", tt.gbps, got.Missing, want)
		}
	}

	// The context named outright selects the same row.
	if got, err := modelCeilingFor(modelCeilingReport(200), 1, 0, modelCeilingIterations()); err != nil || got.Step.GBps != 20 {
		t.Errorf("batch 1, context 0: %+v, %v", got, err)
	}

	none := modelCeilingIterations()
	none.Steady.Iterations = 0
	if _, err := modelCeilingFor(modelCeilingReport(200), 1, -1, none); err == nil || !strings.Contains(err.Error(), "no steady iterations") {
		t.Errorf("with no steady iterations: %v, want an error", err)
	}
	if _, err := modelCeilingFor(modelCeilingReport(200), 4, -1, modelCeilingIterations()); err == nil || !strings.Contains(err.Error(), "it has batch 1 context 0") {
		t.Errorf("batch 4: %v, want an error listing the report's rows", err)
	}
	two := modelCeilingReport(200)
	row := two.Rows[0]
	row.Context = 10
	two.Rows = append(two.Rows, row)
	if _, err := modelCeilingFor(two, 1, -1, modelCeilingIterations()); err == nil || !strings.Contains(err.Error(), "batch 1 context 0, batch 1 context 10") {
		t.Errorf("two contexts and no -context: %v, want an error listing the report's rows", err)
	}
	if got, err := modelCeilingFor(two, 1, 10, modelCeilingIterations()); err != nil || got.Context != 10 {
		t.Errorf("batch 1, context 10: %+v, %v", got, err)
	}
}

func TestReadModelCeiling(t *testing.T) {
	data, err := modelCeilingReport(200).Encode()
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "report.json")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := readModelCeiling(path, 1, -1, modelCeilingIterations())
	if err != nil {
		t.Fatal(err)
	}
	if want := (modelceiling.OpRate{Op: "step", Bytes: 4_000_000, Nanos: 200_000, GBps: 20, Percent: 10}); !sameRate(got.Step, want) {
		t.Errorf("step = %+v, want %+v", got.Step, want)
	}

	// A report whose step bytes are not its ops' is refused: iterations
	// would divide by it.
	bad := modelCeilingReport(200)
	bad.Rows[0].StepBytes = 5_000_000
	if data, err = bad.Encode(); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := readModelCeiling(path, 1, -1, modelCeilingIterations()); err == nil || !strings.Contains(err.Error(), "not the sum of its ops") {
		t.Errorf("with an inconsistent report: %v, want an error", err)
	}
	if _, err := readModelCeiling(filepath.Join(t.TempDir(), "absent.json"), 1, -1, modelCeilingIterations()); err == nil {
		t.Error("with a missing report: no error")
	}
}

func TestIterationsWriteModelCeiling(t *testing.T) {
	write := func(t *testing.T, rep *modelceiling.Report) string {
		t.Helper()
		res := &iterationsResult{Capture: "constructed", Report: modelCeilingIterations()}
		if rep != nil {
			section, err := modelCeilingFor(rep, 1, -1, res.Report)
			if err != nil {
				t.Fatal(err)
			}
			res.ModelCeiling = section
		}
		var buf bytes.Buffer
		if err := res.write(&buf, 0); err != nil {
			t.Fatal(err)
		}
		return buf.String()
	}
	match := func(t *testing.T, out string, want ...string) {
		t.Helper()
		for _, re := range want {
			if !regexp.MustCompile(re).MatchString(out) {
				t.Errorf("output does not match %s:\n%s", re, out)
			}
		}
	}
	const wrong = "byte count or record is wrong"

	out := write(t, modelCeilingReport(200))
	match(t, out,
		`(?m)exclusive ms\s+of busy\s+launches\s+summed ms\s+model MB\s+model GB/s\s+of read ceiling\s*$`,
		`(?m)^\s*gemm\s+0\.020\s+20\.0%\s+2\.0\s+0\.050\s+2\.000\s+100\.0\s+50\.0%\s*$`,
		`(?m)^\s*embed\s+0\.010\s+10\.0%\s+1\.0\s+0\.015\s+0\.500\s+50\.0\s+25\.0%\s*$`,
		`(?m)^step: 4\.000 MB per iteration over window 0\.200 ms = 20\.0 GB/s, 10\.0% of read ceiling$`,
		`(?m)^read ceiling 200\.0 GB/s \(device, .*host-a.*batch 1, context 0`,
		`(?m)^note: .*\bmoe\b`,
	)
	if strings.Contains(out, wrong) {
		t.Errorf("output says an op is above the ceiling when none is:\n%s", out)
	}

	// At exactly the ceiling an op is not above it.
	out = write(t, modelCeilingReport(100))
	match(t, out, `(?m)^\s*gemm\s+0\.020\s+20\.0%\s+2\.0\s+0\.050\s+2\.000\s+100\.0\s+100\.0%\s*$`)
	if strings.Contains(out, wrong) {
		t.Errorf("output says an op at 100.0%% is above the ceiling:\n%s", out)
	}

	over := modelCeilingReport(100)
	over.Rows[0].Ops[1].Bytes = 5_000_000
	over.Rows[0].StepBytes = 7_000_000
	out = write(t, over)
	match(t, out,
		`(?m)^\s*gemm\s+0\.020\s+20\.0%\s+2\.0\s+0\.050\s+5\.000\s+250\.0\s+250\.0%\s*$`,
		`(?m)^note: op gemm is at 250\.0% of the read ceiling: byte count or record is wrong for this op$`,
	)
	if n := strings.Count(out, wrong); n != 1 {
		t.Errorf("%d notes about an op above the ceiling, want 1:\n%s", n, out)
	}

	// Without -model-ceiling the table is what it was.
	out = write(t, nil)
	match(t, out,
		`(?m)exclusive ms\s+of busy\s+launches\s+summed ms\s*$`,
		`(?m)^\s*gemm\s+0\.020\s+20\.0%\s+2\.0\s+0\.050\s*$`,
	)
	for _, s := range []string{"model", "read ceiling"} {
		if strings.Contains(out, s) {
			t.Errorf("output without a model ceiling contains %q:\n%s", s, out)
		}
	}
}

// TestIterationsWriteModelCeilingAggregate checks the row that sums the
// GEMM roles, which has no bytes of its own in the model.
func TestIterationsWriteModelCeilingAggregate(t *testing.T) {
	r := modelCeilingIterations()
	r.Groups[0].Group = "gemm_qkv"
	rep := modelCeilingReport(200)
	rep.Rows[0].Ops[1].Op = "gemm_qkv"
	slices.SortFunc(rep.Rows[0].Ops, func(a, b modelceiling.OpBytes) int { return strings.Compare(a.Op, b.Op) })
	section, err := modelCeilingFor(rep, 1, -1, r)
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := (&iterationsResult{Capture: "constructed", Report: r, ModelCeiling: section}).write(&buf, 0); err != nil {
		t.Fatal(err)
	}
	for _, re := range []string{
		`(?m)^\s*gemm_qkv\s+0\.020\s+20\.0%\s+2\.0\s+0\.050\s+2\.000\s+100\.0\s+50\.0%\s*$`,
		`(?m)^\s*` + regexp.QuoteMeta(gemmAllFiveMetric) + `\s+0\.020\s+20\.0%\s+2\.0\s+0\.050\s+-\s+-\s+-\s*$`,
	} {
		if !regexp.MustCompile(re).MatchString(buf.String()) {
			t.Errorf("output does not match %s:\n%s", re, buf.String())
		}
	}
}

func TestParseIterationsArgsModelCeiling(t *testing.T) {
	base := []string{"-iteration-marker=^Embed$"}
	opts, path, err := parseIterationsArgs(append(base, "-model-ceiling", "report.json", "-batch", "4", "-context", "128", "run.pprof"), io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	if path != "run.pprof" || opts.modelCeiling != "report.json" || opts.batch != 4 || opts.context != 128 {
		t.Errorf("options = %+v, capture %q", opts, path)
	}
	opts, _, err = parseIterationsArgs(append(base, "-model-ceiling", "report.json", "run.pprof"), io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	if opts.batch != 1 || opts.context != -1 {
		t.Errorf("defaults are batch %d, context %d, want 1 and -1", opts.batch, opts.context)
	}
	for _, tt := range []struct {
		name string
		args []string
		want string
	}{
		{"batch alone", []string{"-batch", "4", "run.pprof"}, "-batch needs -model-ceiling"},
		{"context alone", []string{"-context", "0", "run.pprof"}, "-context needs -model-ceiling"},
		{"batch zero", []string{"-model-ceiling", "report.json", "-batch", "0", "run.pprof"}, "invalid -batch 0"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if _, _, err := parseIterationsArgs(append(base[:1:1], tt.args...), io.Discard); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("error %v, want one containing %q", err, tt.want)
			}
		})
	}
}

// TestIterationsCommandModelCeiling runs the command on a capture file.
// Each iteration of iterationRecs is 1000 ns with 300 ns of gemm, 100 ns
// of Embed and 100 ns of memcpy, so a model that reads 30_000 gemm bytes
// and 5_000 embed bytes per step reads them at 100 and 50 GB/s, and the
// step's 35_000 bytes at 35 GB/s: 50%, 25% and 17.5% of the constructed
// 200. The memcpy op has no bytes in the model.
func TestIterationsCommandModelCeiling(t *testing.T) {
	dir := t.TempDir()
	capture := filepath.Join(dir, "run.pprof")
	writeTestCaptureFile(t, capture, compareCapture(iterationRecs(5), completeStatus()))
	ops := filepath.Join(dir, "ops.txt")
	if err := os.WriteFile(ops, []byte("gemm gemm\nEmbed embed\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	rep := modelCeilingReport(200)
	rep.Rows[0].Ops = []modelceiling.OpBytes{{Op: "embed", Bytes: 5_000}, {Op: "gemm", Bytes: 30_000}}
	rep.Rows[0].Kinds = modelceiling.KindBytes{Dense: 35_000}
	rep.Rows[0].StepBytes = 35_000
	data, err := rep.Encode()
	if err != nil {
		t.Fatal(err)
	}
	report := filepath.Join(dir, "report.json")
	if err := os.WriteFile(report, data, 0o644); err != nil {
		t.Fatal(err)
	}
	args := []string{"-iteration-marker=^Embed$", "-expect-markers=5", "-ops=" + ops}

	var out bytes.Buffer
	if err := runIterationsCommand(append(args[:len(args):len(args)], "-model-ceiling", report, capture), &out); err != nil {
		t.Fatal(err)
	}
	for _, re := range []string{
		`(?m)^\s*gemm\s+0\.000\s+60\.0%\s+1\.0\s+0\.000\s+0\.030\s+100\.0\s+50\.0%\s*$`,
		`(?m)^\s*embed\s+0\.000\s+20\.0%\s+1\.0\s+0\.000\s+0\.005\s+50\.0\s+25\.0%\s*$`,
		`(?m)^\s*memcpy\s+0\.000\s+20\.0%\s+1\.0\s+0\.000\s+-\s+-\s+-\s*$`,
		`(?m)^step: 0\.035 MB per iteration over window 0\.001 ms = 35\.0 GB/s, 17\.5% of read ceiling$`,
		`(?m)^read ceiling 200\.0 GB/s \(device, NVIDIA GB10 sm_121, record of host-a 2026-11-10 \S+\); batch 1, context 0; model constructed$`,
	} {
		if !regexp.MustCompile(re).MatchString(out.String()) {
			t.Errorf("output does not match %s:\n%s", re, out.String())
		}
	}
	if strings.Contains(out.String(), "note: op") {
		t.Errorf("output has a note about an op when every op has time and none is above the ceiling:\n%s", out.String())
	}

	out.Reset()
	if err := runIterationsCommand(append(args[:len(args):len(args)], "-model-ceiling", report, "-json", capture), &out); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{`"model_ceiling": {`, `"pct_of_streaming_read": 17.5`, `"model_gbps": 100`} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("JSON output lacks %s:\n%s", want, out.String())
		}
	}

	out.Reset()
	if err := runIterationsCommand(append(args[:len(args):len(args)], capture), &out); err != nil {
		t.Fatal(err)
	}
	for _, s := range []string{"model", "read ceiling"} {
		if strings.Contains(strings.ReplaceAll(out.String(), dir, ""), s) {
			t.Errorf("output without -model-ceiling contains %q:\n%s", s, out.String())
		}
	}

	err = runIterationsCommand(append(args[:len(args):len(args)], "-model-ceiling", report, "-batch", "4", capture), io.Discard)
	if err == nil || !strings.Contains(err.Error(), "iterations: -model-ceiling: report has no row for batch 4") {
		t.Errorf("-batch 4: %v, want an error naming the flag and the missing row", err)
	}
}
