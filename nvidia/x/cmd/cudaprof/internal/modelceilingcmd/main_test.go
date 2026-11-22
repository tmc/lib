package modelceilingcmd

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/modelceiling"
	"github.com/tmc/lib/nvidia/x/host/safetensors"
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

// writeRecord writes rec to a new file in dir and returns its path.
func writeRecord(t *testing.T, dir, name string, rec diag.BandwidthRecord) string {
	t.Helper()
	data, err := rec.Encode()
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

// writeCheckpoint writes the constructed checkpoint, 3350 bytes in 7
// tensors, and returns its path.
func writeCheckpoint(t *testing.T) string {
	t.Helper()
	var tensors []safetensors.Tensor
	total := 0
	for _, tn := range []struct {
		name string
		size int
	}{
		{"blocks.attn.w", 1000},
		{"blocks.experts.0", 500},
		{"blocks.experts.1", 500},
		{"blocks.experts.2", 500},
		{"blocks.experts.3", 500},
		{"lm_head.w", 300},
		{"unmatched.w", 50},
	} {
		tensors = append(tensors, safetensors.Tensor{Name: tn.name, Dtype: safetensors.U8, Shape: []int{tn.size}, Data: make([]byte, tn.size)})
		total += tn.size
	}
	if len(tensors) != 7 || total != 3350 {
		t.Fatalf("fixture is %d bytes in %d tensors, want 3350 in 7", total, len(tensors))
	}
	path := filepath.Join(t.TempDir(), "model.safetensors")
	if err := safetensors.WriteFile(path, tensors, nil); err != nil {
		t.Fatal(err)
	}
	return path
}

// writeUnion writes a measured union file and returns its path.
func writeUnion(t *testing.T, name, source string, rows int, distinct float64) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	data := fmt.Sprintf(`{"version": 1, "source": %q, "group": "experts", "rows": %d, "distinct": %v}`, source, rows, distinct)
	if err := os.WriteFile(path, []byte(data), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

// fixtureArgs returns the flags naming the fixture shape and checkpoint
// and a record of 200 GB/s.
func fixtureArgs(t *testing.T) []string {
	t.Helper()
	return []string{
		"-shape", "testdata/shape.json",
		"-checkpoint", writeCheckpoint(t),
		"-record", writeRecord(t, t.TempDir(), "record.json", testRecord(200)),
	}
}

// runOK runs the command and returns its standard output.
func runOK(t *testing.T, args ...string) string {
	t.Helper()
	var stdout, stderr bytes.Buffer
	if err := run(args, &stdout, &stderr); err != nil {
		t.Fatalf("run %v: %v\n%s", args, err, stderr.String())
	}
	return stdout.String()
}

// runErr runs the command, which must fail and print nothing on standard
// output, and returns its error.
func runErr(t *testing.T, args ...string) error {
	t.Helper()
	var stdout, stderr bytes.Buffer
	err := run(args, &stdout, &stderr)
	if err == nil {
		t.Fatalf("run %v succeeded:\n%s", args, stdout.String())
	}
	if stdout.Len() != 0 {
		t.Errorf("run %v failed with %v and still printed:\n%s", args, err, stdout.String())
	}
	return err
}

func decodeReport(t *testing.T, out string) *modelceiling.Report {
	t.Helper()
	rep, err := modelceiling.DecodeReport([]byte(out))
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	return rep
}

func TestRunText(t *testing.T) {
	got := runOK(t, append(fixtureArgs(t), "-batch", "1,2", "-context", "0,10")...)
	want, err := os.ReadFile("testdata/text.golden")
	if err != nil {
		t.Fatal(err)
	}
	if got != string(want) {
		t.Errorf("output differs from testdata/text.golden:\n%s\nwant:\n%s", got, want)
	}
	// The golden file is not the only witness: these are the fixture's
	// numbers as the plan of the fixture derives them.
	for _, re := range []string{
		`(?m)^checkpoint: 7 tensors, 3350 bytes; matched 3300 bytes; unread 50 bytes in 1 tensors$`,
		`(?m)^group attention: dense, op gemm, 1 tensors, 1000 bytes$`,
		`(?m)^group experts: experts, op moe, 4 tensors, 2000 bytes$`,
		`(?m)^group head: head, op lm_head, 1 tensors, 300 bytes$`,
		`(?m)^read ceiling 200\.0 GB/s \(device, NVIDIA GB10 sm_121, record of host-a 2026-11-10 0123456789abcdef0123456789abcdef01234567\)$`,
		`(?m)^\s*1\s+0\s+expected\s+2000\s+2000\s+300\s+0\s+4300\s+4300\.0\s+`,
		`(?m)^\s*1\s+10\s+expected\s+2000\s+2000\s+300\s+640\s+4940\s+4940\.0\s+`,
		`(?m)^\s*2\s+0\s+expected\s+2000\s+3000\s+300\s+0\s+5300\s+2650\.0\s+`,
		`(?m)^\s*2\s+10\s+expected\s+2000\s+3000\s+300\s+1280\s+6580\s+3290\.0\s+`,
	} {
		if !regexp.MustCompile(re).MatchString(got) {
			t.Errorf("output does not match %s:\n%s", re, got)
		}
	}
	if strings.Contains(got, "measured") || strings.Contains(got, "speculative") {
		t.Errorf("output mentions a measured union or speculative decoding that was not asked for:\n%s", got)
	}
}

func TestRunJSON(t *testing.T) {
	out := runOK(t, append(fixtureArgs(t), "-batch", "1,2", "-context", "0,10", "-json")...)
	rep := decodeReport(t, out)
	var steps []uint64
	for _, row := range rep.Rows {
		steps = append(steps, row.StepBytes)
	}
	if fmt.Sprint(steps) != "[4300 4940 5300 6580]" {
		t.Errorf("step bytes = %v, want [4300 4940 5300 6580]", steps)
	}
	if rep.Model != "constructed-moe" || rep.Bytes != 3350 || rep.UnreadBytes != 50 || rep.Record.Host != "host-a" {
		t.Errorf("report = %+v", rep)
	}
	again, err := rep.Encode()
	if err != nil {
		t.Fatal(err)
	}
	if string(again) != out {
		t.Errorf("report does not encode to what was written:\n%s\nwritten:\n%s", again, out)
	}
}

func TestRunRecordSelection(t *testing.T) {
	args := []string{"-shape", "testdata/shape.json", "-checkpoint", writeCheckpoint(t), "-json"}
	run := func(extra ...string) []string { return append(args[:len(args):len(args)], extra...) }

	dir := t.TempDir()
	t.Setenv(diag.BandwidthRecordEnv, dir)
	err := runErr(t, run()...)
	if !strings.Contains(err.Error(), "streamceiling") {
		t.Errorf("with no record: %v, want an error naming streamceiling", err)
	}

	a := testRecord(100)
	a.Device = "NVIDIA A"
	a.Date = a.Date.AddDate(0, 0, 1)
	writeRecord(t, dir, "a.json", a)
	rep := decodeReport(t, runOK(t, run()...))
	if rep.Record.GBps != 100 || rep.Rows[0].FloorNs != 4300.0/100 {
		t.Errorf("with one record: %v GB/s, floor %v ns, want 100 and 43", rep.Record.GBps, rep.Rows[0].FloorNs)
	}

	// A record at the other residency is not a candidate.
	other := testRecord(50)
	other.Residency = diag.HostPageTableResident
	writeRecord(t, dir, "other.json", other)
	if rep := decodeReport(t, runOK(t, run()...)); rep.Record.GBps != 100 {
		t.Errorf("with one device-resident record and one other: %v GB/s, want 100", rep.Record.GBps)
	}

	b := testRecord(200)
	b.Device = "NVIDIA B"
	writeRecord(t, dir, "b.json", b)
	err = runErr(t, run()...)
	for _, want := range []string{"-record", "-device", "NVIDIA A on host-a, 2026-11-11", "NVIDIA B on host-a, 2026-11-10"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("with two records: %v, want an error containing %q", err, want)
		}
	}

	// The older record is the one for the device asked for.
	rep = decodeReport(t, runOK(t, run("-device", "NVIDIA B")...))
	if rep.Record.GBps != 200 || rep.Rows[0].FloorNs != 4300.0/200 {
		t.Errorf("-device 'NVIDIA B': %v GB/s, floor %v ns, want 200 and 21.5", rep.Record.GBps, rep.Rows[0].FloorNs)
	}
	rep = decodeReport(t, runOK(t, run("-device", "NVIDIA B", "-host", "host-a")...))
	if rep.Record.GBps != 200 {
		t.Errorf("-device 'NVIDIA B' -host host-a: %v GB/s, want 200", rep.Record.GBps)
	}
	for _, tt := range []struct {
		name string
		args []string
		want string
	}{
		{"unknown device", []string{"-device", "NVIDIA C"}, `device "NVIDIA C"`},
		{"other host", []string{"-device", "NVIDIA B", "-host", "host-b"}, `host "host-b"`},
		{"host without device", []string{"-host", "host-a"}, "-host needs -device"},
		{"record with device", []string{"-record", filepath.Join(dir, "b.json"), "-device", "NVIDIA B"}, "-record names the record"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if err := runErr(t, run(tt.args...)...); !strings.Contains(err.Error(), tt.want) {
				t.Errorf("error %v, want one containing %q", err, tt.want)
			}
		})
	}
}

func TestRunErrors(t *testing.T) {
	fixture := fixtureArgs(t)
	with := func(extra ...string) []string { return append(fixture[:len(fixture):len(fixture)], extra...) }
	speculative := func(extra ...string) []string { return with(append([]string{"-context", "10"}, extra...)...) }
	for _, tt := range []struct {
		name  string
		args  []string
		want  []string
		usage bool
	}{
		{"no shape", fixture[2:], []string{"-shape is required"}, true},
		{"no checkpoint", append(fixture[:2:2], fixture[4:]...), []string{"-checkpoint is required"}, true},
		{"bad batch", with("-batch", "1,two"), []string{`-batch "1,two"`}, true},
		{"batch zero", with("-batch", "0"), []string{"batch 0"}, false},
		{"extra argument", with("capture.pprof"), []string{"unexpected argument"}, true},
		{"two speculative flags missing", speculative("-drafts", "4", "-accepted", "2"),
			[]string{"-accepted-includes-bonus", "-draft-bytes-per-token"}, true},
		// Zero would be a valid cost for the draft model; it is still
		// not assumed.
		{"draft bytes missing", speculative("-drafts", "4", "-accepted", "2", "-accepted-includes-bonus", "yes"),
			[]string{"-draft-bytes-per-token"}, true},
		{"bonus statement missing", speculative("-drafts", "4", "-accepted", "2", "-draft-bytes-per-token", "0"),
			[]string{"-accepted-includes-bonus"}, true},
		{"drafts missing", speculative("-accepted", "2", "-accepted-includes-bonus", "yes", "-draft-bytes-per-token", "0"),
			[]string{"-drafts"}, true},
		{"bonus maybe", speculative("-drafts", "4", "-accepted", "2", "-accepted-includes-bonus", "maybe", "-draft-bytes-per-token", "0"),
			[]string{`-accepted-includes-bonus "maybe"`}, true},
		{"two batch sizes", speculative("-drafts", "4", "-accepted", "2", "-accepted-includes-bonus", "yes", "-draft-bytes-per-token", "0", "-batch", "1,2"),
			[]string{"one -batch value"}, true},
		{"accepted out of range", speculative("-drafts", "4", "-accepted", "6", "-accepted-includes-bonus", "yes", "-draft-bytes-per-token", "0"),
			[]string{"outside (0, 5]"}, false},
		{"missing union file", with("-batch", "2", "-union", filepath.Join(t.TempDir(), "absent.json")),
			[]string{"absent.json"}, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			err := runErr(t, tt.args...)
			for _, want := range tt.want {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("error %v, want one containing %q", err, want)
				}
			}
			var ue *usageError
			if errors.As(err, &ue) != tt.usage {
				t.Errorf("error %v: usage error = %v, want %v", err, !tt.usage, tt.usage)
			}
		})
	}
	// A partial set names only what is missing.
	err := runErr(t, speculative("-drafts", "4", "-accepted", "2", "-accepted-includes-bonus", "yes")...)
	if strings.Contains(err.Error(), "-drafts") || strings.Contains(err.Error(), "-accepted") {
		t.Errorf("error %v names a flag that was given", err)
	}
}

func TestRunSpeculativeText(t *testing.T) {
	args := append(fixtureArgs(t), "-batch", "1", "-context", "10",
		"-drafts", "4", "-accepted", "2", "-accepted-includes-bonus", "yes", "-draft-bytes-per-token", "0")
	out := runOK(t, args...)
	var line string
	for _, l := range strings.Split(out, "\n") {
		if strings.HasPrefix(l, "speculative:") {
			line = l
		}
	}
	for _, want := range []string{"drafts 4", "accepted 2", "includes bonus token: yes", "emitted 2", "draft 0 bytes per drafted token", "0 draft bytes per step"} {
		if !strings.Contains(line, want) {
			t.Errorf("speculative line %q lacks %q; output:\n%s", line, want, out)
		}
	}
	if !regexp.MustCompile(`(?m)^\s*1\s+10\s+expected\s+2000\s+3750\s+300\s+2560\s+8610\s+4305\.0\s+`).MatchString(out) {
		t.Errorf("output lacks the row of 8610 step bytes and 4305 bytes per token:\n%s", out)
	}

	out = runOK(t, append(args, "-json")...)
	var raw struct {
		Rows []struct {
			FloorNs     float64                    `json:"floor_ns"`
			Speculative map[string]json.RawMessage `json:"speculative"`
		} `json:"rows"`
	}
	if err := json.Unmarshal([]byte(out), &raw); err != nil {
		t.Fatal(err)
	}
	if len(raw.Rows) != 1 {
		t.Fatalf("%d rows, want 1:\n%s", len(raw.Rows), out)
	}
	if got, ok := raw.Rows[0].Speculative["draft_bytes_per_token"]; !ok || string(got) != "0" {
		t.Errorf("rows[0].speculative.draft_bytes_per_token = %s, present %v, want 0 and present", got, ok)
	}
	if got := raw.Rows[0].FloorNs; got != 43.05 {
		t.Errorf("rows[0].floor_ns = %v, want 43.05", got)
	}

	// The same step with the bonus token excluded and a draft model that
	// reads 500 bytes per token.
	out = runOK(t, append(fixtureArgs(t), "-batch", "1", "-context", "10",
		"-drafts", "4", "-accepted", "2", "-accepted-includes-bonus", "no", "-draft-bytes-per-token", "500")...)
	want := "speculative: drafts 4, accepted 2 (includes bonus token: no), emitted 3 per sequence, draft 500 bytes per drafted token (stated), 2000 draft bytes per step\n"
	if !strings.Contains(out, want) {
		t.Errorf("output lacks %q:\n%s", want, out)
	}
}

func TestRunUnionFiles(t *testing.T) {
	union := writeUnion(t, "experts-2.json", "constructed union of two rows", 2, 2.5)
	args := append(fixtureArgs(t), "-batch", "1,2", "-union", union)
	out := runOK(t, args...)
	if !strings.Contains(out, "measured union: group experts, 2 rows, 2.5 distinct experts (constructed union of two rows)\n") {
		t.Errorf("output does not name the union file's group, rows, distinct experts and source:\n%s", out)
	}
	rep := decodeReport(t, runOK(t, append(args, "-json")...))
	var got []string
	for _, row := range rep.Rows {
		got = append(got, fmt.Sprintf("%d %s %d", row.Batch, row.Union, row.StepBytes))
	}
	if want := "1 expected 4300, 2 expected 5300, 2 measured 4800"; strings.Join(got, ", ") != want {
		t.Errorf("rows = %s, want %s", strings.Join(got, ", "), want)
	}
	if !regexp.MustCompile(`(?m)^\s*2\s+0\s+measured\s+2000\s+2500\s+300\s+0\s+4800\s+2400\.0\s+`).MatchString(out) {
		t.Errorf("output lacks the measured row of 4800 step bytes:\n%s", out)
	}

	// Two files, one per number of rows, are both used.
	one := writeUnion(t, "experts-1.json", "constructed union of one row", 1, 2)
	rep = decodeReport(t, runOK(t, append(args, "-union", one, "-json")...))
	if len(rep.Rows) != 4 || rep.Rows[1].Union != modelceiling.UnionMeasured || rep.Rows[1].StepBytes != 4300 {
		t.Errorf("with a union for each batch size: rows %+v, want 4 with a measured batch 1 row of 4300", rep.Rows)
	}

	again := writeUnion(t, "experts-2-again.json", "constructed union of two rows, again", 2, 3)
	if err := runErr(t, append(args, "-union", again)...); !strings.Contains(err.Error(), "two measurements") {
		t.Errorf("with two files for (experts, 2): %v, want an error about two measurements", err)
	}
	bad := filepath.Join(t.TempDir(), "bad.json")
	if err := os.WriteFile(bad, []byte(`{"version": 1, "group": "experts", "rows": 2, "distinct": 2.5}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := runErr(t, append(fixtureArgs(t), "-batch", "2", "-union", bad)...); !strings.Contains(err.Error(), "bad.json") || !strings.Contains(err.Error(), "no source") {
		t.Errorf("with a union file that has no source: %v, want an error naming the file and the source", err)
	}
}

func TestRunHelp(t *testing.T) {
	var stdout, stderr bytes.Buffer
	if code := Run([]string{"-shape"}); code != 2 {
		t.Errorf("Run with a flag missing its value = %d, want 2", code)
	}
	if code := Run([]string{"-checkpoint", "model.safetensors"}); code != 2 {
		t.Errorf("Run without -shape = %d, want 2", code)
	}
	if code := Run([]string{"-shape", "testdata/absent.json", "-checkpoint", "model.safetensors"}); code != 1 {
		t.Errorf("Run with a missing shape file = %d, want 1", code)
	}
	err := run([]string{"-h"}, &stdout, &stderr)
	if !strings.Contains(stderr.String(), "usage: modelceiling -shape") || stdout.Len() != 0 {
		t.Errorf("run -h = %v, printed %q and %q", err, stdout.String(), stderr.String())
	}
}
