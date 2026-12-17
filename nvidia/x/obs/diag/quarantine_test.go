package diag

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

// quarantineFakeEnv makes the test binary a fake quarantine child that acts
// out one behavior instead of touching a GPU.
const quarantineFakeEnv = "DIAG_QUARANTINE_FAKE"

// quarantineFixture is a launch of kernel(in, out, n) over two
// allocations: in, 8 bytes, alone in allocation 0; out, 16 bytes, at the
// start of allocation 1, followed by 8 bytes of slack.
func quarantineFixture(t testing.TB) QuarantineSpec {
	t.Helper()
	s, err := newQuarantineFixture()
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func newQuarantineFixture() (QuarantineSpec, error) {
	raw := make([]byte, 64)
	copy(raw, []byte{0x7f, 'E', 'L', 'F', 2, 1, 1})
	binary.LittleEndian.PutUint16(raw[16:], 2)
	binary.LittleEndian.PutUint16(raw[18:], 190)
	binary.LittleEndian.PutUint32(raw[20:], 1)
	binary.LittleEndian.PutUint16(raw[52:], 64)
	binary.LittleEndian.PutUint16(raw[58:], 64)
	schema, err := kernel.NewSchema(
		kernel.Param{Name: "in", IsPointer: true},
		kernel.Param{Name: "out", IsPointer: true},
		kernel.Param{Name: "n", Type: "u32"},
	)
	if err != nil {
		return QuarantineSpec{}, err
	}
	a, err := kernel.NewArtifact(kernel.KindCUBIN, raw, "kernel", schema, "sm_121")
	if err != nil {
		return QuarantineSpec{}, err
	}
	in := make([]byte, 8)
	binary.LittleEndian.PutUint32(in[0:], math.Float32bits(1))
	binary.LittleEndian.PutUint32(in[4:], math.Float32bits(2))
	ref := make([]byte, 16)
	for i := range 4 {
		binary.LittleEndian.PutUint32(ref[4*i:], math.Float32bits(float32(i+1)))
	}
	return QuarantineSpec{
		Launch: &ReproLaunch{
			Version: 1, ID: "q", Artifact: a,
			Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{4, 1, 1},
			Arguments: []Argument{
				{Name: "in", Buffer: true, Address: 0x1000, Size: 8},
				{Name: "out", Buffer: true, Address: 0x2000, Size: 16},
				{Name: "n", Value: []byte{4, 0, 0, 0}},
			},
			Allocations: []ReproAllocation{
				{Address: 0x1000, Data: in},
				{Address: 0x2000, Data: make([]byte, 24)},
			},
		},
		Outputs:   []string{"out"},
		Reference: map[string][]byte{"out": ref},
		Deadline:  time.Second,
	}, nil
}

const (
	testFill  = 0x7fc12345
	testGuard = 8
)

// written returns the guarded allocations before a launch and those a
// kernel that writes the reference into out would leave.
func written(s QuarantineSpec) (before, after [][]byte) {
	guard := bytes.Repeat([]byte{0xa5}, testGuard)
	before = guarded(s.prefill(testFill), guard)
	after = [][]byte{bytes.Clone(before[0]), bytes.Clone(before[1])}
	copy(after[1][testGuard:], s.Reference["out"])
	return before, after
}

func TestQuarantineClassify(t *testing.T) {
	const g = testGuard
	for _, tt := range []struct {
		name   string
		change func(after [][]byte)
		want   string
		check  func(*testing.T, *QuarantineVerdict)
	}{
		{"pass", func([][]byte) {}, QuarantinePass, nil},
		{"unwritten", func(a [][]byte) {
			binary.LittleEndian.PutUint32(a[1][g+8:], testFill)
			binary.LittleEndian.PutUint32(a[1][g+12:], testFill)
		}, QuarantineUnwritten, func(t *testing.T, v *QuarantineVerdict) {
			if v.UnwrittenElements != 2 || len(v.Unwritten) != 1 || v.Unwritten[0] != (QuarantineRange{"out", 2, 4}) {
				t.Errorf("unwritten = %d %+v, want 2 [out 2 4]", v.UnwrittenElements, v.Unwritten)
			}
		}},
		{"mismatch", func(a [][]byte) { a[1][g+4] ^= 1 }, QuarantineMismatch, func(t *testing.T, v *QuarantineVerdict) {
			if v.MismatchElements != 1 || v.Mismatches[0].Index != 1 {
				t.Errorf("mismatches = %d %+v, want one at 1", v.MismatchElements, v.Mismatches)
			}
		}},
		{"mismatch in last element", func(a [][]byte) { a[1][g+12] ^= 1 }, QuarantineMismatch, nil},
		{"canonical NaN is written", func(a [][]byte) { binary.LittleEndian.PutUint32(a[1][g:], 0x7fffffff) }, QuarantineMismatch, nil},
		{"slack", func(a [][]byte) { a[1][g+16] = 9 }, QuarantineOutOfBounds, func(t *testing.T, v *QuarantineVerdict) {
			if v.OutOfBoundsBytes != 1 || v.OutOfBounds[0] != (QuarantineSpan{1, 16, 1}) {
				t.Errorf("out of bounds = %d %+v, want [1 16 1]", v.OutOfBoundsBytes, v.OutOfBounds)
			}
		}},
		{"guard after the second allocation", func(a [][]byte) { a[1][g+24] ^= 1 }, QuarantineOutOfBounds, func(t *testing.T, v *QuarantineVerdict) {
			if v.OutOfBounds[0] != (QuarantineSpan{1, 24, 1}) {
				t.Errorf("out of bounds = %+v, want [1 24 1]", v.OutOfBounds)
			}
		}},
		{"guard before the second allocation", func(a [][]byte) { a[1][g-1] ^= 1 }, QuarantineOutOfBounds, func(t *testing.T, v *QuarantineVerdict) {
			if v.OutOfBounds[0] != (QuarantineSpan{1, -1, 1}) {
				t.Errorf("out of bounds = %+v, want [1 -1 1]", v.OutOfBounds)
			}
		}},
		{"input", func(a [][]byte) { a[0][g] = 9 }, QuarantineOutOfBounds, func(t *testing.T, v *QuarantineVerdict) {
			if v.OutOfBounds[0] != (QuarantineSpan{0, 0, 1}) {
				t.Errorf("out of bounds = %+v, want [0 0 1]", v.OutOfBounds)
			}
		}},
		{"guard before the first allocation", func(a [][]byte) { a[0][0] ^= 1 }, QuarantineOutOfBounds, nil},
		{"out of bounds outranks unwritten", func(a [][]byte) {
			a[1][g+23] = 1
			binary.LittleEndian.PutUint32(a[1][g:], testFill)
		}, QuarantineOutOfBounds, nil},
		{"unwritten outranks mismatch", func(a [][]byte) {
			a[1][g+4] ^= 1
			binary.LittleEndian.PutUint32(a[1][g:], testFill)
		}, QuarantineUnwritten, nil},
	} {
		t.Run(tt.name, func(t *testing.T) {
			s := quarantineFixture(t)
			before, after := written(s)
			tt.change(after)
			var v QuarantineVerdict
			s.classify(before, after, g, testFill, &v)
			if v.Verdict != tt.want {
				t.Fatalf("verdict = %q (%s), want %q", v.Verdict, v.Reason, tt.want)
			}
			if tt.check != nil {
				tt.check(t, &v)
			}
		})
	}
}

func TestQuarantinePrefill(t *testing.T) {
	s := quarantineFixture(t)
	data := s.prefill(testFill)
	for i := 0; i < 16; i += 4 {
		if got := binary.LittleEndian.Uint32(data[1][i:]); got != testFill {
			t.Errorf("out byte %d = %#x, want fill", i, got)
		}
	}
	if got := math.Float32frombits(binary.LittleEndian.Uint32(data[0][4:])); got != 2 {
		t.Errorf("input element 1 = %v, want 2", got)
	}
	if s.Launch.Allocations[1].Data[0] != 0 {
		t.Error("prefill wrote into the launch's own allocation")
	}
}

func TestQuarantineChooseFill(t *testing.T) {
	s := quarantineFixture(t)
	seen := make(map[uint32]bool)
	for range 32 {
		f, err := s.chooseFill()
		if err != nil {
			t.Fatal(err)
		}
		if !math.IsNaN(float64(math.Float32frombits(f))) || f == 0x7fffffff {
			t.Fatalf("fill %#x is not a noncanonical NaN", f)
		}
		seen[f] = true
	}
	if len(seen) < 16 {
		t.Errorf("%d distinct fills in 32 draws; want a per-run random fill", len(seen))
	}
	// A reference that holds every candidate fill leaves none to choose.
	all := make([]byte, 4<<22)
	for i := range 1 << 22 {
		binary.LittleEndian.PutUint32(all[4*i:], 0x7fc00000|uint32(i))
	}
	s.Reference["out"] = all
	if _, err := s.chooseFill(); err == nil {
		t.Error("chose a fill the reference contains")
	}
}

func TestQuarantineSpecRefusals(t *testing.T) {
	for _, tt := range []struct {
		name   string
		change func(*QuarantineSpec)
		want   string
	}{
		{"no deadline", func(s *QuarantineSpec) { s.Deadline = 0 }, "deadline"},
		{"no outputs", func(s *QuarantineSpec) { s.Outputs = nil }, "no outputs"},
		{"scalar output", func(s *QuarantineSpec) {
			s.Outputs = []string{"n"}
			s.Reference = map[string][]byte{"n": make([]byte, 4)}
		}, "not a buffer"},
		{"missing reference", func(s *QuarantineSpec) { s.Reference = map[string][]byte{"in": nil} }, "reference for out"},
		{"extra reference", func(s *QuarantineSpec) { s.Reference["in"] = make([]byte, 8) }, "exactly the outputs"},
		{"short reference", func(s *QuarantineSpec) { s.Reference["out"] = s.Reference["out"][:12] }, "reference for out"},
		{"ragged output", func(s *QuarantineSpec) {
			s.Launch.Arguments[1].Size = 14
			s.Reference["out"] = make([]byte, 14)
		}, "multiple of 4"},
		{"overlapping outputs", func(s *QuarantineSpec) {
			s.Launch.Arguments[0] = Argument{Name: "in", Buffer: true, Address: 0x2004, Size: 8}
			s.Outputs = []string{"in", "out"}
			s.Reference["in"] = make([]byte, 8)
		}, "overlaps"},
		{"invalid launch", func(s *QuarantineSpec) { s.Launch.Block[0] = 0 }, "zero launch dimension"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			s := quarantineFixture(t)
			tt.change(&s)
			_, err := Quarantine(context.Background(), s, QuarantineConfig{Command: []string{"/nonexistent"}})
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("Quarantine error = %v, want one containing %q", err, tt.want)
			}
		})
	}
}

// fakeQuarantineChild acts out the behavior named by quarantineFakeEnv. It
// rebuilds the fixture to know where out is and what it should hold, since
// the request carries neither.
func fakeQuarantineChild(mode string) {
	reportPath, outputPath := os.Getenv(quarantineReportEnv), os.Getenv(quarantineOutputEnv)
	request := os.Getenv(quarantineRequestEnv)
	req, err := readRequest(request)
	if err != nil {
		os.Exit(4)
	}
	s, err := newQuarantineFixture()
	if err != nil {
		os.Exit(4)
	}
	g := len(req.Guard)
	var before, after [][]byte
	for _, a := range req.Launch.Allocations {
		before = append(before, guarded([][]byte{a.Data}, req.Guard)[0])
		after = append(after, guarded([][]byte{a.Data}, req.Guard)[0])
	}
	copy(after[1][g:], s.Reference["out"])
	rep := &quarantineReport{Version: 1, Nonce: req.Nonce, LaunchID: req.Launch.ID, PID: os.Getpid(), Status: childCompleted}
	finish := func() {
		h := sha256.New()
		for _, b := range after {
			h.Write(b)
			rep.OutputBytes += len(b)
		}
		rep.OutputSHA256 = hex.EncodeToString(h.Sum(nil))
		writeOutput(outputPath, after)
		writeReport(reportPath, rep)
		os.Exit(0)
	}
	raw := func(b string) {
		os.WriteFile(reportPath, []byte(b), 0o600)
		os.Exit(0)
	}
	sanitized := strings.Contains(request, "sanitizer-")
	switch mode {
	case "pass":
	case "skip-half":
		copy(after[1][g+8:g+16], before[1][g+8:g+16])
	case "oob-guard":
		after[1][len(after[1])-1] ^= 1
	case "hang":
		select {}
	case "pid-hang":
		writeFakePID()
		select {}
	case "crash":
		os.Exit(3)
	case "garbage":
		raw("{")
	case "nonce":
		rep.Nonce = "0123"
	case "launch-id":
		rep.LaunchID = "other"
	case "trailing":
		b, _ := json.Marshal(rep)
		raw(string(b) + " {}")
	case "unknown-field":
		b, _ := json.Marshal(rep)
		raw(strings.Replace(string(b), "{", `{"Verdict":"pass",`, 1))
	case "unknown-status":
		rep.Status = "great"
	case "late-crash":
		writeOutput(outputPath, after)
		writeReport(reportPath, rep)
		os.Exit(1)
	case "child-deadline":
		rep.Status = childDeadline
		writeReport(reportPath, rep)
		os.Exit(0)
	case "short-output":
		after[1] = after[1][:len(after[1])-1]
	case "bad-digest":
		h := sha256.New()
		for _, b := range after {
			h.Write(b)
			rep.OutputBytes += len(b)
		}
		rep.OutputSHA256 = hex.EncodeToString(h.Sum(nil))
		after[1][g] ^= 1
		writeOutput(outputPath, after)
		writeReport(reportPath, rep)
		os.Exit(0)
	case "no-output":
		writeReport(reportPath, rep)
		os.Exit(0)
	case "sanitize-mismatch":
		if sanitized {
			after[1][g] ^= 1
		}
	case "sanitize-deadline":
		if sanitized {
			rep.Status = childDeadline
			writeReport(reportPath, rep)
			os.Exit(0)
		}
	case "sanitize-crash":
		if sanitized {
			os.Exit(3)
		}
	case "sanitize-hang":
		if sanitized {
			select {}
		}
	case "sanitize-nolease":
		if sanitized {
			rep.Status = childNoLease
			writeReport(reportPath, rep)
			os.Exit(0)
		}
	default:
		if f := fakeQuarantineModes[mode]; f != nil {
			f()
		}
	}
	finish()
}

// fakeQuarantineModes holds the fake child behaviors only some systems have.
var fakeQuarantineModes = map[string]func(){}

// writeFakePID records the fake child's process ID for the test to find.
func writeFakePID() {
	path := os.Getenv(quarantinePIDFileEnv)
	if err := os.WriteFile(path+".tmp", []byte(strconv.Itoa(os.Getpid())), 0o600); err != nil {
		os.Exit(4)
	}
	if err := os.Rename(path+".tmp", path); err != nil {
		os.Exit(4)
	}
}

// Environment variables of the quarantine tests' helper processes.
const (
	// quarantinePIDFileEnv names the file a fake child writes its process ID to.
	quarantinePIDFileEnv = "QUARANTINE_TEST_PIDFILE"

	// quarantineWorkerEnv makes the test binary a worker: a process that
	// quarantines the fake child the variable names and then exits.
	quarantineWorkerEnv = "QUARANTINE_TEST_WORKER"

	// quarantineWorkerWrapEnv makes the worker start its child under a
	// shell ("shell") or start a sleep in its place ("sleep").
	quarantineWorkerWrapEnv = "QUARANTINE_TEST_WORKER_WRAP"

	// quarantineWorkerDirEnv names the worker's [QuarantineConfig.Dir].
	quarantineWorkerDirEnv = "QUARANTINE_TEST_WORKER_DIR"

	// quarantineWorkerSpecEnv names a file holding the [QuarantineSpec]
	// the worker quarantines for real, in place of a fake child.
	quarantineWorkerSpecEnv = "QUARANTINE_TEST_WORKER_SPEC"
)

// quarantineWorker quarantines a fake child acting out mode, or the spec
// in the file quarantineWorkerSpecEnv names, the way a program using this
// package would, so that a test can kill the worker and see what becomes
// of the child.
func quarantineWorker(mode string) {
	exe, err := os.Executable()
	if err != nil {
		os.Exit(4)
	}
	cfg := QuarantineConfig{Command: []string{exe}, Dir: os.Getenv(quarantineWorkerDirEnv)}
	var spec QuarantineSpec
	if path := os.Getenv(quarantineWorkerSpecEnv); path != "" {
		b, err := os.ReadFile(path)
		if err != nil || json.Unmarshal(b, &spec) != nil {
			os.Exit(4)
		}
	} else {
		if spec, err = newQuarantineFixture(); err != nil {
			os.Exit(4)
		}
		spec.Deadline = time.Minute
		cfg.Env = []string{quarantineFakeEnv + "=" + mode}
	}
	switch os.Getenv(quarantineWorkerWrapEnv) {
	case "shell":
		cfg.Command = []string{"/bin/sh", "-c", `"$0" & wait`, exe}
	case "sleep":
		// The process the worker starts, which is never a child of ours.
		cfg.Command = []string{"/bin/sh", "-c", `echo $$ >"$0.tmp" && mv "$0.tmp" "$0" && exec sleep 600`, os.Getenv(quarantinePIDFileEnv)}
	}
	if mode == "pid-syscall" {
		cfg.Env = append(cfg.Env, "GOMAXPROCS=1")
	}
	Quarantine(context.Background(), spec, cfg)
	os.Exit(4)
}

func runFake(t *testing.T, mode string, cfg QuarantineConfig) *QuarantineVerdict {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	cfg.Command = []string{exe}
	cfg.Env = append(cfg.Env, quarantineFakeEnv+"="+mode)
	if cfg.Dir == "" {
		cfg.Dir = t.TempDir()
	}
	v, err := Quarantine(context.Background(), quarantineFixture(t), cfg)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

func TestQuarantineChildVerdicts(t *testing.T) {
	for _, tt := range []struct {
		mode, want string
		reason     string
	}{
		{"pass", QuarantinePass, ""},
		{"skip-half", QuarantineUnwritten, "2 output elements"},
		{"oob-guard", QuarantineOutOfBounds, "1 bytes outside"},
		{"crash", QuarantineFault, "without a valid report"},
		{"garbage", QuarantineFault, "decode report"},
		{"nonce", QuarantineFault, "another request"},
		{"launch-id", QuarantineFault, "another request"},
		{"trailing", QuarantineFault, "trailing data"},
		{"unknown-field", QuarantineFault, "unknown field"},
		{"unknown-status", QuarantineFault, "unknown status"},
		{"late-crash", QuarantineFault, "then exited"},
		{"child-deadline", QuarantineDeadline, ""},
		{"short-output", QuarantineFault, "child output"},
		{"bad-digest", QuarantineFault, "digest"},
		{"no-output", QuarantineFault, "child output"},
	} {
		t.Run(tt.mode, func(t *testing.T) {
			v := runFake(t, tt.mode, QuarantineConfig{})
			if v.Verdict != tt.want || !strings.Contains(v.Reason, tt.reason) {
				t.Fatalf("verdict = %q (%s), want %q containing %q", v.Verdict, v.Reason, tt.want, tt.reason)
			}
			if v.OK() != (tt.want == QuarantinePass) {
				t.Errorf("OK() = %v", v.OK())
			}
		})
	}
}

// TestQuarantineRequestHoldsNoReference checks that the child cannot learn
// what its output should be: the request carries the launch, prefilled,
// and nothing about outputs or reference bytes.
func TestQuarantineRequestHoldsNoReference(t *testing.T) {
	dir := t.TempDir()
	runFake(t, "pass", QuarantineConfig{Dir: dir})
	b, err := os.ReadFile(filepath.Join(dir, "launch.request.json"))
	if err != nil {
		t.Fatal(err)
	}
	ref := quarantineFixture(t).Reference["out"]
	for _, needle := range []string{base64.StdEncoding.EncodeToString(ref), `"Reference"`, `"Outputs"`} {
		if strings.Contains(string(b), needle) {
			t.Errorf("request contains %s", needle)
		}
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(b, &fields); err != nil {
		t.Fatal(err)
	}
	for k := range fields {
		switch k {
		case "Version", "Nonce", "Launch", "Guard", "Deadline":
		default:
			t.Errorf("request has field %q", k)
		}
	}
}

func TestQuarantineKillsHungChild(t *testing.T) {
	start := time.Now()
	done := make(chan *QuarantineVerdict, 1)
	go func() { done <- runFake(t, "hang", QuarantineConfig{Startup: 500 * time.Millisecond}) }()
	select {
	case v := <-done:
		if v.Verdict != QuarantineDeadline || !v.Killed {
			t.Fatalf("verdict = %q killed=%v (%s), want deadline, killed", v.Verdict, v.Killed, v.Reason)
		}
	case <-time.After(30 * time.Second):
		t.Fatal("parent did not kill a child past its deadline")
	}
	if d := time.Since(start); d > 20*time.Second {
		t.Errorf("kill took %v", d)
	}
}

func TestQuarantineMissingSanitizer(t *testing.T) {
	v := runFake(t, "pass", QuarantineConfig{
		Sanitizers:    []Tool{Memcheck},
		SanitizerPath: filepath.Join(t.TempDir(), "compute-sanitizer"),
	})
	if v.Verdict != QuarantinePass || v.OK() {
		t.Fatalf("verdict = %q OK=%v (%s), want pass but not OK", v.Verdict, v.OK(), v.Reason)
	}
	if len(v.Sanitizers) != 1 || v.Sanitizers[0].Ran || v.Sanitizers[0].Reason == "" {
		t.Fatalf("sanitizers = %+v, want one that did not run, with a reason", v.Sanitizers)
	}
}

// TestQuarantineNoLease runs the real child, which must refuse before
// touching a GPU when no ancestor holds the gpu-lock lease.
func TestQuarantineNoLease(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	v, err := Quarantine(context.Background(), quarantineFixture(t), QuarantineConfig{
		Command: []string{exe},
		Env:     []string{"GPU_LOCK_HELD=", "GPU_LOCKDIR=" + t.TempDir()},
		Dir:     t.TempDir(),
	})
	if err != nil {
		t.Fatal(err)
	}
	if v.Verdict != QuarantineNoLease {
		t.Fatalf("verdict = %q (%s), want no-lease", v.Verdict, v.Reason)
	}
	if v.PID == 0 || v.PID == os.Getpid() {
		t.Errorf("PID = %d, want the child's", v.PID)
	}
}

// TestQuarantineSanitizerPasses runs the fake child under the
// compute-sanitizer fixture, which runs it and leaves a given report. The
// launch under the tool is judged like the first one: a child that
// misbehaves only there must not leave the verdict a pass.
func TestQuarantineSanitizerPasses(t *testing.T) {
	tool := fixtureTool(t)
	for _, tt := range []struct {
		name, mode, report string
		verdict            string
		ran, defect, ok    bool
	}{
		{"clean", "pass", cleanReport, QuarantinePass, true, false, true},
		{"errors", "pass", errorReport, QuarantineSanitizer, true, true, false},
		{"no report", "pass", "", QuarantinePass, false, false, false},
		{"mismatch under the tool", "sanitize-mismatch", cleanReport, QuarantineMismatch, false, false, false},
		{"deadline under the tool", "sanitize-deadline", cleanReport, QuarantineDeadline, false, false, false},
		{"no lease under the tool", "sanitize-nolease", cleanReport, QuarantineNoLease, false, false, false},
		{"crash under the tool", "sanitize-crash", cleanReport, QuarantineFault, false, false, false},
		{"hang under the tool", "sanitize-hang", cleanReport, QuarantineDeadline, false, false, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			v := runFake(t, tt.mode, QuarantineConfig{
				Env:               []string{fakeExecApp + "=1", fakeReport + "=" + tt.report},
				Sanitizers:        []Tool{Memcheck},
				SanitizerPath:     tool,
				SanitizerDeadline: 200 * time.Millisecond,
				Startup:           2 * time.Second,
			})
			s := v.Sanitizers[0]
			if v.Verdict != tt.verdict || v.OK() != tt.ok {
				t.Fatalf("verdict = %q OK=%v (%s), want %q OK=%v; sanitizer %+v", v.Verdict, v.OK(), v.Reason, tt.verdict, tt.ok, s)
			}
			if tt.verdict == QuarantineDeadline && !v.Killed && tt.mode == "sanitize-hang" {
				t.Error("hung child under the tool not reported killed")
			}
			if s.Ran != tt.ran || s.Defect != tt.defect {
				t.Fatalf("sanitizer = %+v, want ran=%v defect=%v", s, tt.ran, tt.defect)
			}
		})
	}
}
