package diag

import (
	"context"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

// quarantineFakeEnv makes the test binary a fake quarantine child that acts
// out one behavior instead of touching a GPU.
const quarantineFakeEnv = "DIAG_QUARANTINE_FAKE"

// quarantineFixture is a launch of kernel(in, out, n) over one 32-byte
// allocation: in at [0,8), out at [8,24), and 8 bytes of slack after out.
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
	data := make([]byte, 32)
	binary.LittleEndian.PutUint32(data[0:], math.Float32bits(1))
	binary.LittleEndian.PutUint32(data[4:], math.Float32bits(2))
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
				{Name: "out", Buffer: true, Address: 0x1008, Size: 16},
				{Name: "n", Value: []byte{4, 0, 0, 0}},
			},
			Allocations: []ReproAllocation{{Address: 0x1000, Data: data}},
		},
		Outputs:   []string{"out"},
		Reference: map[string][]byte{"out": ref},
		Deadline:  time.Second,
	}, nil
}

// written returns the allocations a kernel that writes ref into out
// would leave, starting from the prefilled contents.
func written(s QuarantineSpec) (before, after [][]byte) {
	before = s.prefill()
	after = [][]byte{append([]byte(nil), before[0]...)}
	copy(after[0][8:24], s.Reference["out"])
	return before, after
}

func TestQuarantineClassify(t *testing.T) {
	for _, tt := range []struct {
		name   string
		change func(after []byte)
		want   string
		check  func(*testing.T, *QuarantineVerdict)
	}{
		{"pass", func([]byte) {}, QuarantinePass, nil},
		{"unwritten", func(a []byte) {
			binary.LittleEndian.PutUint32(a[16:], QuarantineFill)
			binary.LittleEndian.PutUint32(a[20:], QuarantineFill)
		}, QuarantineUnwritten, func(t *testing.T, v *QuarantineVerdict) {
			if v.UnwrittenElements != 2 || len(v.Unwritten) != 1 || v.Unwritten[0] != (QuarantineRange{"out", 2, 4}) {
				t.Errorf("unwritten = %d %+v, want 2 [out 2 4]", v.UnwrittenElements, v.Unwritten)
			}
		}},
		{"mismatch", func(a []byte) { a[12] ^= 1 }, QuarantineMismatch, func(t *testing.T, v *QuarantineVerdict) {
			if v.MismatchElements != 1 || v.Mismatches[0].Index != 1 {
				t.Errorf("mismatches = %d %+v, want one at 1", v.MismatchElements, v.Mismatches)
			}
		}},
		{"canonical NaN is written", func(a []byte) { binary.LittleEndian.PutUint32(a[8:], 0x7fffffff) }, QuarantineMismatch, nil},
		{"slack", func(a []byte) { a[24] = 9 }, QuarantineOutOfBounds, func(t *testing.T, v *QuarantineVerdict) {
			if v.OutOfBoundsBytes != 1 || v.OutOfBounds[0] != (QuarantineSpan{0, 24, 1}) {
				t.Errorf("out of bounds = %d %+v, want [0 24 1]", v.OutOfBoundsBytes, v.OutOfBounds)
			}
		}},
		{"input", func(a []byte) { a[0] = 9 }, QuarantineOutOfBounds, nil},
		{"out of bounds outranks unwritten", func(a []byte) {
			a[31] = 1
			binary.LittleEndian.PutUint32(a[8:], QuarantineFill)
		}, QuarantineOutOfBounds, nil},
		{"unwritten outranks mismatch", func(a []byte) {
			a[12] ^= 1
			binary.LittleEndian.PutUint32(a[8:], QuarantineFill)
		}, QuarantineUnwritten, nil},
	} {
		t.Run(tt.name, func(t *testing.T) {
			s := quarantineFixture(t)
			before, after := written(s)
			tt.change(after[0])
			var v QuarantineVerdict
			s.classify(before, after, &v)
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
	data := s.prefill()[0]
	for i := 8; i < 24; i += 4 {
		if got := binary.LittleEndian.Uint32(data[i:]); got != QuarantineFill {
			t.Errorf("byte %d = %#x, want fill", i, got)
		}
	}
	if !math.IsNaN(float64(math.Float32frombits(QuarantineFill))) {
		t.Error("QuarantineFill is not a NaN")
	}
	if got := math.Float32frombits(binary.LittleEndian.Uint32(data[4:])); got != 2 {
		t.Errorf("input element 1 = %v, want 2", got)
	}
	if s.Launch.Allocations[0].Data[8] != 0 {
		t.Error("prefill wrote into the launch's own allocation")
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
		{"short reference", func(s *QuarantineSpec) { s.Reference["out"] = s.Reference["out"][:12] }, "reference for out"},
		{"fill in reference", func(s *QuarantineSpec) {
			binary.LittleEndian.PutUint32(s.Reference["out"][4:], QuarantineFill)
		}, "fill pattern at element 1"},
		{"ragged output", func(s *QuarantineSpec) {
			s.Launch.Arguments[1].Size = 14
			s.Reference["out"] = make([]byte, 14)
		}, "multiple of 4"},
		{"overlapping outputs", func(s *QuarantineSpec) {
			s.Outputs = []string{"in", "out"}
			s.Launch.Arguments[0].Size = 12
			s.Reference["in"] = make([]byte, 12)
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

// fakeQuarantineChild acts out the behavior named by quarantineFakeEnv.
func fakeQuarantineChild(mode string) {
	path := os.Getenv(quarantineVerdictEnv)
	req, err := readRequest(os.Getenv(quarantineRequestEnv))
	if err != nil {
		os.Exit(4)
	}
	s := req.Spec
	v := &QuarantineVerdict{Version: 1, LaunchID: s.Launch.ID, Nonce: req.Nonce, PID: os.Getpid()}
	before, after := written(s)
	switch mode {
	case "pass":
	case "skip-half":
		copy(after[0][16:24], before[0][16:24])
	case "hang":
		select {}
	case "crash":
		os.Exit(3)
	case "garbage":
		os.WriteFile(path, []byte("{"), 0o600)
		os.Exit(0)
	case "nonce":
		v.Nonce = "0123"
	case "unknown":
		s.classify(before, after, v)
		v.Verdict = "great"
		writeVerdict(path, v)
		os.Exit(0)
	case "killed-claim":
		v.Killed = true
	case "late-crash":
		s.classify(before, after, v)
		writeVerdict(path, v)
		os.Exit(1)
	case "child-deadline":
		v.Verdict = QuarantineDeadline
		writeVerdict(path, v)
		os.Exit(0)
	}
	s.classify(before, after, v)
	writeVerdict(path, v)
	os.Exit(0)
}

func runFake(t *testing.T, mode string, cfg QuarantineConfig) *QuarantineVerdict {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	cfg.Command = []string{exe}
	cfg.Env = append(cfg.Env, quarantineFakeEnv+"="+mode)
	cfg.Dir = t.TempDir()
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
		{"crash", QuarantineFault, "without a valid verdict"},
		{"garbage", QuarantineFault, "decode verdict"},
		{"nonce", QuarantineFault, "another request"},
		{"unknown", QuarantineFault, "unknown verdict"},
		{"killed-claim", QuarantineFault, "parent-only"},
		{"late-crash", QuarantineFault, "then exited"},
		{"child-deadline", QuarantineDeadline, ""},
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
	if v.Verdict != QuarantinePass {
		t.Fatalf("verdict = %q (%s), want pass", v.Verdict, v.Reason)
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
// compute-sanitizer fixture, which runs it and leaves a given report.
func TestQuarantineSanitizerPasses(t *testing.T) {
	tool := fixtureTool(t)
	for _, tt := range []struct {
		name    string
		report  string
		verdict string
		ran     bool
		defect  bool
	}{
		{"clean", cleanReport, QuarantinePass, true, false},
		{"errors", errorReport, QuarantineSanitizer, true, true},
		{"no report", "", QuarantinePass, false, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			v := runFake(t, "pass", QuarantineConfig{
				Env:           []string{fakeExecApp + "=1", fakeReport + "=" + tt.report},
				Sanitizers:    []Tool{Memcheck},
				SanitizerPath: tool,
			})
			if v.Verdict != tt.verdict {
				t.Fatalf("verdict = %q (%s), want %q", v.Verdict, v.Reason, tt.verdict)
			}
			s := v.Sanitizers[0]
			if s.Ran != tt.ran || s.Defect != tt.defect {
				t.Fatalf("sanitizer = %+v, want ran=%v defect=%v", s, tt.ran, tt.defect)
			}
		})
	}
}
