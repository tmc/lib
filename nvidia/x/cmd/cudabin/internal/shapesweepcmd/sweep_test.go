package shapesweepcmd

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/ir/rank"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

// A fixture is a spec and the files it names, written into a test's
// temporary directory. The default one is a kernel "scale" for sm_121a
// with two launch-only knobs: three shapes, the default block=128,blocks=48
// and two candidates.
type fixture struct {
	spec  spec
	files map[string][]byte
}

func newFixture() *fixture {
	a, b, sum := make([]byte, 64), make([]byte, 64), make([]byte, 64)
	for i := range a {
		a[i], b[i] = byte(7*i+3), byte(13*i+5)
		sum[i] = a[i] + b[i]
	}
	return &fixture{
		spec: spec{
			Source: "fake.cu",
			Entry:  "scale",
			Arch:   "sm_121a",
			Knobs: []knobSpec{
				{Name: "block", Default: "128", Values: []string{"128"}},
				{Name: "blocks", Default: "48", Values: []string{"24", "48", "96"}},
			},
			Launch:  launchSpec{Block: "block", Grid: gridSpec{Knob: "blocks"}},
			Args:    []argSpec{{Buffer: "a"}, {Buffer: "b"}, {Output: "out"}},
			Buffers: map[string]bufferSpec{"a": {File: "a.bin"}, "b": {File: "b.bin"}},
			Outputs: map[string]outputSpec{"out": {Bytes: 64, Reference: "out.ref.bin"}},
		},
		files: map[string][]byte{
			"fake.cu":     []byte("// fake kernel\n"),
			"a.bin":       a,
			"b.bin":       b,
			"out.ref.bin": sum,
		},
	}
}

// addOutput2 gives the fixture a second output, out2, holding a XOR b.
func (f *fixture) addOutput2() {
	x := make([]byte, 64)
	for i := range x {
		x[i] = f.files["a.bin"][i] ^ f.files["b.bin"][i]
	}
	f.files["out2.ref.bin"] = x
	f.spec.Outputs["out2"] = outputSpec{Bytes: 64, Reference: "out2.ref.bin"}
	f.spec.Args = append(f.spec.Args, argSpec{Output: "out2"})
}

// write writes the fixture's files and its spec into a new directory and
// returns the spec's path. A hash the fixture leaves empty is computed
// from the file.
func (f *fixture) write(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	for name, data := range f.files {
		if err := os.WriteFile(filepath.Join(dir, name), data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	sum := func(file string) string {
		h := sha256.Sum256(f.files[file])
		return hex.EncodeToString(h[:])
	}
	s := f.spec
	s.Buffers = make(map[string]bufferSpec)
	for name, b := range f.spec.Buffers {
		if b.SHA256 == "" {
			b.SHA256 = sum(b.File)
		}
		s.Buffers[name] = b
	}
	s.Outputs = make(map[string]outputSpec)
	for name, o := range f.spec.Outputs {
		if o.SHA256 == "" {
			o.SHA256 = sum(o.Reference)
		}
		s.Outputs[name] = o
	}
	data, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "spec.json")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func (f *fixture) read(t *testing.T) *spec {
	t.Helper()
	s, err := readSpec(f.write(t))
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// fakeReport is the ptxas report of every build the fake returns: one
// entry function, scale, compiled for sm_121a.
func fakeReport(t *testing.T) *ptx.Report {
	t.Helper()
	rep, err := ptx.ParsePTXASInfo(strings.NewReader(
		"ptxas info    : Compiling entry function 'scale' for 'sm_121a'\n" +
			"ptxas info    : Function properties for scale\n" +
			"    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n" +
			"ptxas info    : Used 16 registers, used 0 barriers\n"))
	if err != nil {
		t.Fatal(err)
	}
	return rep
}

// fakeEval stands in for a compiler and a device. Its outputs are bytes
// computed from the spec's input buffers and hashed by the production
// digest, so a planted bit flip is seen only if digest covers that bit.
type fakeEval struct {
	spec *spec
	rep  *ptx.Report

	// Synthetic costs, not measurements: the time of a configuration, by
	// key. A configuration without an entry costs 1000.
	cost map[string]float64

	// amp is the size of the fixed timing schedule, a synthetic value and
	// not a measurement. The k-th Time call of the whole evaluator, across
	// every arm, returns cost × (1 + amp × ((k mod 3) − 1)).
	amp float64
	k   int

	flip   map[string]func(out map[string][]byte) // planted output errors, by key
	failAt map[string]int                         // the arm call that reports an unstable output, by key

	builds map[string]int // Build calls, by key
	calls  map[string]int // Time calls, by key
}

func newFake(t *testing.T, s *spec) *fakeEval {
	return &fakeEval{
		spec:   s,
		rep:    fakeReport(t),
		cost:   make(map[string]float64),
		flip:   make(map[string]func(map[string][]byte)),
		failAt: make(map[string]int),
		builds: make(map[string]int),
		calls:  make(map[string]int),
	}
}

func (e *fakeEval) Build(ctx context.Context, c rank.Config, src rank.Sources) (*rank.Build, error) {
	key := c.Key()
	e.builds[key]++
	threads, _, err := e.spec.shape(c)
	if err != nil {
		return nil, err
	}
	a, b := e.spec.inputs["a"], e.spec.inputs["b"]
	out := make(map[string][]byte)
	for _, name := range e.spec.outputNames() {
		buf := make([]byte, len(a))
		for i := range buf {
			if name == "out" {
				buf[i] = a[i] + b[i]
			} else {
				buf[i] = a[i] ^ b[i]
			}
		}
		out[name] = buf
	}
	if flip := e.flip[key]; flip != nil {
		flip(out)
	}
	cost := e.cost[key]
	if cost == 0 {
		cost = 1000
	}
	arm := armFunc(func(context.Context) (float64, error) {
		m := float64(e.k%3 - 1)
		e.k++
		e.calls[key]++
		if e.failAt[key] == e.calls[key] {
			return 0, fmt.Errorf("shape %s: %w", key, rank.ErrOutputMismatch)
		}
		return cost * (1 + e.amp*m), nil
	})
	return &rank.Build{
		Compiled: rank.Compiled{Report: e.rep, Threads: map[string]int{"scale": int(threads)}},
		Output:   digest(e.spec.outputNames(), out),
		Arms:     map[string]timing.PairedArm{bench: arm},
	}, nil
}

func (e *fakeEval) timed() int {
	n := 0
	for _, c := range e.calls {
		n += c
	}
	return n
}

// shapeKey returns the fixture configuration with the given block count.
func shapeKey(blocks string) string {
	return rank.Config{"block": "128", "blocks": blocks}.Key()
}

func findShape(t *testing.T, r *report, key string) shapeReport {
	t.Helper()
	for _, s := range r.Shapes {
		if s.Shape == key {
			return s
		}
	}
	t.Fatalf("report has no shape %s", key)
	return shapeReport{}
}

func near(got, want float64) bool { return math.Abs(got-want) <= 1e-9 }

var testOptions = options{Pairs: 16, AA: 16}

// TestSweepFakePassesResourceGate is the precondition of every control
// below: a fake refused at the resource gate would make the negative
// controls pass for the wrong reason.
func TestSweepFakePassesResourceGate(t *testing.T) {
	s := newFixture().read(t)
	e := newFake(t, s)
	ctx := context.Background()
	inc, err := e.Build(ctx, rank.Config{"block": "128", "blocks": "48"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	cand, err := e.Build(ctx, rank.Config{"block": "128", "blocks": "24"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := rank.ResourceGate(s.Arch, inc.Compiled, cand.Compiled); err != nil {
		t.Errorf("ResourceGate(%s) refuses the fixture: %v", s.Arch, err)
	}
	// The gate can refuse this fixture.
	if _, err := rank.ResourceGate("sm_90a", inc.Compiled, cand.Compiled); err == nil || !strings.Contains(err.Error(), "no sm_90a entry functions") {
		t.Errorf("ResourceGate for another arch = %v, want no sm_90a entry functions", err)
	}
	other := rank.Compiled{Report: cand.Report, Threads: map[string]int{"other": 128}}
	if _, err := rank.ResourceGate(s.Arch, inc.Compiled, other); err == nil || !strings.Contains(err.Error(), "no thread count for") {
		t.Errorf("ResourceGate with threads keyed by another name = %v, want no thread count", err)
	}
}

// TestSweepReportsFasterShape is the positive control.
func TestSweepReportsFasterShape(t *testing.T) {
	s := newFixture().read(t)
	e := newFake(t, s)
	e.amp = 0.002
	e.cost[shapeKey("24")] = 800 // f = 0.8
	rep, err := sweep(context.Background(), s, e, testOptions)
	if err != nil {
		t.Fatal(err)
	}
	if rep.Winner != shapeKey("24") || rep.Reason != "" {
		t.Errorf("winner %q, reason %q; want %s", rep.Winner, rep.Reason, shapeKey("24"))
	}
	for _, sh := range rep.Shapes {
		if sh.Stage == rank.StageResources || sh.Stage == rank.StageCheck {
			t.Errorf("%s stopped at %s: %s", sh.Shape, sh.Stage, sh.Error)
		}
	}
	got := findShape(t, rep, shapeKey("24"))
	if got.Stage != rank.StageConfirm || got.Confirm == nil {
		t.Fatalf("%s: stage %s, want confirm", got.Shape, got.Stage)
	}
	c := got.Confirm
	if c.Outcome != timing.Faster || c.Wins != 16 || c.Losses != 0 {
		t.Errorf("verdict %v with %d wins, %d losses; want FASTER 16 0", c.Outcome, c.Wins, c.Losses)
	}
	if want := -0.2; !near(c.Delta, want) {
		t.Errorf("Delta = %v, want %v", c.Delta, want)
	}
	if want := 0.003 / 0.998; !near(c.Floor, want) {
		t.Errorf("Floor = %v, want %v", c.Floor, want)
	}
}

func TestSweepRejectsOneBitFlip(t *testing.T) {
	tests := []struct {
		name    string
		outputs int
		flip    func(out map[string][]byte)
	}{
		{"first byte bit 0", 1, func(out map[string][]byte) { out["out"][0] ^= 1 }},
		{"last byte bit 7", 1, func(out map[string][]byte) { out["out"][63] ^= 0x80 }},
		{"second buffer", 2, func(out map[string][]byte) { out["out2"][40] ^= 4 }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fx := newFixture()
			if tt.outputs == 2 {
				fx.addOutput2()
			}
			s := fx.read(t)
			e := newFake(t, s)
			e.amp = 0.002
			// The cheapest shape in the space: a rule that ignored the
			// output would crown it.
			key := shapeKey("24")
			e.cost[key] = 500
			e.flip[key] = tt.flip
			rep, err := sweep(context.Background(), s, e, testOptions)
			if err != nil {
				t.Fatal(err)
			}
			got := findShape(t, rep, key)
			if got.Stage != rank.StageOutput || !errors.Is(got.err, rank.ErrOutputMismatch) {
				t.Errorf("stage %s, err %v; want output and ErrOutputMismatch", got.Stage, got.err)
			}
			if rep.Winner != "" {
				t.Errorf("winner %q, want none", rep.Winner)
			}
			if n := e.calls[key]; n != 0 {
				t.Errorf("the flipped shape was timed %d times", n)
			}
		})
	}
}

func TestSweepSlowerIsNotWinner(t *testing.T) {
	key := shapeKey("24")
	run := func(t *testing.T, screenMin float64) shapeReport {
		t.Helper()
		s := newFixture().read(t)
		e := newFake(t, s)
		e.amp = 0.002
		e.cost[key] = 1200 // f = 1.2
		opt := testOptions
		opt.ScreenMin = screenMin
		rep, err := sweep(context.Background(), s, e, opt)
		if err != nil {
			t.Fatal(err)
		}
		if rep.Winner != "" || rep.Reason != noWinner {
			t.Errorf("winner %q, reason %q; want none", rep.Winner, rep.Reason)
		}
		return findShape(t, rep, key)
	}
	t.Run("screened out", func(t *testing.T) {
		if got := run(t, 0); got.Stage != rank.StageScreen || got.Confirm != nil {
			t.Errorf("stage %s, want screen", got.Stage)
		}
	})
	t.Run("confirmed slower", func(t *testing.T) {
		got := run(t, 0.5)
		if got.Stage != rank.StageConfirm || got.Confirm == nil {
			t.Fatalf("stage %s, want confirm", got.Stage)
		}
		c := got.Confirm
		if c.Outcome != timing.Slower || c.Losses != 16 {
			t.Errorf("verdict %v with %d losses; want SLOWER 16", c.Outcome, c.Losses)
		}
		if want := 0.2; !near(c.Delta, want) {
			t.Errorf("Delta = %v, want %v", c.Delta, want)
		}
	})
}

// TestSweepNoClaimInsideFloor is the spread control: the shape is the
// fastest by median, but by less than the A/A floor.
func TestSweepNoClaimInsideFloor(t *testing.T) {
	s := newFixture().read(t)
	e := newFake(t, s)
	e.amp = 0.02
	key := shapeKey("24")
	e.cost[key] = 995 // f = 0.995
	opt := testOptions
	opt.ScreenMin = 0.5
	rep, err := sweep(context.Background(), s, e, opt)
	if err != nil {
		t.Fatal(err)
	}
	if rep.Winner != "" || rep.Reason != noWinner {
		t.Errorf("winner %q, reason %q; want none", rep.Winner, rep.Reason)
	}
	got := findShape(t, rep, key)
	if got.Stage != rank.StageConfirm || got.Confirm == nil {
		t.Fatalf("stage %s, want confirm", got.Stage)
	}
	c := got.Confirm
	if c.Outcome != timing.NoClaim || c.Reason != "effect within the A/A floor" {
		t.Errorf("verdict %v, reason %q; want NO_CLAIM within the A/A floor", c.Outcome, c.Reason)
	}
	if want := -0.005; !near(c.Delta, want) {
		t.Errorf("Delta = %v, want %v", c.Delta, want)
	}
	if want := 0.03 / 0.98; !near(c.Floor, want) {
		t.Errorf("Floor = %v, want %v", c.Floor, want)
	}
	if !(c.MedianB < c.MedianA) {
		t.Errorf("median shape %v not below median default %v: the control needs the shape to look fastest", c.MedianB, c.MedianA)
	}
}

func TestSweepRefusesWrongDefault(t *testing.T) {
	fx := newFixture()
	fx.files["out.ref.bin"][17] ^= 0x10
	s := fx.read(t)
	e := newFake(t, s)
	e.amp = 0.002
	e.cost[shapeKey("24")] = 800 // it would win
	rep, err := sweep(context.Background(), s, e, testOptions)
	if !errors.Is(err, errReference) {
		t.Fatalf("sweep error = %v, want errReference", err)
	}
	if rep != nil {
		t.Errorf("sweep against a wrong default returned a report with winner %q", rep.Winner)
	}
	if n := e.timed(); n != 0 {
		t.Errorf("%d samples were timed against a wrong default", n)
	}
}

func TestSweepUnstableOutput(t *testing.T) {
	s := newFixture().read(t)
	e := newFake(t, s)
	e.amp = 0.002
	key := shapeKey("24")
	e.cost[key] = 800
	e.failAt[key] = 3
	rep, err := sweep(context.Background(), s, e, testOptions)
	if !errors.Is(err, rank.ErrOutputMismatch) || !strings.Contains(err.Error(), key) {
		t.Fatalf("sweep error = %v, want ErrOutputMismatch naming %s", err, key)
	}
	if rep != nil {
		t.Errorf("sweep with an unstable shape returned a report with winner %q", rep.Winner)
	}
}

func TestDigestCoversEveryByte(t *testing.T) {
	names := []string{"out", "out2"}
	fresh := func() map[string][]byte {
		m := map[string][]byte{"out": make([]byte, 32), "out2": make([]byte, 32)}
		for i := range 32 {
			m["out"][i], m["out2"][i] = byte(i), byte(100+i)
		}
		return m
	}
	base := digest(names, fresh())
	if base != digest(names, fresh()) {
		t.Fatal("digest is not deterministic")
	}
	for _, name := range names {
		for _, pos := range []int{0, 16, 31} {
			for _, bit := range []byte{1, 0x80} {
				m := fresh()
				m[name][pos] ^= bit
				if digest(names, m) == base {
					t.Errorf("flipping bit %#x of %s[%d] left the digest unchanged", bit, name, pos)
				}
			}
		}
	}
	m := fresh()
	m["out"], m["out2"] = m["out2"], m["out"]
	if digest(names, m) == base {
		t.Error("swapping the two buffers left the digest unchanged")
	}
}
