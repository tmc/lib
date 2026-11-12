package launchprobe_test

import (
	"flag"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaprobe/launchprobe"
	"github.com/tmc/lib/nvidia/x/stepwait"
)

var in = flag.String("launchprobe.in", "", "glob of JSONL files for TestReport to summarize")

// stamps builds the words of a chain from (land, start, code, end, sm)
// per block, pieces in order.
func stamps(blocks ...[5]uint64) []uint64 {
	var w []uint64
	for _, b := range blocks {
		w = append(w, b[0], b[1], b[2], b[3], b[4]+1, 0)
	}
	return w
}

func TestAnalyze(t *testing.T) {
	tests := []struct {
		name          string
		stamps        []uint64
		pieces, grid  int
		gaps          []float64
		span, sum     float64
		land          []float64
		early, moved  int
		sms, shared   int
		work, stagger float64
		ahead         float64
	}{
		{
			name: "two pieces, two SMs, serial",
			stamps: stamps(
				[5]uint64{100, 100, 100, 200, 0}, [5]uint64{110, 110, 110, 210, 1},
				[5]uint64{250, 250, 250, 350, 0}, [5]uint64{240, 240, 240, 340, 1},
			),
			pieces: 2, grid: 2,
			gaps: []float64{30}, span: 250, sum: 220,
			land: []float64{50, 30}, sms: 2, work: 100, stagger: 10, ahead: -35,
		},
		{
			name: "next piece resident early and waiting",
			stamps: stamps(
				[5]uint64{100, 100, 100, 200, 0},
				[5]uint64{120, 205, 205, 305, 0},
			),
			pieces: 2, grid: 1,
			gaps: []float64{5}, span: 205, sum: 200,
			land: []float64{-80}, early: 1, sms: 1, work: 100, ahead: 80,
		},
		{
			name: "next piece lands on the other SM",
			stamps: stamps(
				[5]uint64{100, 100, 100, 200, 0},
				[5]uint64{150, 210, 210, 310, 1},
			),
			pieces: 2, grid: 1,
			gaps: []float64{10}, span: 210, sum: 200,
			early: 1, moved: 1, sms: 2, work: 100, ahead: 50,
		},
		{
			name: "two blocks share an SM",
			stamps: stamps(
				[5]uint64{100, 100, 100, 200, 3}, [5]uint64{100, 100, 100, 220, 3},
				[5]uint64{230, 230, 230, 330, 3}, [5]uint64{240, 240, 240, 340, 3},
			),
			pieces: 2, grid: 2,
			gaps: []float64{10}, span: 240, sum: 230,
			land: []float64{10, 20}, sms: 1, shared: 2, work: 100, stagger: 5, ahead: -15,
		},
		{
			name: "code block counted apart from the spin",
			stamps: stamps(
				[5]uint64{0, 0, 40, 140, 0},
				[5]uint64{150, 150, 190, 290, 0},
			),
			pieces: 2, grid: 1,
			gaps: []float64{10}, span: 290, sum: 280,
			land: []float64{10}, sms: 1, work: 100, ahead: -10,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c, err := launchprobe.Analyze(tt.stamps, tt.pieces, tt.grid)
			if err != nil {
				t.Fatal(err)
			}
			var land []float64
			for _, l := range c.Landings {
				land = append(land, l.NS)
			}
			if !slices.Equal(c.Gaps, tt.gaps) || c.Span != tt.span || c.Sum != tt.sum || !slices.Equal(land, tt.land) ||
				c.Early != tt.early || c.Moved != tt.moved || c.SMs != tt.sms || c.Shared != tt.shared ||
				c.Work != tt.work || c.Stagger != tt.stagger || c.Ahead != tt.ahead {
				t.Errorf("got gaps %v span %v sum %v land %v early %d moved %d sms %d shared %d work %v stagger %v ahead %v",
					c.Gaps, c.Span, c.Sum, land, c.Early, c.Moved, c.SMs, c.Shared, c.Work, c.Stagger, c.Ahead)
			}
			var gaps float64
			for _, g := range c.Gaps {
				gaps += g
			}
			if c.Idle() != gaps {
				t.Errorf("idle %v, sum of gaps %v", c.Idle(), gaps)
			}
		})
	}
}

func TestAnalyzeErrors(t *testing.T) {
	timedOut := stamps([5]uint64{1, 2, 3, 4, 0})
	timedOut[5] = launchprobe.TimedOut | 7
	tests := []struct {
		name         string
		stamps       []uint64
		pieces, grid int
		want         string
	}{
		{"short", make([]uint64, 5), 1, 1, "5 words"},
		{"unwritten block", make([]uint64, launchprobe.Words), 1, 1, "wrote no stamps"},
		{"timed out", timedOut, 1, 1, "timed out after 7 polls"},
		{"backward", stamps([5]uint64{5, 4, 6, 7, 0}), 1, 1, "run backward"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := launchprobe.Analyze(tt.stamps, tt.pieces, tt.grid)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("error %v, want one containing %q", err, tt.want)
			}
		})
	}
}

func TestSummarize(t *testing.T) {
	arm := func(name string, null bool, ns ...float64) []launchprobe.Sample {
		var s []launchprobe.Sample
		for _, v := range ns {
			s = append(s, launchprobe.Sample{Arm: name, Null: null, NS: v})
		}
		return s
	}
	const stream = "gap:stream/all/fill/small/80"
	tests := []struct {
		name    string
		samples [][]launchprobe.Sample
		arm     string
		median  float64
		delta   float64
		verdict string
	}{
		{
			name:    "control",
			samples: [][]launchprobe.Sample{arm(stream, false, 3000, 1000, 2000)},
			arm:     stream, median: 2000, verdict: "control",
		},
		{
			name:    "resolved",
			samples: [][]launchprobe.Sample{arm(stream, false, 9000, 10000, 11000), arm("gap:graph/all/fill/small/80", false, 4000, 5000)},
			arm:     "gap:graph/all/fill/small/80", median: 4500, delta: -5500, verdict: "resolved",
		},
		{
			name:    "inside the control's own spread",
			samples: [][]launchprobe.Sample{arm(stream, false, 9000, 10000, 11000), arm("gap:graph/all/fill/small/80", false, 9000, 9000)},
			arm:     "gap:graph/all/fill/small/80", median: 9000, delta: -1000, verdict: "unresolved",
		},
		{
			name: "null samples widen the spread",
			samples: [][]launchprobe.Sample{
				arm(stream, false, 10000, 10000), arm(stream, true, 4000), arm("gap:graph/all/fill/small/80", false, 5000, 5000),
			},
			arm: "gap:graph/all/fill/small/80", median: 5000, delta: -5000, verdict: "unresolved",
		},
		{
			name:    "within two timer steps",
			samples: [][]launchprobe.Sample{arm(stream, false, 96, 96), arm("gap:graph/all/fill/small/80", false, 32, 32)},
			arm:     "gap:graph/all/fill/small/80", median: 32, delta: -64, verdict: "unresolved",
		},
		{
			name:    "doubled span against the base span",
			samples: [][]launchprobe.Sample{arm("sum:stream/all/fill/small/80", false, 1280e3, 1281e3), arm("sum:stream/all/fill/small/160", false, 2560e3, 2562e3)},
			arm:     "sum:stream/all/fill/small/160", median: 2561e3, delta: 1280.5e3, verdict: "resolved",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rows := launchprobe.Summarize(slices.Concat(tt.samples...), launchprobe.Control, 32)
			i := slices.IndexFunc(rows, func(r launchprobe.Row) bool { return r.Arm == tt.arm })
			if i < 0 {
				t.Fatalf("no row for %s", tt.arm)
			}
			r := rows[i]
			if r.Median != tt.median || math.Abs(r.Delta-tt.delta) > 1e-6 || r.Verdict != tt.verdict {
				t.Errorf("median %v delta %v verdict %q, want %v %v %q", r.Median, r.Delta, r.Verdict, tt.median, tt.delta, tt.verdict)
			}
		})
	}
}

func TestControl(t *testing.T) {
	tests := []struct{ arm, want string }{
		{"gap:stream/all/fill/small/80", "gap:stream/all/fill/small/80"},
		{"gap:gpdl-flag/half/fill/small/80", "gap:stream/half/fill/small/80"},
		{"sum:stream/all/fill/small/160", "sum:stream/all/fill/small/80"},
		{"code:stream/all/fill/bigalt/80", "code:stream/all/fill/bigsame/80"},
		{"code:graph/all/fill/bigalt/80", "code:stream/all/fill/bigalt/80"},
		{"gap", ""},
		{"gap:stream/all", ""},
	}
	for _, tt := range tests {
		if got := launchprobe.Control(tt.arm); got != tt.want {
			t.Errorf("Control(%q) = %q, want %q", tt.arm, got, tt.want)
		}
	}
}

// TestSource checks that every polling loop of the kernels is bounded and
// that the code blocks have the length asked for.
func TestSource(t *testing.T) {
	for _, stmts := range []int{0, 8} {
		src := launchprobe.Source(stmts)
		if err := stepwait.CheckWaits(src); err != nil {
			t.Errorf("stmts=%d: %v", stmts, err)
		}
		// Layer A, layer B, and both branches of the persistent kernel.
		if got := strings.Count(src, " * "); got < 4*stmts {
			t.Errorf("stmts=%d: %d statements in the source, want at least %d", stmts, got, 4*stmts)
		}
		for _, k := range []string{launchprobe.LayerA, launchprobe.LayerB, launchprobe.Persist} {
			if !strings.Contains(src, "void "+k+"(") {
				t.Errorf("stmts=%d: no kernel %s", stmts, k)
			}
		}
	}
}

// TestReport prints the summary of the JSONL files -launchprobe.in names.
func TestReport(t *testing.T) {
	if *in == "" {
		t.Skip("no -launchprobe.in")
	}
	files, err := filepath.Glob(*in)
	if err != nil || len(files) == 0 {
		t.Fatalf("glob %q: %d files, %v", *in, len(files), err)
	}
	var all []launchprobe.Sample
	for _, name := range files {
		f, err := os.Open(name)
		if err != nil {
			t.Fatal(err)
		}
		s, err := launchprobe.Read(f)
		f.Close()
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		all = append(all, s...)
	}
	var b strings.Builder
	if err := launchprobe.Fprint(&b, launchprobe.Summarize(all, launchprobe.Control, 32)); err != nil {
		t.Fatal(err)
	}
	t.Logf("%d samples from %d files\n%s", len(all), len(files), b.String())
}
