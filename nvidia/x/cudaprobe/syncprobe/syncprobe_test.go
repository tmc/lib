package syncprobe_test

import (
	"flag"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaprobe/syncprobe"
	"github.com/tmc/lib/nvidia/x/stepwait"
)

var in = flag.String("syncprobe.in", "", "glob of JSONL files for TestAnalyze to summarize")

func TestSummarize(t *testing.T) {
	arm := func(name string, null bool, ns ...float64) []syncprobe.Sample {
		var s []syncprobe.Sample
		for _, v := range ns {
			s = append(s, syncprobe.Sample{Arm: name, Null: null, NS: v})
		}
		return s
	}
	tests := []struct {
		name    string
		samples [][]syncprobe.Sample
		arm     string
		median  float64
		ratio   float64
		verdict string
	}{
		{
			name:    "control",
			samples: [][]syncprobe.Sample{arm("empty/idle/8", false, 3, 1, 2)},
			arm:     "empty/idle/8", median: 2, ratio: 1, verdict: "control",
		},
		{
			name:    "resolved",
			samples: [][]syncprobe.Sample{arm("empty/idle/8", false, 9, 10, 11), arm("x/idle/8", false, 20, 22)},
			arm:     "x/idle/8", median: 21, ratio: 2.1, verdict: "resolved",
		},
		{
			name:    "inside the control's own spread",
			samples: [][]syncprobe.Sample{arm("empty/idle/8", false, 9, 10, 11), arm("x/idle/8", false, 12, 12)},
			arm:     "x/idle/8", median: 12, ratio: 1.2, verdict: "unresolved",
		},
		{
			name: "null samples widen the spread",
			samples: [][]syncprobe.Sample{
				arm("empty/idle/8", false, 10, 10), arm("empty/idle/8", true, 30), arm("x/idle/8", false, 25, 25),
			},
			arm: "x/idle/8", median: 25, ratio: 2.5, verdict: "unresolved",
		},
		{
			name:    "hand-off against protocol A",
			samples: [][]syncprobe.Sample{arm("A/bf16/32/bulk", false, 4000, 4000), arm("B/bf16/32/bulk", false, 500, 700)},
			arm:     "B/bf16/32/bulk", median: 600, ratio: 0.15, verdict: "resolved",
		},
		{
			name:    "no control",
			samples: [][]syncprobe.Sample{arm("B/bf16/32/bulk", false, 500)},
			arm:     "B/bf16/32/bulk", median: 500,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var all []syncprobe.Sample
			for _, s := range tt.samples {
				all = append(all, s...)
			}
			for _, row := range syncprobe.Summarize(all, syncprobe.Control) {
				if row.Arm != tt.arm {
					continue
				}
				if row.Median != tt.median || row.Ratio != tt.ratio || row.Verdict != tt.verdict {
					t.Errorf("got median %v ratio %v verdict %q, want %v %v %q",
						row.Median, row.Ratio, row.Verdict, tt.median, tt.ratio, tt.verdict)
				}
				return
			}
			t.Errorf("no row for %s", tt.arm)
		})
	}
}

func TestControl(t *testing.T) {
	tests := []struct{ arm, want string }{
		{"threadfence/bulk/4096", "threadfence/idle/4096"},
		{"threadfence/idle/4096", "empty/idle/4096"},
		{"empty/idle/4096", "empty/idle/4096"},
		{"threadfence/bulk/8192", "threadfence/bulk/4096"},
		{"B/bf16/32/bulk", "A/bf16/32/bulk"},
		{"A+d256/bf16/32/idle", "A/bf16/32/idle"},
		{"B.reset/bf16/32/idle", "A.reset/bf16/32/idle"},
		{"nb/bulk/acquire/same/4", "nb/bulk/none/none/0"},
		{"B/bf16/32/sm0-47", "A/bf16/32/sm0-47"},
		{"timer", ""},
	}
	for _, tt := range tests {
		if got := syncprobe.Control(tt.arm); got != tt.want {
			t.Errorf("Control(%q) = %q, want %q", tt.arm, got, tt.want)
		}
	}
}

func TestRead(t *testing.T) {
	got, err := syncprobe.Read(strings.NewReader(`{"probe":"P4","arm":"a/idle/1","null":true,"sample":3,"ns":1.5}` + "\n\n"))
	if err != nil {
		t.Fatal(err)
	}
	want := syncprobe.Sample{Probe: "P4", Arm: "a/idle/1", Null: true, Sample: 3, NS: 1.5}
	if len(got) != 1 || got[0] != want {
		t.Errorf("got %+v, want %+v", got, want)
	}
	if _, err := syncprobe.Read(strings.NewReader("{")); err == nil {
		t.Error("truncated line: no error")
	}
}

// TestSourcesBounded checks that the waits stepwait recognizes in the
// kernels count their polls, and that each kernel's source carries what
// its arm names.
func TestSourcesBounded(t *testing.T) {
	names := make(map[string]bool)
	for _, op := range syncprobe.Ops {
		if names[op.Name] {
			t.Errorf("op %s listed twice", op.Name)
		}
		names[op.Name] = true
		src := syncprobe.P4Source(op)
		if err := stepwait.CheckWaits(src); err != nil {
			t.Errorf("%s: %v", op.Name, err)
		}
		if !strings.Contains(src, op.Body) || strings.Contains(src, "BODY") || strings.Contains(src, "PEER") {
			t.Errorf("%s: body not substituted", op.Name)
		}
	}
	if err := stepwait.CheckWaits(syncprobe.NeighbourSource()); err != nil {
		t.Errorf("neighbour: %v", err)
	}
	for _, slot := range syncprobe.Slots {
		src := syncprobe.P5Source(slot)
		if err := stepwait.CheckWaits(src); err != nil {
			t.Errorf("%s: %v", slot.Name, err)
		}
		// The scan knows the two flag waits. It does not see the waits on
		// shared memory or the slot polls; the device tests bound those by
		// reporting every timeout.
		if n := len(stepwait.Waits(src)); n != 2 {
			t.Errorf("%s: the scan found %d waits, want 2", slot.Name, n)
		}
		for _, word := range []string{"CTYPE", "PTXT", "EMPTY", "ENCODE"} {
			if strings.Contains(src, word) {
				t.Errorf("%s: %s not substituted", slot.Name, word)
			}
		}
		if !strings.Contains(src, "ld.relaxed.gpu.global."+slot.PTX) {
			t.Errorf("%s: no polling load of a %s slot", slot.Name, slot.PTX)
		}
	}
}

// TestAnalyze prints the summary of the JSONL files named by
// -syncprobe.in, one table per probe.
func TestAnalyze(t *testing.T) {
	if *in == "" {
		t.Skip("no -syncprobe.in")
	}
	files, err := filepath.Glob(*in)
	if err != nil || len(files) == 0 {
		t.Fatalf("glob %q: %d files, %v", *in, len(files), err)
	}
	by := make(map[string][]syncprobe.Sample)
	for _, name := range files {
		f, err := os.Open(name)
		if err != nil {
			t.Fatal(err)
		}
		samples, err := syncprobe.Read(f)
		f.Close()
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		for _, s := range samples {
			by[s.Probe] = append(by[s.Probe], s)
		}
	}
	for _, probe := range slices.Sorted(maps.Keys(by)) {
		var b strings.Builder
		if err := syncprobe.Fprint(&b, syncprobe.Summarize(by[probe], syncprobe.Control)); err != nil {
			t.Fatal(err)
		}
		t.Logf("%s, %d samples from %d files\n%s", probe, len(by[probe]), len(files), b.String())
	}
}
