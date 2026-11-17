package prefetchprobe

import (
	"bytes"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestSMRankSource(t *testing.T) {
	for _, def := range []string{"#define SR_N 1024 ", "#define SR_LINE 256 ", "#define SR_SM_N 1024 ", "#define SR_OPS 4096 ", "#define SR_SLOTS 16 "} {
		if !strings.Contains(SMRankSource, def) {
			t.Errorf("smrank.cu lacks %q; the Go constants no longer match it", def)
		}
	}
	for _, nodes := range []int{SMRankNodes, 8192} {
		seen := make(map[uint32]bool)
		i := uint32(0)
		for range nodes {
			seen[i] = true
			i = (5*i + 1) % uint32(nodes)
		}
		if len(seen) != nodes || i != 0 {
			t.Errorf("chain of %d nodes visits %d before it returns", nodes, len(seen))
		}
		if SMRankEnd(nodes, nodes-1) == 0 || SMRankEnd(nodes, 2*(nodes-1)) == 0 {
			t.Errorf("a chain of %d nodes ends on node 0, where a chain over zeroed memory also ends", nodes)
		}
		if SMRankEnds(0, nodes) == SMRankEnds(1, nodes) {
			t.Errorf("%d nodes: the control SMs' chains end where the others' do", nodes)
		}
	}
	if got := SMSections[0].Steps(8192); got != SMRankOps {
		t.Errorf("compute section has %d steps", got)
	}
	if got := SMSections[2].Steps(8192); got != 8191 {
		t.Errorf("global section has %d steps of 8192 nodes", got)
	}
}

func TestSpearman(t *testing.T) {
	tests := []struct {
		name string
		a, b []float64
		want float64
	}{
		{"same order", []float64{1, 2, 3, 4}, []float64{10, 20, 30, 400}, 1},
		{"reversed", []float64{1, 2, 3, 4}, []float64{4, 3, 2, 1}, -1},
		{"constant", []float64{1, 1, 1, 1}, []float64{4, 3, 2, 1}, 0},
		{"too short", []float64{1, 2}, []float64{1, 2}, 0},
		{"ties", []float64{1, 1, 2, 2}, []float64{1, 2, 3, 4}, 2 / math.Sqrt(5)},
	}
	for _, tt := range tests {
		if got := spearman(tt.a, tt.b); math.Abs(got-tt.want) > 1e-12 {
			t.Errorf("%s: spearman = %v, want %v", tt.name, got, tt.want)
		}
	}
}

// synth returns samples of metric m for sms SMs over runs runs: SM i reads
// 100 + step*i plus noise of the given width.
func synth(m string, sms, runs int, step, noise float64) []SMSample {
	rng := rand.New(rand.NewPCG(1, 2))
	var out []SMSample
	for run := range runs {
		for sm := range sms {
			out = append(out, SMSample{Sample: Sample{Arm: m, Sample: run, NS: 100 + step*float64(sm) + noise*(rng.Float64()-0.5)}, SMID: sm, N: 1})
		}
	}
	return out
}

func TestRank(t *testing.T) {
	// SMs that differ by more than the noise: the order repeats, and
	// shuffling the labels destroys it.
	r, err := Rank(synth("m", 48, 12, 1, 0.5), "m")
	if err != nil {
		t.Fatal(err)
	}
	if r.Runs != 12 || len(r.SMs) != 48 {
		t.Fatalf("got %d runs, %d SMs, want 12, 48", r.Runs, len(r.SMs))
	}
	if r.Real.RankCorr < 0.99 || r.Real.VarRatio < 100 {
		t.Errorf("distinct SMs: %+v, want rank correlation near 1 and a large variance ratio", r.Real)
	}
	if math.Abs(r.Shuffled.RankCorr) > 0.5 || r.Shuffled.VarRatio > 1 {
		t.Errorf("distinct SMs, labels shuffled: %+v, want no stability", r.Shuffled)
	}
	if r.SMs[0].Median > r.SMs[47].Median || r.Min > r.Median || r.Median > r.Max {
		t.Errorf("medians out of order: %+v", r)
	}

	// Identical SMs: nothing repeats, shuffled or not.
	r, err = Rank(synth("m", 48, 12, 0, 0.5), "m")
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(r.Real.RankCorr) > 0.5 || r.Real.VarRatio > 1 {
		t.Errorf("identical SMs: %+v, want no stability", r.Real)
	}

	if _, err := Rank(nil, "m"); err == nil {
		t.Errorf("Rank of no samples succeeded")
	}
}

func TestGroups(t *testing.T) {
	r, err := Rank(synth("m", 16, 4, 1, 0), "m")
	if err != nil {
		t.Fatal(err)
	}
	gs, ratio := r.Groups(map[string][]int{"a": {0, 1, 2, 3}, "b": {12, 13, 14, 15}, "none": {99}})
	if len(gs) != 2 || gs[0].Group != "a" || gs[0].Median != 101.5 || gs[1].Min != 112 {
		t.Fatalf("groups = %+v", gs)
	}
	if ratio != 4 {
		t.Errorf("between over within = %v, want %v", ratio, 4.0)
	}
	if a := Agree(r, r); a != 1 {
		t.Errorf("Agree with itself = %v", a)
	}
}

func TestSMSampleLog(t *testing.T) {
	path := filepath.Join(t.TempDir(), "s.jsonl")
	log, err := Create(path)
	if err != nil {
		t.Fatal(err)
	}
	want := synth("l2_hit_ns/all/r0", 3, 2, 1, 0)
	for _, s := range want {
		if err := log.WriteSM(s); err != nil {
			t.Fatal(err)
		}
	}
	if err := log.Close(); err != nil {
		t.Fatal(err)
	}
	f, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	got, err := ReadSMSamples(bytes.NewReader(f))
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(want) || got[4].SMID != 1 || got[4].Order != 4 || got[4].Arm != "l2_hit_ns/all/r0" {
		t.Fatalf("read back %+v", got)
	}
	if !bytes.Contains(f, []byte(`"smid":2`)) {
		t.Errorf("no smid field in %s", f)
	}
	if got := SMMetrics(got); len(got) != 1 {
		t.Errorf("SMMetrics = %v", got)
	}
	var out bytes.Buffer
	r, _ := Rank(got, "l2_hit_ns/all/r0")
	if err := Summary(&out, []SMRank{r}); err != nil {
		t.Fatal(err)
	}
	if err := r.Table(&out); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "l2_hit_ns/all/r0") {
		t.Errorf("report lacks the metric:\n%s", out.String())
	}
}
