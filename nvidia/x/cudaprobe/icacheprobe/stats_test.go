package icacheprobe

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func arm(name string, ns ...float64) []Sample {
	var out []Sample
	for i, v := range ns {
		out = append(out, Sample{Probe: "P1", Arm: name, Sample: i, NS: v})
	}
	return out
}

func TestCompare(t *testing.T) {
	base := slices3(arm("a", 100, 101, 99), arm("b", 200, 202, 198), arm("null", 100, 102, 100))
	cmp := []Comparison{{Arm: "both", Controls: []string{"a", "b"}, Null: "null", NullOf: "a"}}
	tests := []struct {
		name     string
		both     []float64
		ratio    float64
		resolved bool
	}{
		{"sum", []float64{300, 301, 299}, 1, false},
		{"inside null spread", []float64{303, 304, 302}, 1.01, false},
		{"penalty", []float64{450, 452, 449}, 1.5, true},
		{"faster", []float64{240, 241, 239}, 0.8, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			res, err := Compare(append(base[:len(base):len(base)], arm("both", tt.both...)...), cmp)
			if err != nil {
				t.Fatal(err)
			}
			r := res[0]
			if d := r.Ratio - tt.ratio; d > 1e-9 || d < -1e-9 {
				t.Errorf("ratio = %v, want %v", r.Ratio, tt.ratio)
			}
			if r.Resolved != tt.resolved {
				t.Errorf("resolved = %v, want %v (null spread %v)", r.Resolved, tt.resolved, r.NullSpread)
			}
		})
	}
	if _, err := Compare(base, cmp); err == nil {
		t.Error("Compare with a missing arm succeeded")
	}
}

func slices3(s ...[]Sample) []Sample {
	var out []Sample
	for _, v := range s {
		out = append(out, v...)
	}
	return out
}

func TestSummarize(t *testing.T) {
	st := Summarize(arm("x", 4, 1, 3, 2))["x"]
	if st.N != 4 || st.Median != 2.5 || st.Min != 1 || st.Max != 4 {
		t.Errorf("Summarize = %+v", st)
	}
	if cv := Summarize(arm("x", 5, 5, 5))["x"].CV; cv != 0 {
		t.Errorf("CV of constant samples = %v", cv)
	}
}

func TestLog(t *testing.T) {
	path := filepath.Join(t.TempDir(), "p.jsonl")
	l, err := Create(path)
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range arm("a", 1.5, 2.5) {
		if err := l.Write(s); err != nil {
			t.Fatal(err)
		}
	}
	if err := l.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := Create(path); err == nil {
		t.Error("Create over an existing file succeeded")
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	got, err := ReadSamples(f)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[1].Order != 1 || got[1].NS != 2.5 || got[0].Arm != "a" {
		t.Errorf("read back %+v", got)
	}
	var b strings.Builder
	if err := Report(&b, got, []Comparison{{Arm: "a", Controls: []string{"a"}, Null: "a", NullOf: "a"}}); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(b.String(), "unresolved") {
		t.Errorf("report of an arm against itself:\n%s", b.String())
	}
}

func TestFit(t *testing.T) {
	a, b, rms := Fit([]float64{1, 2, 4, 8}, []float64{5, 7, 11, 19})
	if a != 3 || b != 2 || rms != 0 {
		t.Errorf("Fit of y = 3 + 2x gave a = %v, b = %v, rms = %v", a, b, rms)
	}
	if _, b, rms := Fit([]float64{1, 2, 3}, []float64{1, 0, 1}); b != 0 || rms == 0 {
		t.Errorf("Fit of a V gave slope %v and residual %v", b, rms)
	}
}
