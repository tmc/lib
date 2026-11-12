package prefetchprobe

import (
	"bytes"
	"path/filepath"
	"strings"
	"testing"
)

// testArms is a control, its null, and one arm compared with it.
func testArms() []Arm {
	emit := func(arm, control string, null bool) Step {
		return Step{Emit: []Emit{{Phase: 'B', Probe: "P6x", Arm: arm, Control: control, Null: "ctl-null", IsNull: null}}}
	}
	return []Arm{
		{Name: "ctl", Steps: []Step{emit("ctl", "", false)}},
		{Name: "ctl-null", Steps: []Step{emit("ctl-null", "ctl", true)}},
		{Name: "arm", Steps: []Step{emit("arm", "ctl", false)}},
		{Name: "absent", Steps: []Step{emit("absent", "ctl", false)}},
	}
}

func testSamples(ctl, null, arm []float64) []Sample {
	var out []Sample
	for i := range ctl {
		out = append(out,
			Sample{Probe: "P6x", Arm: "ctl", Sample: i, NS: ctl[i]},
			Sample{Probe: "P6x", Arm: "ctl-null", Null: true, Sample: i, NS: null[i]},
			Sample{Probe: "P6x", Arm: "arm", Sample: i, NS: arm[i]})
	}
	return out
}

func TestCompare(t *testing.T) {
	for _, tt := range []struct {
		name           string
		ctl, null, arm []float64
		ratio, spread  float64
		resolved       bool
	}{
		{"faster", []float64{100, 100, 100}, []float64{101, 99, 100}, []float64{50, 50, 51}, 0.5, 0.01, true},
		{"inside the null's offset", []float64{100, 100, 100}, []float64{110, 110, 110}, []float64{105, 105, 105}, 1.05, 0.10, false},
		{"inside the paired spread", []float64{100, 120, 80}, []float64{120, 100, 100}, []float64{110, 110, 110}, 1.1, 0.20, false},
		{"one slow sample does not move the median", []float64{100, 100, 100, 100, 900}, []float64{100, 100, 100, 100, 100}, []float64{70, 70, 70, 70, 70}, 0.7, 0, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			res, err := Compare(testSamples(tt.ctl, tt.null, tt.arm), testArms())
			if err != nil {
				t.Fatal(err)
			}
			if len(res) != 3 {
				t.Fatalf("%d results, want 3: an arm with no samples is skipped", len(res))
			}
			r := res[2]
			if r.Arm != "arm" || !near(r.Ratio, tt.ratio) || !near(r.NullSpread, tt.spread) || r.Resolved != tt.resolved {
				t.Errorf("got %s ratio %.3f spread %.3f resolved %v, want arm ratio %.3f spread %.3f resolved %v",
					r.Arm, r.Ratio, r.NullSpread, r.Resolved, tt.ratio, tt.spread, tt.resolved)
			}
		})
	}
}

func near(a, b float64) bool { return a-b < 1e-9 && b-a < 1e-9 }

func TestCompareErrors(t *testing.T) {
	if _, err := Compare(nil, testArms()); err == nil {
		t.Error("no samples: no error")
	}
	only := []Sample{{Probe: "P6x", Arm: "arm", NS: 1}}
	if _, err := Compare(only, testArms()); err == nil || !strings.Contains(err.Error(), "no samples for control") {
		t.Errorf("arm without its control: err = %v", err)
	}
}

func TestSummarize(t *testing.T) {
	st := summarize([]float64{4, 2, 8, 6})
	if st.N != 4 || st.Median != 5 || st.Min != 2 || st.Max != 8 || !near(st.CV, 0.5163977794943222) {
		t.Errorf("summarize = %+v", st)
	}
	if st := summarize(nil); st != (Stats{}) {
		t.Errorf("summarize of nothing = %+v", st)
	}
}

func TestLog(t *testing.T) {
	path := filepath.Join(t.TempDir(), "samples.jsonl")
	log, err := Create(path)
	if err != nil {
		t.Fatal(err)
	}
	want := testSamples([]float64{1, 2}, []float64{3, 4}, []float64{5, 6})
	var buf bytes.Buffer
	for i, s := range want {
		if err := log.Write(s); err != nil {
			t.Fatal(err)
		}
		want[i].Order = i
	}
	if err := log.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := Create(path); err == nil {
		t.Error("Create of an existing file succeeded")
	}
	if err := Report(&buf, want, testArms()); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(buf.String(), "P6x arm") {
		t.Errorf("report has no table header:\n%s", buf.String())
	}
}
