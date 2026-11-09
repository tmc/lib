package advisecheck

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaprof/advise"
)

// synthCauses is the synthetic corpus: four causes, each on its own neutral
// kernel name, each expected to fire the listed rules.
var synthCauses = []struct {
	cause, knob, kernel string
	expect              []string
}{
	{"latency-tiny-grid", "ctas", "k01", []string{"latency-bound"}},
	{"launch-overhead", "kernels-per-step", "k02", []string{"chain-fusion", "short-sequence"}},
	{"register-spill", "maxrregcount", "k03", []string{"spill"}},
	{"barrier-stall", "syncs-per-iter", "k04", []string{"stall-wait"}},
}

// synthLabels returns 4 causes x 5 settings (0-4) x 3 repeats.
func synthLabels() *Labels {
	l := &Labels{Schema: LabelsSchema}
	for _, c := range synthCauses {
		for setting := range 5 {
			for rep := range 3 {
				l.Cases = append(l.Cases, Label{
					Case:    fmt.Sprintf("%s-s%d-r%d", c.kernel, setting, rep),
					Cause:   c.cause,
					Knob:    c.knob,
					Setting: float64(setting),
					Kernel:  c.kernel,
					Expect:  c.expect,
				})
			}
		}
	}
	return l
}

// oracleReport is the report a perfect advise would write for l: the
// expected rules fire on the planted kernel, ranked first, with a share
// that grows with the knob, and nothing else fires.
func oracleReport(l Label) *advise.Report {
	r := &advise.Report{Items: []advise.Item{}}
	if l.Setting == 0 {
		return r
	}
	for i, id := range l.Expect {
		r.Items = append(r.Items, advise.Item{
			Rule:           id,
			Severity:       advise.SeverityCost,
			Category:       advise.CategoryCompute,
			Location:       advise.Location{Kernel: l.Kernel},
			Finding:        "synthetic",
			ShareOfProfile: 10*l.Setting - float64(i),
		})
	}
	return r
}

func reportsFor(l *Labels, report func(Label) *advise.Report) map[string]*advise.Report {
	m := make(map[string]*advise.Report)
	for _, c := range l.Cases {
		m[c.Case] = report(c)
	}
	return m
}

func mustRules(t *testing.T) []Rule {
	t.Helper()
	rules, err := Rules()
	if err != nil {
		t.Fatal(err)
	}
	return rules
}

func score(t *testing.T, l *Labels, reports map[string]*advise.Report) *Scorecard {
	t.Helper()
	sc, err := Score(mustRules(t), l, reports, 1)
	if err != nil {
		t.Fatal(err)
	}
	return sc
}

func ruleRow(t *testing.T, sc *Scorecard, id string) RuleScore {
	t.Helper()
	for _, r := range sc.Rules {
		if r.Rule == id {
			return r
		}
	}
	t.Fatalf("no row for %s", id)
	return RuleScore{}
}

// TestScorerControls is the scorer's own G0 gate. The oracle control must
// score 1; the shuffled-label mutant must score at chance; the every-rule
// mutant must score recall 1 at the base rate. A scorer whose shuffled
// score came near the oracle's would be reading something other than the
// reports.
func TestScorerControls(t *testing.T) {
	labels := synthLabels()
	oracle := reportsFor(labels, oracleReport)

	t.Run("oracle", func(t *testing.T) {
		sc := score(t, labels, oracle)
		if sc.Precision() != 1 || sc.Recall() != 1 {
			t.Fatalf("oracle precision %v recall %v, want 1 and 1", sc.Precision(), sc.Recall())
		}
		// Three one-rule causes and one two-rule cause, 4 nonzero settings x 3.
		if sc.TP != (3+2)*4*3 || sc.Cases != 60 {
			t.Errorf("TP %d over %d cases, want 60 over 60", sc.TP, sc.Cases)
		}
		for _, r := range sc.Rules {
			if r.KnobZeroFired != 0 || r.KnobZero != 3 {
				t.Errorf("%s: knob-0 fired %d of %d, want 0 of 3", r.Rule, r.KnobZeroFired, r.KnobZero)
			}
			if r.RankFirst != r.TP && r.Rule != "short-sequence" {
				t.Errorf("%s: ranked first %d of %d", r.Rule, r.RankFirst, r.TP)
			}
			if r.Tau < 0.8 || r.TauLo < 0.8 {
				t.Errorf("%s: tau %.3f [%.3f, %.3f], want >= 0.8", r.Rule, r.Tau, r.TauLo, r.TauHi)
			}
		}
		// Precision means something only above chance.
		if sc.PrecisionLo <= sc.Chance {
			t.Errorf("oracle precision interval [%.3f, %.3f] reaches chance %.3f", sc.PrecisionLo, sc.PrecisionHi, sc.Chance)
		}
	})

	t.Run("shuffled labels", func(t *testing.T) {
		shuffled := &Labels{Schema: LabelsSchema, Cases: append([]Label(nil), labels.Cases...)}
		rng := rand.New(rand.NewPCG(7, 7))
		perm := rng.Perm(len(shuffled.Cases))
		for i, p := range perm {
			// Keep each case id and its planted kernel, which belong to the
			// capture; move the truth.
			c := labels.Cases[p]
			c.Case = labels.Cases[i].Case
			c.Kernel = labels.Cases[i].Kernel
			shuffled.Cases[i] = c
		}
		sc := score(t, shuffled, oracle)
		t.Logf("shuffled: precision %.3f [%.3f, %.3f], chance %.3f, base rate %.3f", sc.Precision(), sc.PrecisionLo, sc.PrecisionHi, sc.Chance, sc.BaseRate)
		if sc.Chance < sc.PrecisionLo || sc.Chance > sc.PrecisionHi {
			t.Errorf("shuffled precision %.3f [%.3f, %.3f] excludes chance %.3f", sc.Precision(), sc.PrecisionLo, sc.PrecisionHi, sc.Chance)
		}
		if sc.PrecisionHi >= 0.9 {
			t.Fatalf("shuffled precision interval reaches %.3f, near the oracle: the scorer is broken", sc.PrecisionHi)
		}
	})

	t.Run("every rule fires", func(t *testing.T) {
		all := func(l Label) *advise.Report {
			r := &advise.Report{}
			for _, c := range synthCauses {
				for _, id := range c.expect {
					r.Items = append(r.Items, advise.Item{Rule: id, Severity: advise.SeverityCost, Location: advise.Location{Kernel: l.Kernel}, Finding: "synthetic"})
				}
			}
			return r
		}
		sc := score(t, labels, reportsFor(labels, all))
		if sc.Recall() != 1 {
			t.Errorf("recall %v, want 1", sc.Recall())
		}
		if math.Abs(sc.Precision()-sc.BaseRate) > 1e-9 {
			t.Errorf("precision %.4f, want the base rate %.4f", sc.Precision(), sc.BaseRate)
		}
		for _, r := range sc.Rules {
			if r.KnobZeroFired != r.KnobZero {
				t.Errorf("%s: knob-0 fired %d of %d, want every one", r.Rule, r.KnobZeroFired, r.KnobZero)
			}
		}
	})

	t.Run("knob order reversed", func(t *testing.T) {
		// The scorer must read the knob from the labels, not infer it from
		// the reports' own ordering: reversing the knob turns tau negative.
		rev := &Labels{Schema: LabelsSchema}
		for _, c := range labels.Cases {
			c.Setting = 4 - c.Setting
			rev.Cases = append(rev.Cases, c)
		}
		// Keep the reports of the original settings; truth moves with the
		// labels, so only the dose ordering is under test here.
		sc := score(t, rev, oracle)
		for _, r := range sc.Rules {
			if !(r.Tau < 0) {
				t.Errorf("%s: tau %.3f with the knob reversed, want negative", r.Rule, r.Tau)
			}
		}
	})

	t.Run("report read, not manifest", func(t *testing.T) {
		// Dropping the expected finding from one report must cost recall.
		dropped := reportsFor(labels, oracleReport)
		id := "k03-s4-r0"
		dropped[id] = &advise.Report{}
		sc := score(t, labels, dropped)
		if got := ruleRow(t, sc, "spill"); got.FN != 1 {
			t.Errorf("spill FN = %d after dropping its finding from %s, want 1", got.FN, id)
		}
	})

	t.Run("unknown rule fails", func(t *testing.T) {
		bad := reportsFor(labels, oracleReport)
		bad["k01-s1-r0"].Items[0].Rule = "not-a-rule"
		if _, err := Score(mustRules(t), labels, bad, 1); err == nil {
			t.Fatal("scored a report firing a rule missing from the table")
		}
	})

	t.Run("missing report fails", func(t *testing.T) {
		short := reportsFor(labels, oracleReport)
		delete(short, "k01-s1-r0")
		if _, err := Score(mustRules(t), labels, short, 1); err == nil {
			t.Fatal("scored a corpus with a case missing its report")
		}
	})
}

// TestScoreFindsGroupedAndPairFindings checks that a firing inside a
// grouped finding or on a kernel pair counts for the planted kernel, and
// that the rank is the holding finding's among attributed findings.
func TestScoreFindsGroupedAndPairFindings(t *testing.T) {
	r := &advise.Report{Items: []advise.Item{
		{Rule: "imad-wide", NoRuntimeAttribution: true, Location: advise.Location{Kernel: "k"}},
		{Rule: "capture-idle"},
		{Rule: "spill", Patterns: []advise.Item{{Rule: "spill", Location: advise.Location{Kernel: "other"}}, {Rule: "spill", Location: advise.Location{Kernel: "k"}, DeviceTimeNanos: 9}}},
		{Rule: "round-trip", Location: advise.Location{Kernel: "a -> k"}},
	}}
	tests := []struct {
		rule string
		want Firing
	}{
		{"imad-wide", Firing{Fired: true, Rank: 0}},
		{"capture-idle", Firing{Fired: true, Rank: 1}},
		{"spill", Firing{Fired: true, Rank: 2, Dose: 9}},
		{"round-trip", Firing{Fired: true, Rank: 3}},
		{"latency-bound", Firing{}},
	}
	for _, tt := range tests {
		if got := fire(r, tt.rule, "k"); got != tt.want {
			t.Errorf("fire(%s) = %+v, want %+v", tt.rule, got, tt.want)
		}
	}
}

func TestKendallTauB(t *testing.T) {
	tests := []struct {
		name string
		x, y []float64
		want float64
	}{
		{"concordant", []float64{1, 2, 3, 4}, []float64{1, 2, 3, 4}, 1},
		{"discordant", []float64{1, 2, 3, 4}, []float64{4, 3, 2, 1}, -1},
		{"constant", []float64{1, 2, 3}, []float64{5, 5, 5}, math.NaN()},
		{"ties", []float64{0, 0, 1, 1}, []float64{0, 0, 1, 1}, 1},
	}
	for _, tt := range tests {
		got := kendallTauB(tt.x, tt.y)
		if math.IsNaN(tt.want) != math.IsNaN(got) || (!math.IsNaN(got) && math.Abs(got-tt.want) > 1e-12) {
			t.Errorf("%s: tau = %v, want %v", tt.name, got, tt.want)
		}
	}
}

func gz(t *testing.T, b []byte) []byte {
	t.Helper()
	var buf bytes.Buffer
	z := gzip.NewWriter(&buf)
	z.Write(b)
	if err := z.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

// TestCheckBlind checks that a label token planted in a capture is found,
// including through gzip, which hides it from a plain byte search.
func TestCheckBlind(t *testing.T) {
	labels := synthLabels()
	tests := []struct {
		name  string
		file  []byte
		leaks int
	}{
		{"clean", []byte("kernel k01 grid 1 block 32 spill"), 0},
		{"cause in kernel name", []byte("kernel register_spill_k03"), 1},
		{"knob as profile label", []byte("label maxrregcount=32"), 1},
		{"cause inside gzip", gz(t, []byte("kernel Barrier-Stall")), 1},
		{"double gzip", gz(t, gz(t, []byte("launch-overhead"))), 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := CheckBlind(labels, map[string][]byte{"capture": tt.file})
			if len(got) != tt.leaks {
				t.Errorf("leaks = %v, want %d", got, tt.leaks)
			}
		})
	}
}

// TestLoadCorpus writes a corpus to disk and loads it, then checks that a
// changed report fails its digest.
func TestLoadCorpus(t *testing.T) {
	dir := t.TempDir()
	labels := synthLabels()
	m := Manifest{Schema: ManifestSchema}
	captures := make(map[string][]byte)
	for _, l := range labels.Cases {
		rep, err := oracleReport(l).JSON()
		if err != nil {
			t.Fatal(err)
		}
		capture := gz(t, []byte("pprof for "+l.Kernel))
		write := func(name string, data []byte) string {
			if err := os.WriteFile(filepath.Join(dir, name), data, 0o644); err != nil {
				t.Fatal(err)
			}
			sum := sha256.Sum256(data)
			return hex.EncodeToString(sum[:])
		}
		c := Case{ID: l.Case, Report: l.Case + ".json", Capture: l.Case + ".pprof"}
		c.ReportSHA256 = write(c.Report, []byte(rep))
		c.CaptureSHA256 = write(c.Capture, capture)
		captures[c.Capture] = capture
		m.Cases = append(m.Cases, c)
	}
	writeJSON := func(name string, v any) string {
		data, err := json.MarshalIndent(v, "", "  ")
		if err != nil {
			t.Fatal(err)
		}
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, data, 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	mp := writeJSON("manifest.json", m)
	lp := writeJSON("labels.json", labels)

	gotM, err := ReadManifest(mp)
	if err != nil {
		t.Fatal(err)
	}
	gotL, err := ReadLabels(lp)
	if err != nil {
		t.Fatal(err)
	}
	reports, err := LoadReports(gotM, dir)
	if err != nil {
		t.Fatal(err)
	}
	sc := score(t, gotL, reports)
	if sc.Precision() != 1 || sc.Recall() != 1 {
		t.Fatalf("loaded oracle scored precision %v recall %v", sc.Precision(), sc.Recall())
	}
	if leaks := CheckBlind(gotL, captures); len(leaks) != 0 {
		t.Fatalf("synthetic captures leak labels: %v", leaks)
	}
	if strings.Contains(string(mustRead(t, mp)), "latency-tiny-grid") {
		t.Fatal("manifest holds a label")
	}

	// Mutant: a report changed after the manifest was written.
	if err := os.WriteFile(filepath.Join(dir, m.Cases[0].Report), []byte(`{"items":[]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadReports(gotM, dir); err == nil || !strings.Contains(err.Error(), "sha256") {
		t.Fatalf("changed report loaded: %v", err)
	}
}

func mustRead(t *testing.T, p string) []byte {
	t.Helper()
	b, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	return b
}
