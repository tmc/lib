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
// kernel name, each expected to fire the listed rules and confirmed by a
// counter none of them reads.
var synthCauses = []struct {
	cause, knob, kernel, confirm string
	expect                       []string
}{
	{"latency-tiny-grid", "ctas", "k01", "sm__cycles_active.avg", []string{"latency-bound"}},
	{"launch-overhead", "kernels-per-step", "k02", "host-clock step time", []string{"chain-fusion", "short-sequence"}},
	{"register-spill", "maxrregcount", "k03", "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum", []string{"spill"}},
	{"barrier-stall", "syncs-per-iter", "k04", "IKET warp skew", []string{"stall-wait"}},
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
					Confirm: c.confirm,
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

func TestLabelCircular(t *testing.T) {
	rules := make(map[string]Rule)
	for _, r := range mustRules(t) {
		rules[r.ID] = r
	}
	tests := []struct {
		name, rule, confirm string
		want                bool
	}{
		{"no counter", "spill", "", true},
		{"blank counter", "spill", "  ", true},
		{"input source", "spill", "SASS", true},
		{"input source, other case", "stall-mem", "pc samples", true},
		{"input metric", "stall-wait", "pc samples stall_barrier on a separate pass", true},
		{"input metric glob", "counter-joint-limit", "launch__occupancy_limit_registers", true},
		{"input file", "capture-lossy", "capture-status.json", true},
		{"independent counter", "spill", "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum", false},
		{"independent host clock", "chain-fusion", "host-clock step time", false},
		{"part of a word", "spill", "ass", false},
		{"longer metric", "stall-wait", "stall_barrier_ratio", false},
		{"other rule's input", "latency-bound", "stall_barrier", false},
	}
	for _, tt := range tests {
		r, ok := rules[tt.rule]
		if !ok {
			t.Fatalf("%s: no rule %s", tt.name, tt.rule)
		}
		l := Label{Case: "a", Cause: "c", Knob: "k", Setting: 1, Expect: []string{tt.rule}, Confirm: tt.confirm}
		if got := l.Circular(r); got != tt.want {
			t.Errorf("%s: Label{Confirm: %q}.Circular(%s reading %q) = %v, want %v", tt.name, tt.confirm, r.ID, r.Inputs, got, tt.want)
		}
	}
}

// TestScoreExcludesCircular checks that a case with no confirming counter,
// or one confirmed by an input of the rule under test, is counted CIRCULAR
// for that rule and moves none of its rates. advise here misses the cause
// on every nonzero setting of one kernel and fires on its knob-0 cases, so
// a scorer that kept a circular case would score FN 12 and FP 3.
func TestScoreExcludesCircular(t *testing.T) {
	tests := []struct {
		name, kernel, rule, confirm string
		circular                    bool
		total                       int // circular (case, rule) pairs over all 5 rules
		// baseRate and chance are over the pairs left: 60 positives less
		// the 12 a circular planted rule loses, over 300 pairs less total.
		// Chance sums each rule's fired x positive / its own pairs left.
		baseRate, chance float64
	}{
		{"independent", "k03", "spill", "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum", false, 0, 60.0 / 300, (4*144.0/60 + 3*12.0/60) / 51},
		{"unconfirmed", "k03", "spill", "", true, 15 * 5, 48.0 / 225, 4 * 144.0 / 45 / 48},
		{"rule input", "k03", "spill", "SASS", true, 15, 48.0 / 285, 4 * 144.0 / 60 / 48},
		{"rule input metric", "k04", "stall-wait", "pc samples stall_barrier", true, 15, 48.0 / 285, 4 * 144.0 / 60 / 48},
		{"other rule's input", "k04", "stall-wait", "SASS", false, 15, 60.0 / 285, (144.0/45 + 3*144.0/60 + 3*12.0/60) / 51},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			labels := synthLabels()
			for i, l := range labels.Cases {
				if l.Kernel == tt.kernel {
					labels.Cases[i].Confirm = tt.confirm
				}
			}
			reports := reportsFor(labels, func(l Label) *advise.Report {
				if l.Kernel != tt.kernel {
					return oracleReport(l)
				}
				r := &advise.Report{}
				if l.Setting == 0 {
					r.Items = []advise.Item{{Rule: tt.rule, Severity: advise.SeverityCost, Location: advise.Location{Kernel: l.Kernel}}}
				}
				return r
			})
			sc := score(t, labels, reports)
			r := ruleRow(t, sc, tt.rule)
			if tt.circular {
				if r.Circular != 15 || r.TP+r.FP+r.FN != 0 || r.KnobZero != 0 || r.TauN != 0 {
					t.Errorf("%s: circular %d TP %d FP %d FN %d knob-0 %d tau n %d, want 15 circular and nothing scored", r.Rule, r.Circular, r.TP, r.FP, r.FN, r.KnobZero, r.TauN)
				}
				if sc.Planted != 4 || !math.IsNaN(r.Recall()) {
					t.Errorf("planted %d, %s recall %v; want 4 and NaN", sc.Planted, r.Rule, r.Recall())
				}
			} else if r.Circular != 0 || r.FN != 12 || r.FP != 3 || r.KnobZeroFired != 3 {
				t.Errorf("%s: circular %d FN %d FP %d knob-0 fired %d, want 0, 12, 3 and 3", r.Rule, r.Circular, r.FN, r.FP, r.KnobZeroFired)
			}
			if sc.Circular != tt.total || sc.Cases != 60 {
				t.Errorf("scorecard circular %d over %d cases, want %d over 60", sc.Circular, sc.Cases, tt.total)
			}
			if math.Abs(sc.BaseRate-tt.baseRate) > 1e-12 || math.Abs(sc.Chance-tt.chance) > 1e-12 {
				t.Errorf("base rate %.6f chance %.6f, want %.6f and %.6f", sc.BaseRate, sc.Chance, tt.baseRate, tt.chance)
			}
			// Every case left is the oracle's, so precision and recall, and
			// every bootstrap resample of them, are 1 once the planted
			// rule's cases are excluded.
			if tt.circular && (sc.Precision() != 1 || sc.Recall() != 1 || sc.PrecisionLo != 1 || sc.RecallLo != 1) {
				t.Errorf("precision %v [%v, %v] recall %v [%v, %v] with the missed cases excluded, want 1",
					sc.Precision(), sc.PrecisionLo, sc.PrecisionHi, sc.Recall(), sc.RecallLo, sc.RecallHi)
			}
		})
	}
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
		{Rule: "chain-fusion", Location: advise.Location{Kernel: "a -> b -> k"}, DeviceTimeNanos: 15},
	}}
	tests := []struct {
		rule string
		want Firing
	}{
		{"imad-wide", Firing{Fired: true, Rank: 0}},
		{"capture-idle", Firing{Fired: true, Rank: 1}},
		{"spill", Firing{Fired: true, Rank: 2, Dose: 9}},
		{"round-trip", Firing{Fired: true, Rank: 3}},
		{"chain-fusion", Firing{Fired: true, Rank: 4, Dose: 15}},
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

// TestScoreUnmodeledCausesAndNulls checks that positive cases of a planted
// cause with no advise rule (empty Expect) count as recall misses in
// UnmodeledFN and CauseScore, and that CauseNull cases separate Cost/Read-first
// false positives from Context findings.
func TestScoreUnmodeledCausesAndNulls(t *testing.T) {
	labels := &Labels{Schema: LabelsSchema, Cases: []Label{
		{Case: "sp0", Cause: "register-spill", Knob: "maxrregcount", Setting: 0, Kernel: "k07", Expect: []string{"spill"}, Confirm: "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"},
		{Case: "sp1", Cause: "register-spill", Knob: "maxrregcount", Setting: 1, Kernel: "k07", Expect: []string{"spill"}, Confirm: "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"},
		{Case: "mb0", Cause: "memory-bound-stream", Knob: "bytes-per-flop", Setting: 0, Kernel: "k01", Expect: nil, Confirm: "dram__throughput.avg.pct_of_peak_sustained_elapsed"},
		{Case: "mb1", Cause: "memory-bound-stream", Knob: "bytes-per-flop", Setting: 1, Kernel: "k01", Expect: nil, Confirm: "dram__throughput.avg.pct_of_peak_sustained_elapsed"},
		{Case: "mb2", Cause: "memory-bound-stream", Knob: "bytes-per-flop", Setting: 2, Kernel: "k01", Expect: nil, Confirm: "dram__throughput.avg.pct_of_peak_sustained_elapsed"},
		{Case: "n01", Cause: CauseNull, Knob: "null-gemm", Setting: 0, Kernel: "", Expect: nil, Confirm: "sm__pipe_tensor_op_hmma_cycles_active.avg"},
		{Case: "n02", Cause: CauseNull, Knob: "null-red", Setting: 0, Kernel: "", Expect: nil, Confirm: "dram__throughput.avg.pct_of_peak_sustained_elapsed"},
	}}
	reports := map[string]*advise.Report{
		"sp0": {},
		"sp1": {Items: []advise.Item{{Rule: "spill", Severity: advise.SeverityReadFirst, Location: advise.Location{Kernel: "k07"}, ShareOfProfile: 80}}},
		"mb0": {},
		"mb1": {},
		"mb2": {},
		// n01 emits a Context finding (tensor-path) and no Cost finding.
		"n01": {Items: []advise.Item{{Rule: "tensor-path", Severity: advise.SeverityContext, NoRuntimeAttribution: true, Location: advise.Location{Kernel: "gemm"}}}},
		// n02 emits a Cost false positive (stall-mem).
		"n02": {Items: []advise.Item{{Rule: "stall-mem", Severity: advise.SeverityCost, Location: advise.Location{Kernel: "red"}, ShareOfProfile: 60}}},
	}
	sc := score(t, labels, reports)
	if sc.NullCases != 2 {
		t.Errorf("NullCases = %d, want 2", sc.NullCases)
	}
	if sc.UnmodeledFN != 2 {
		t.Errorf("UnmodeledFN = %d, want 2 (mb1 and mb2 have no rule)", sc.UnmodeledFN)
	}
	if got, want := sc.Recall(), 1.0; got != want {
		t.Errorf("Recall() = %v, want %v", got, want)
	}
	if got, want := sc.RecallAllCauses(), 1.0/3.0; math.Abs(got-want) > 1e-12 {
		t.Errorf("RecallAllCauses() = %v, want %v (1 TP over 1 modeled + 2 unmodeled)", got, want)
	}
	tp := ruleRow(t, sc, "tensor-path")
	if tp.FP != 0 || tp.NullCostFired != 0 || tp.NullContextFired != 1 || tp.NullCases != 2 || tp.NullFPRate() != 0 {
		t.Errorf("tensor-path on null: FP=%d NullCost=%d NullContext=%d/%d NullFPRate=%v, want 0, 0, 1/2, 0",
			tp.FP, tp.NullCostFired, tp.NullContextFired, tp.NullCases, tp.NullFPRate())
	}
	sm := ruleRow(t, sc, "stall-mem")
	if sm.FP != 1 || sm.NullCostFired != 1 || sm.NullContextFired != 0 || sm.NullCases != 2 || sm.NullFPRate() != 0.5 {
		t.Errorf("stall-mem on null: FP=%d NullCost=%d NullContext=%d/%d NullFPRate=%v, want 1, 1, 0/2, 0.5",
			sm.FP, sm.NullCostFired, sm.NullContextFired, sm.NullCases, sm.NullFPRate())
	}
	var mbCause *CauseScore
	for i := range sc.Causes {
		if sc.Causes[i].Cause == "memory-bound-stream" {
			mbCause = &sc.Causes[i]
		}
	}
	if mbCause == nil || !mbCause.NoRule || mbCause.Positives != 2 || mbCause.Recalled != 0 || mbCause.Recall() != 0 {
		t.Fatalf("memory-bound-stream cause row = %+v, want NoRule=true Positives=2 Recalled=0 Recall=0", mbCause)
	}

	// Reject a malformed CauseNull case with nonzero setting.
	badLabels := &Labels{Schema: LabelsSchema, Cases: []Label{
		{Case: "n01", Cause: CauseNull, Knob: "null-gemm", Setting: 1, Confirm: "x"},
	}}
	if _, err := Score(mustRules(t), badLabels, reports, 1); err == nil {
		t.Fatal("accepted CauseNull case with nonzero setting")
	}
}

func TestManifestAndLabelsRejectMalformed(t *testing.T) {
	dir := t.TempDir()
	write := func(name, content string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	badManifests := []struct {
		name, body, wantErr string
	}{
		{"bad schema", `{"schema":"wrong","cases":[]}`, "schema"},
		{"duplicate id", `{"schema":"advisecheck-manifest/v1","cases":[{"id":"a","report":"a.json","report_sha256":"` + strings.Repeat("0", 64) + `"},{"id":"a","report":"a.json","report_sha256":"` + strings.Repeat("0", 64) + `"}]}`, "duplicate"},
		{"short sha256", `{"schema":"advisecheck-manifest/v1","cases":[{"id":"a","report":"a.json","report_sha256":"1234"}]}`, "malformed sha256"},
		{"unknown field", `{"schema":"advisecheck-manifest/v1","extra":1,"cases":[]}`, "unknown field"},
		{"trailing bytes", `{"schema":"advisecheck-manifest/v1","cases":[]}{}`, "trailing data"},
	}
	for _, tc := range badManifests {
		p := write("m-"+tc.name+".json", tc.body)
		if _, err := ReadManifest(p); err == nil || !strings.Contains(err.Error(), tc.wantErr) {
			t.Errorf("ReadManifest(%s): err = %v, want substring %q", tc.name, err, tc.wantErr)
		}
	}
	badLabels := []struct {
		name, body, wantErr string
	}{
		{"bad schema", `{"schema":"wrong","cases":[]}`, "schema"},
		{"missing cause", `{"schema":"advisecheck-labels/v1","cases":[{"case":"a","knob":"k"}]}`, "cause and knob"},
		{"duplicate case", `{"schema":"advisecheck-labels/v1","cases":[{"case":"a","cause":"c","knob":"k"},{"case":"a","cause":"c","knob":"k"}]}`, "duplicate"},
		{"unknown field", `{"schema":"advisecheck-labels/v1","truth":1,"cases":[]}`, "unknown field"},
	}
	for _, tc := range badLabels {
		p := write("l-"+tc.name+".json", tc.body)
		if _, err := ReadLabels(p); err == nil || !strings.Contains(err.Error(), tc.wantErr) {
			t.Errorf("ReadLabels(%s): err = %v, want substring %q", tc.name, err, tc.wantErr)
		}
	}
}

func TestFireKernelPatternsInheritsKernelDose(t *testing.T) {
	rep := &advise.Report{
		Items: []advise.Item{
			{
				Rule:            "kernel-patterns",
				Severity:        advise.SeverityCost,
				Location:        advise.Location{Kernel: "k03"},
				DeviceTimeNanos: 850_000,
				ShareOfProfile:  85.0,
				Patterns: []advise.Item{
					{
						Rule:     "latency-bound",
						Severity: advise.SeverityCost,
						Location: advise.Location{Kernel: "k03"},
					},
					{
						Rule:     "sub-warp-grid",
						Severity: advise.SeverityCost,
						Location: advise.Location{Kernel: "k03"},
					},
				},
			},
		},
	}
	f := fire(rep, "latency-bound", "k03")
	if !f.Fired || f.Rank != 1 || f.Dose != 85.0 {
		t.Fatalf("fire(latency-bound) inside kernel-patterns = %+v, want Fired=true Rank=1 Dose=85.0", f)
	}
}
