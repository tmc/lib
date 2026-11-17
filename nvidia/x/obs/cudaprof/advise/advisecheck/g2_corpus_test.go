package advisecheck_test

import (
	"bytes"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise/advisecheck"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

func TestG2L4Corpus(t *testing.T) {
	dir := filepath.Join("testdata", "g2_l4")
	manifestPath := filepath.Join(dir, "manifest.json")

	m, err := advisecheck.ReadManifest(manifestPath)
	if err != nil {
		t.Fatalf("ReadManifest: %v", err)
	}
	if len(m.Cases) != 183 {
		t.Fatalf("len(m.Cases) = %d, want 183", len(m.Cases))
	}
	for _, c := range m.Cases {
		if c.Capture != "" {
			t.Fatalf("case %s names binary capture %q in git manifest; want empty path with sha256 only", c.ID, c.Capture)
		}
		if len(c.CaptureSHA256) != 64 {
			t.Fatalf("case %s missing 64-hex capture_sha256: %q", c.ID, c.CaptureSHA256)
		}
	}

	labels, err := advisecheck.ReadLabels(filepath.Join(dir, "labels.json"))
	if err != nil {
		t.Fatalf("ReadLabels: %v", err)
	}

	// Planted CUDA sources must stay blind of ground-truth cause and knob tokens.
	cuFiles, err := filepath.Glob(filepath.Join("testdata", "planted", "*.cu"))
	if err != nil || len(cuFiles) == 0 {
		t.Fatalf("glob planted/*.cu: files=%d err=%v", len(cuFiles), err)
	}
	cuMap := make(map[string][]byte, len(cuFiles))
	for _, cu := range cuFiles {
		raw, err := os.ReadFile(cu)
		if err != nil {
			t.Fatal(err)
		}
		cuMap[filepath.Base(cu)] = raw
	}
	if hits := advisecheck.CheckBlind(labels, cuMap); len(hits) > 0 {
		t.Fatalf("label leak in planted sources: %+v", hits)
	}

	reports, err := advisecheck.LoadReports(m, dir)
	if err != nil {
		t.Fatalf("LoadReports: %v", err)
	}
	rules, err := advisecheck.Rules()
	if err != nil {
		t.Fatalf("Rules: %v", err)
	}
	sc, err := advisecheck.Score(rules, labels, reports, 1)
	if err != nil {
		t.Fatalf("Score: %v", err)
	}
	if sc.Circular != 0 {
		t.Fatalf("Circular = %d, want 0", sc.Circular)
	}
	if sc.NullCases != 9 {
		t.Fatalf("NullCases = %d, want 9 (3 tuned baselines x 3 replicates)", sc.NullCases)
	}
	if sc.UnmodeledFN != 24 {
		t.Fatalf("UnmodeledFN = %d, want 24 (memory-bound-stream 12 + l2-thrash 12)", sc.UnmodeledFN)
	}
	if !(sc.RecallAllCauses() < sc.Recall()) {
		t.Fatalf("RecallAllCauses (%v) must be strictly below modeled Recall (%v)", sc.RecallAllCauses(), sc.Recall())
	}

	// §5 Dose-response mutant: reversing knob order in labels must negate Kendall tau.
	maxByCause := make(map[string]float64)
	for _, lc := range labels.Cases {
		if lc.Setting > maxByCause[lc.Cause] {
			maxByCause[lc.Cause] = lc.Setting
		}
	}
	revLabels := &advisecheck.Labels{
		Schema: labels.Schema,
		Cases:  make([]advisecheck.Label, len(labels.Cases)),
	}
	for i, lc := range labels.Cases {
		lc.Setting = maxByCause[lc.Cause] - lc.Setting
		revLabels.Cases[i] = lc
	}
	revSC, err := advisecheck.Score(rules, revLabels, reports, 1)
	if err != nil {
		t.Fatalf("Score(revLabels): %v", err)
	}
	revByRule := make(map[string]float64)
	for _, r := range revSC.Rules {
		revByRule[r.Rule] = r.Tau
	}
	checkedTau := 0
	for _, r := range sc.Rules {
		if !math.IsNaN(r.Tau) && r.Tau >= 0.5 {
			checkedTau++
			gotRev := revByRule[r.Rule]
			if math.IsNaN(gotRev) || gotRev >= 0 || math.Abs(gotRev+r.Tau) > 1e-9 {
				t.Errorf("rule %s forward tau=%.4f, reversed-knob tau=%.4f; want -%.4f", r.Rule, r.Tau, gotRev, r.Tau)
			}
		}
	}
	if checkedTau == 0 {
		t.Fatal("expected at least one planted rule with tau >= 0.5 on G2 L4 corpus")
	}

	// §5 Scorer control on real L4 reports: shuffling labels collapses precision near chance.
	shuf := &advisecheck.Labels{
		Schema: labels.Schema,
		Cases:  make([]advisecheck.Label, len(labels.Cases)),
	}
	copy(shuf.Cases, labels.Cases)
	rng := rand.New(rand.NewPCG(7, 11))
	perm := rng.Perm(len(shuf.Cases))
	for i, p := range perm {
		shuf.Cases[i].Case = labels.Cases[p].Case
	}
	shufSC, err := advisecheck.Score(rules, shuf, reports, 1)
	if err != nil {
		t.Fatalf("Score(shuf): %v", err)
	}
	if shufSC.Precision() >= sc.Precision()-0.05 {
		t.Fatalf("shuffled L4 labels precision = %.3f, too close to true precision %.3f (chance %.3f)",
			shufSC.Precision(), sc.Precision(), sc.Chance)
	}

	// §3.6 Golden scorecard check.
	var gotBuf bytes.Buffer
	if err := sc.WriteText(&gotBuf); err != nil {
		t.Fatal(err)
	}
	goldenPath := filepath.Join(dir, "scorecard.golden")
	wantBytes, err := os.ReadFile(goldenPath)
	if err != nil {
		t.Fatalf("read %s: %v", goldenPath, err)
	}
	if !bytes.Equal(gotBuf.Bytes(), wantBytes) {
		t.Fatalf("scorecard drifted from %s:\ngot:\n%s\nwant:\n%s", goldenPath, gotBuf.String(), string(wantBytes))
	}
}
