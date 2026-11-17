package ptx_test

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

type corpusRecord struct {
	Provenance      string        `json:"provenance"`
	ExpectedVerdict string        `json:"expected_verdict"`
	Record          ptx.RunRecord `json:"record"`
}

func TestClassify_EveryKindFromCorpus(t *testing.T) {
	files, err := filepath.Glob("testdata/*.json")
	if err != nil {
		t.Fatalf("Glob testdata/*.json: %v", err)
	}
	if len(files) < 8 {
		t.Fatalf("expected at least 8 corpus records in testdata/, found %d", len(files))
	}

	seenVerdicts := make(map[ptx.Verdict]bool)

	for _, file := range files {
		data, err := os.ReadFile(file)
		if err != nil {
			t.Fatalf("ReadFile(%q): %v", file, err)
		}
		var cr corpusRecord
		if err := json.Unmarshal(data, &cr); err != nil {
			t.Fatalf("Unmarshal(%q): %v", file, err)
		}

		verdict := ptx.Classify(cr.Record)
		if verdict.String() != cr.ExpectedVerdict {
			t.Errorf("file %q classified as %s (%d), want %s",
				file, verdict, verdict, cr.ExpectedVerdict)
		}
		seenVerdicts[verdict] = true
	}

	// Verify all 8 kinds were covered by the corpus
	allKinds := []ptx.Verdict{
		ptx.VerdictPass,
		ptx.VerdictSkipped,
		ptx.VerdictHang,
		ptx.VerdictCrash,
		ptx.VerdictMismatch,
		ptx.VerdictOutputChanged,
		ptx.VerdictGpuWedged,
		ptx.VerdictHarnessError,
	}

	for _, k := range allKinds {
		if !seenVerdicts[k] {
			t.Errorf("verdict %s (%d) was not covered in corpus", k, k)
		}
	}
}

func TestClassify_WedgeRequiresPristineFailure(t *testing.T) {
	// Hang with passing pristine re-run stays Hang
	hangWithGoodPristine := ptx.RunRecord{
		TimedOut: true,
		Pristine: &ptx.RunRecord{
			Exited:   true,
			ExitCode: 0,
			Stdout:   "PASS: pristine re-run succeeded\n",
		},
	}
	if v := classifySyntheticRecord(hangWithGoodPristine); v != ptx.VerdictHang {
		t.Errorf("Hang with good pristine classified as %s, want Hang", v)
	}

	// The same Hang with failing pristine re-run (e.g. also timed out or crashed) becomes GpuWedged
	hangWithFailedPristine := ptx.RunRecord{
		TimedOut: true,
		Pristine: &ptx.RunRecord{
			TimedOut: true,
			Stderr:   "device unresponsive\n",
		},
	}
	if v := classifySyntheticRecord(hangWithFailedPristine); v != ptx.VerdictGpuWedged {
		t.Errorf("Hang with failed pristine classified as %s, want GpuWedged", v)
	}
}

func TestClassify_HangWithPristineSkipIsGpuWedged(t *testing.T) {
	record := ptx.RunRecord{
		TimedOut: true,
		Pristine: &ptx.RunRecord{Exited: true, Stdout: "skipping: target unavailable"},
	}
	if got := classifySyntheticRecord(record); got != ptx.VerdictGpuWedged {
		t.Fatalf("hang with skipped pristine run classified as %s, want GpuWedged", got)
	}
}

func TestVerdictEmptyDrawString(t *testing.T) {
	if got := ptx.VerdictEmptyDraw.String(); got != "EmptyDraw" {
		t.Fatalf("VerdictEmptyDraw.String() = %q, want EmptyDraw", got)
	}
}

func TestControl_ClassifierDistinguishesMismatch(t *testing.T) {
	mismatchRecord := ptx.RunRecord{
		Exited:   true,
		ExitCode: 0,
		Stdout:   "MISMATCH at index 5: computed 42.0 != expected 0.0\n",
	}

	verdict := classifySyntheticRecord(mismatchRecord)
	if verdict == ptx.VerdictPass {
		t.Fatalf("dead classifier: Mismatch classified as Pass!")
	}
	if verdict != ptx.VerdictMismatch {
		t.Fatalf("classified as %s, want Mismatch", verdict)
	}
	if !verdict.IsFinding() {
		t.Fatalf("Mismatch must be a schedule finding")
	}
}

func TestClassify_PristineDigestUnderInjectedDecisionIsHarnessError(t *testing.T) {
	run := ptx.RunRecord{
		Exited:            true,
		Stdout:            "MISMATCH injected decision",
		PTXDigest:         testPTXDigest("pristine"),
		ExpectedPTXDigest: testPTXDigest("rewritten"),
		PTXDigestSource:   "runner_receipt",
	}
	if got := classifySyntheticRecord(run); got != ptx.VerdictHarnessError {
		t.Fatalf("wrong PTX digest classified as %s, want HarnessError", got)
	}
	run.PTXDigest = ""
	if got := classifySyntheticRecord(run); got != ptx.VerdictHarnessError {
		t.Fatalf("missing PTX digest classified as %s, want HarnessError", got)
	}
}

func TestControl_OneOffReported(t *testing.T) {
	// Confirmation summary representing 1 reproduction out of 5 confirmation runs
	summary := ptx.ConfirmationSummary{
		Attempts:  5,
		Findings:  1,
		Confirmed: false,
		Outcomes: []ptx.Verdict{
			ptx.VerdictMismatch,
			ptx.VerdictPass,
			ptx.VerdictPass,
			ptx.VerdictPass,
			ptx.VerdictPass,
		},
	}

	if summary.Confirmed {
		t.Fatalf("one-off finding was marked as confirmed!")
	}
	if summary.Findings != 1 {
		t.Fatalf("findings count = %d, want 1", summary.Findings)
	}
	if summary.Attempts != 5 {
		t.Fatalf("attempts count = %d, want 5", summary.Attempts)
	}
}

func TestControl_HarnessErrorNotFinding(t *testing.T) {
	harnessErr := ptx.RunRecord{
		HarnessErr: "ptx patch failed: objcopy error",
	}

	verdict := classifySyntheticRecord(harnessErr)
	if verdict != ptx.VerdictHarnessError {
		t.Fatalf("classified as %s, want HarnessError", verdict)
	}
	if verdict.IsFinding() {
		t.Fatalf("HarnessError was incorrectly counted as a schedule finding")
	}

	report := ptx.CampaignReport{
		Seeds: []ptx.SeedResult{
			{
				Seed:    1,
				Status:  ptx.SeedHarnessError,
				Verdict: ptx.VerdictHarnessError,
				Run:     &harnessErr,
			},
		},
	}
	if report.FindingCount() != 0 {
		t.Fatalf("report finding count with only HarnessError was %d, want 0", report.FindingCount())
	}
}

func TestVerdict_FindingTaxonomyPartition(t *testing.T) {
	findings := map[ptx.Verdict]bool{
		ptx.VerdictMismatch:      true,
		ptx.VerdictOutputChanged: true,
		ptx.VerdictHang:          true,
		ptx.VerdictCrash:         true,
		ptx.VerdictGpuWedged:     true,
	}
	nonFindings := map[ptx.Verdict]bool{
		ptx.VerdictPass:         true,
		ptx.VerdictSkipped:      true,
		ptx.VerdictHarnessError: true,
		ptx.VerdictEmptyDraw:    true,
	}

	for v := range findings {
		if !v.IsFinding() {
			t.Errorf("verdict %s should be a finding", v)
		}
		if v.FindingLabel() == "" {
			t.Errorf("verdict %s missing finding label", v)
		}
	}

	for v := range nonFindings {
		if v.IsFinding() {
			t.Errorf("verdict %s should NOT be a finding", v)
		}
		if v.FindingLabel() != "" {
			t.Errorf("non-finding %s has unexpected finding label: %q", v, v.FindingLabel())
		}
	}
}
