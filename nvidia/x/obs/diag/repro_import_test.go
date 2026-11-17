package diag

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

func findingRecord() (ptx.SeedResult, []byte) {
	source := []byte(".version 8.0\n.target sm_80\n.address_size 64\n.visible .entry fixture() { ret; }\n")
	digest := sha256.Sum256(source)
	run := mismatchRecord(0)
	run.PTXDigest = hex.EncodeToString(digest[:])
	run.ExpectedPTXDigest = run.PTXDigest
	second := run
	second.Mismatch = &ptx.MismatchIdentity{Index: 0, Policy: "exact-uint64"}
	return ptx.SeedResult{Seed: 17, Status: ptx.SeedExecuted, Verdict: ptx.VerdictMismatch,
		Run: &run, PristineSourceDigest: hex.EncodeToString(digest[:]),
		Report: ptx.RewriteReport{Seed: 17, Decisions: []ptx.InjectionDecision{}},
		Confirmation: &ptx.ConfirmationSummary{Attempts: 2, Findings: 2, Confirmed: true,
			Runs: []ptx.RunRecord{run, second}, Outcomes: []ptx.Verdict{ptx.VerdictMismatch, ptx.VerdictMismatch}},
	}, source
}

func TestReadFindingEvidence(t *testing.T) {
	for _, tt := range []struct {
		name      string
		change    func(*ptx.SeedResult)
		wantError bool
	}{
		{"valid", func(*ptx.SeedResult) {}, false},
		{"legacy missing mismatch", func(r *ptx.SeedResult) { r.Run.Mismatch = nil }, true},
		{"legacy missing runs", func(r *ptx.SeedResult) { r.Confirmation.Runs = nil }, true},
		{"missing signature in confirmation", func(r *ptx.SeedResult) { r.Confirmation.Runs[1].Mismatch = nil }, true},
		{"signature drift", func(r *ptx.SeedResult) { r.Confirmation.Runs[1].Mismatch.Index = 1 }, true},
		{"invented count", func(r *ptx.SeedResult) { r.Confirmation.Findings = 3 }, true},
		{"different initial run", func(r *ptx.SeedResult) { r.Confirmation.Runs[0].Stderr = "different" }, true},
		{"other candidate", func(r *ptx.SeedResult) {
			r.Confirmation.Runs[1].ExpectedPTXDigest = strings.Repeat("b", 64)
			r.Confirmation.Runs[1].PTXDigest = strings.Repeat("b", 64)
		}, true},
		{"other seed", func(r *ptx.SeedResult) { r.Report.Seed++ }, true},
		{"forged loaded artifact", func(r *ptx.SeedResult) {
			r.Run.PTXDigest = strings.Repeat("b", 64)
			r.Run.ExpectedPTXDigest = r.Run.PTXDigest
			r.Confirmation.Runs = []ptx.RunRecord{*r.Run, *r.Run}
		}, true},
		{"forged report totals", func(r *ptx.SeedResult) { r.Report.SitesInjected++ }, true},
		{"wrong source", func(r *ptx.SeedResult) { r.PristineSourceDigest = strings.Repeat("b", 64) }, true},
		{"never executed", func(r *ptx.SeedResult) { r.Status = ptx.SeedEmptyDraw }, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r, source := findingRecord()
			tt.change(&r)
			data, err := json.Marshal(r)
			if err != nil {
				t.Fatal(err)
			}
			_, err = ReadFinding(bytes.NewReader(data), source)
			if (err != nil) != tt.wantError {
				t.Fatalf("ReadFinding=%v; want error %v", err, tt.wantError)
			}
		})
	}
}

func TestReadFindingRejectsAmbiguousJSON(t *testing.T) {
	r, source := findingRecord()
	data, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range []string{
		string(data) + " {}",
		strings.Replace(string(data), `"seed":17`, `"seed":17,"seed":17`, 1),
		strings.Replace(string(data), `"seed":17`, `"seed":17,"Seed":17`, 1),
		strings.Replace(string(data), `"seed":17`, `"seed":17,"unknown":1`, 1),
		strings.Repeat(" ", (1<<20)+1),
		strings.Repeat("[", 34) + "0" + strings.Repeat("]", 34),
	} {
		if _, err := ReadFinding(strings.NewReader(s), source); err == nil {
			t.Fatal("accepted ambiguous json")
		}
	}
}

func FuzzReadFinding(f *testing.F) {
	r, source := findingRecord()
	data, _ := json.Marshal(r)
	f.Add(data)
	f.Add([]byte(`{"seed":17,"seed":18}`))
	f.Fuzz(func(t *testing.T, data []byte) { _, _ = ReadFinding(bytes.NewReader(data), source) })
}

func TestReadFindingRecordedLane59AndOneOff(t *testing.T) {
	source, err := os.ReadFile("testdata/lane59-pristine.ptx")
	if err != nil {
		t.Fatal(err)
	}
	for _, seed := range []string{"17", "39"} {
		t.Run(seed, func(t *testing.T) {
			data, err := os.ReadFile("testdata/lane59-seed-" + seed + ".json")
			if err != nil {
				t.Fatal(err)
			}
			_, err = ReadFinding(bytes.NewReader(data), source)
			if err == nil || !strings.Contains(err.Error(), "missing comparison identity") {
				t.Fatalf("legacy record must refuse missing runner signature: %v", err)
			}
		})
	}
}
