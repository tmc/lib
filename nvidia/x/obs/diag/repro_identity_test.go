package diag

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

func mismatchRecord(index uint64) ptx.RunRecord {
	digest := strings.Repeat("a", 64)
	return ptx.RunRecord{
		Exited: true, Stdout: "MISMATCH\n",
		PTXDigest: digest, ExpectedPTXDigest: digest,
		PTXDigestSource: "runner_receipt",
		Mismatch:        &ptx.MismatchIdentity{Index: index, Policy: "exact-uint64"},
	}
}

func TestIdentityRejectsDrift(t *testing.T) {
	i, err := IdentifyRepro(mismatchRecord(0))
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name      string
		change    func(*ptx.RunRecord)
		want      bool
		wantError bool
	}{
		{"same", func(*ptx.RunRecord) {}, true, false},
		{"element", func(r *ptx.RunRecord) { r.Mismatch.Index = 1 }, false, false},
		{"crash", func(r *ptx.RunRecord) { r.ExitCode = 1 }, false, false},
		{"pass", func(r *ptx.RunRecord) { r.Stdout = "PASS" }, false, false},
		{"missing signature", func(r *ptx.RunRecord) { r.Mismatch = nil }, false, true},
		{"different policy", func(r *ptx.RunRecord) { r.Mismatch.Policy = "fp32" }, false, true},
		{"missing load receipt", func(r *ptx.RunRecord) { r.PTXDigest = "" }, false, true},
		{"wrong loaded image", func(r *ptx.RunRecord) { r.PTXDigest = strings.Repeat("b", 64) }, false, true},
		{"unexecuted", func(r *ptx.RunRecord) { r.HarnessErr = "not run" }, false, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r := mismatchRecord(0)
			tt.change(&r)
			got, err := i.Matches(r)
			if got != tt.want || (err != nil) != tt.wantError {
				t.Fatalf("Matches = %v, %v; want %v, error %v", got, err, tt.want, tt.wantError)
			}
		})
	}
}

func TestIdentifyRefusesMissingEvidence(t *testing.T) {
	r := mismatchRecord(0)
	r.Mismatch = nil
	if _, err := IdentifyRepro(r); err == nil {
		t.Fatal("accepted legacy mismatch without identity")
	}
	if _, err := IdentifyRepro(ptx.RunRecord{}); err == nil {
		t.Fatal("accepted absent execution")
	}
	if _, err := (ReproIdentity{}).Matches(mismatchRecord(0)); err == nil {
		t.Fatal("accepted zero identity")
	}
}
