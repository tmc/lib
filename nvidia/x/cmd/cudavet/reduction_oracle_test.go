package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz"
)

func TestCudavetOracleSelfCheckJSON(t *testing.T) {
	var stdout, stderr bytes.Buffer
	code := runReductionOracle([]string{"-format=json", "-self-check"}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("self-check exited %d, stderr=%s, stdout=%s", code, stderr.String(), stdout.String())
	}
	var rep OracleSelfCheckReport
	if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
		t.Fatalf("unmarshal self-check JSON: %v\n%s", err, stdout.String())
	}
	if !rep.OK {
		t.Fatalf("self-check report OK=false: failures=%v", rep.Failures)
	}
	if rep.DistinctCount != 4 || rep.ExpectedCount != 4 {
		t.Fatalf("distinct=%d expected=%d, want 4/4", rep.DistinctCount, rep.ExpectedCount)
	}
	if len(rep.NegativeControls) != 4 {
		t.Fatalf("negative controls=%d, want 4", len(rep.NegativeControls))
	}
	for _, nc := range rep.NegativeControls {
		if nc.Match {
			t.Errorf("negative control %s vs %s matched unexpectedly", nc.RefOp, nc.CandOp)
		}
	}
}

func TestCudavetOracleCompareAndFixtures(t *testing.T) {
	tmp := t.TempDir()
	refFile := filepath.Join(tmp, "fa4.json")

	// Emit a profile fingerprint to disk as a fixture.
	var fpOut, fpErr bytes.Buffer
	if code := runReductionOracle([]string{"-format=json", "-profile=fa4_block128_softmax"}, &fpOut, &fpErr); code != 0 {
		t.Fatalf("-profile exited %d: %s", code, fpErr.String())
	}
	if err := os.WriteFile(refFile, fpOut.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name     string
		args     []string
		wantCode int
		wantOK   bool
	}{
		{
			name:     "fixture_exact_match",
			args:     []string{"-format=json", "-ref=" + refFile, "-cand=fa4_block128_softmax"},
			wantCode: 0,
			wantOK:   true,
		},
		{
			name:     "fixture_reduction_mismatch",
			args:     []string{"-format=json", "-ref=" + refFile, "-cand=left_to_right"},
			wantCode: 1,
			wantOK:   false,
		},
		{
			name:     "tie_exact_mismatch",
			args:     []string{"-format=json", "-ref=bitonic_tie", "-cand=left_to_right"},
			wantCode: 1,
			wantOK:   false,
		},
		{
			name:     "tie_set_invariant_match",
			args:     []string{"-format=json", "-mode=set-invariant", "-ref=bitonic_tie", "-cand=index_desc_tie"},
			wantCode: 0,
			wantOK:   true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var out, errBuf bytes.Buffer
			code := runReductionOracle(tc.args, &out, &errBuf)
			if code != tc.wantCode {
				t.Fatalf("code=%d want %d; stderr=%s stdout=%s", code, tc.wantCode, errBuf.String(), out.String())
			}
			var diff kernelfuzz.OrderDiff
			if err := json.Unmarshal(out.Bytes(), &diff); err != nil {
				t.Fatalf("unmarshal diff: %v\n%s", err, out.String())
			}
			if diff.Match != tc.wantOK {
				t.Errorf("diff.Match=%v, want %v (%+v)", diff.Match, tc.wantOK, diff)
			}
		})
	}
}
