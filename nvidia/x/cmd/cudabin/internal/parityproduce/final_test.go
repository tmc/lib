package parityproduce

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

// finalSpec is testSpec with a gradeable parity section and allowlisted
// pinned env.
func finalSpec(t *testing.T) string {
	p := writeTestSpec(t)
	data, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	s := strings.Replace(string(data), `"env": {"K": "16"}`, `"env": {"NSA_CHUNK_Q": "0"}`, 1)
	s = strings.Replace(s, `"receipt": {"oracle_agreement": "all_verdicts", "parity": {"compare": {"formula": "allclose_rtol_cand_v1"}}}`,
		`"receipt": {"format": "kernelreceipt/v0", "scope": "isolated_kernel", "oracle_agreement": "all_verdicts",
  "claim_scope": {"cases_only": true, "ported": true, "process_model": "fresh_per_case", "statement": "covers the listed cases only"},
  "parity": {"compare": {"mode": "abs_rel", "formula": "allclose_rtol_cand_v1", "against": "o", "atol": 0.1, "rtol": 0.1,
    "nonfinite_candidate": "bad", "source": "author"},
   "regions": [{"name": "graded", "select": {"all": true}, "carries_verdict": true}],
   "discrimination": "all_controls_pass"}}`, 1)
	if err := os.WriteFile(p, []byte(s), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestWriteReceipt(t *testing.T) {
	spec, err := ReadSpec(finalSpec(t))
	if err != nil {
		t.Fatal(err)
	}
	out := t.TempDir()
	p, err := New(spec, testOptions(t, out))
	if err != nil {
		t.Fatal(err)
	}
	if err := p.Collect(context.Background()); err != nil {
		t.Fatal(err)
	}
	r, err := p.WriteReceipt()
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(out, "receipt.json"))
	if err != nil {
		t.Fatal(err)
	}
	r2, err := receipt.Parse(data)
	if err != nil {
		t.Fatal(err)
	}
	if err := r2.Validate(); err != nil {
		t.Fatal(err)
	}
	if r.Candidate.EnvObserved == nil || r.Controls[0].Subject.EnvObserved == nil {
		t.Errorf("env_observed missing")
	}
	t.Logf("parity verdict %s %s, refutes %v, counts %+v", r.Parity.Verdict, r.Parity.Reason, r.Parity.Refutes, r.Parity.Counts)
}
