package kernelfuzz

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func testLedgerSeal(t *testing.T, ledger string, want HillClimbEntry) {
	t.Helper()
	const ssh = "/usr/bin/ssh-keygen"
	if _, err := os.Stat(ssh); os.IsNotExist(err) {
		t.Skip("requires OpenSSH ssh-keygen")
	}
	run := func(args ...string) {
		t.Helper()
		if out, err := exec.CommandContext(t.Context(), ssh, args...).CombinedOutput(); err != nil {
			t.Fatalf("ssh-keygen %v: %v: %s", args, err, out)
		}
	}
	dir := t.TempDir()
	key := filepath.Join(dir, "promotion-key")
	allowed := filepath.Join(dir, "allowed")
	run("-q", "-t", "ed25519", "-N", "", "-f", key)
	pub, err := os.ReadFile(key + ".pub")
	if err != nil {
		t.Fatal(err)
	}
	const principal = "promotion-reviewer"
	if err := os.WriteFile(allowed, append([]byte(principal+" "), pub...), 0600); err != nil {
		t.Fatal(err)
	}
	run("-Y", "sign", "-f", key, "-n", LedgerSealNamespace, ledger)
	seal := LedgerSeal{Signature: ledger + ".sig", AllowedSigners: allowed, Principal: principal}
	e, ok, err := BestAcceptedSealed(t.Context(), ledger, seal)
	if err != nil || !ok || e.CandidateID != want.CandidateID || e.Attempt != want.Attempt ||
		e.Optimizer == nil || e.Optimizer.SiteWindow == nil || *e.Optimizer.SiteWindow != *want.Optimizer.SiteWindow {
		t.Fatalf("sealed selection = %+v, %t, %v", e, ok, err)
	}
	if err := AppendLedger(ledger, e); err == nil {
		t.Fatal("sealed selection restored authority to append")
	}
	wrong := seal
	wrong.Principal = "unapproved"
	if _, ok, err := BestAcceptedSealed(t.Context(), ledger, wrong); ok || err == nil {
		t.Fatalf("wrong principal: selected=%t, error=%v", ok, err)
	}
	raw, err := os.ReadFile(ledger)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name string
		data []byte
	}{
		{"replaced receipt", bytes.Replace(raw, []byte(want.Optimizer.SiteWindow.ReceiptSHA256), []byte(want.Optimizer.SiteWindow.PlanSHA256), 1)},
		{"removed attempt", raw[:bytes.IndexByte(raw, '\n')+1]},
		{"changed representation", append([]byte(" "), raw...)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "edited.jsonl")
			if err := os.WriteFile(path, tc.data, 0600); err != nil {
				t.Fatal(err)
			}
			if _, ok, err := BestAcceptedSealed(t.Context(), path, seal); ok || err == nil {
				t.Fatalf("edited ledger: selected=%t, error=%v", ok, err)
			}
		})
	}
	other := filepath.Join(dir, "wrong-namespace.jsonl")
	if err := os.WriteFile(other, raw, 0600); err != nil {
		t.Fatal(err)
	}
	run("-Y", "sign", "-f", key, "-n", "another-purpose", other)
	wrong = seal
	wrong.Signature = other + ".sig"
	if _, ok, err := BestAcceptedSealed(t.Context(), ledger, wrong); ok || err == nil {
		t.Fatalf("wrong namespace: selected=%t, error=%v", ok, err)
	}
}
