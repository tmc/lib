package main

import (
	"bytes"
	"encoding/json"
	"github.com/tmc/lib/nvidia/x/cmd/internal/sasstest"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz"
)

func TestHillClimbCommand(t *testing.T) {
	dir := t.TempDir()
	write := func(name, s string) string {
		t.Helper()
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(s), 0o600); err != nil {
			t.Fatal(err)
		}
		return p
	}
	write("k.ptx", ".version 9.4\n.target sm_103a\n.address_size 64\n.visible .entry k() { ret; }\n")
	write("base.sass", sasstest.Listing("k", "EXIT"))
	write("spill.sass", sasstest.Listing("k", "STL", "EXIT"))
	req := write("request.json", `{"ptx":"k.ptx"}`)
	bad := write("bad.json", `{"ptx":"k.ptx","baseline_sass":"base.sass","sass":"spill.sass"}`)
	fast := write("gpu.json", `{"baseline_median_ns":200,"candidate_median_ns":100,"abba_consistent":true}`)
	ledger := filepath.Join(dir, "ledger.jsonl")
	run := func(want int, args ...string) kernelfuzz.HillClimbEntry {
		t.Helper()
		var out, errs bytes.Buffer
		status := runHillClimb(append([]string{"-ledger", ledger, "-json"}, args...), &out, &errs)
		if status != want {
			t.Fatalf("exit %d, want %d. stdout=%s stderr=%s", status, want, &out, &errs)
		}
		var e kernelfuzz.HillClimbEntry
		if out.Len() != 0 {
			if err := json.Unmarshal(out.Bytes(), &e); err != nil {
				t.Fatal(err)
			}
		}
		return e
	}
	run(1, "-best")
	pending := run(0, "-request", req)
	if pending.Verdict != kernelfuzz.PendingGPU || pending.Attempt != 1 {
		t.Fatalf("pending: %+v", pending)
	}
	rejected := run(1, "-request", bad, "-gpu-receipt", fast)
	if rejected.Verdict != kernelfuzz.RejectedHostGate || rejected.Stage2 != nil {
		t.Fatalf("rejected: %+v", rejected)
	}
	accepted := run(0, "-request", req, "-gpu-receipt", fast)
	best := run(0, "-best")
	if accepted.Verdict != kernelfuzz.Accepted || accepted.CandidateID != pending.CandidateID ||
		accepted.Attempt != 2 || best.CandidateID != accepted.CandidateID || best.Attempt != 2 {
		t.Fatalf("accepted %+v best %+v", accepted, best)
	}
	run(2, "-request", filepath.Join(dir, "missing.json"))
}
