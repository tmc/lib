package main

import (
	"bytes"
	"encoding/json"
	"github.com/tmc/lib/nvidia/x/cmd/internal/sasstest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz"
	"github.com/tmc/lib/nvidia/x/ir/contract"
)

func TestGateCommand(t *testing.T) {
	dir := t.TempDir()
	write := func(name, src string) string {
		t.Helper()
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, []byte(src), 0o600); err != nil {
			t.Fatal(err)
		}
		return path
	}
	write("candidate.ir", `cuda_tile.module @candidate {
cuda_tile.entry @k() {
  cuda_tile.return
}
}`)
	write("contract.json", `{"kernel_name":"k","target_arch":"sm_103a","assumptions":[{"id":"fair","kind":"extension_fairness","target":"sm_103a","params":{},"rationale":"test"}]}`)
	write("launch.json", `{"Grid":{"x":1,"y":1,"z":1},"Block":{"x":1,"y":1,"z":1}}`)
	write("base.sass", sasstest.Listing("k", "EXIT"))
	write("same.sass", sasstest.Listing("k", "EXIT"))
	write("spill.sass", sasstest.Listing("k", "STL", "LDL", "EXIT"))
	clc := write("broken.ptx", `.version 9.4
.target sm_103a
.address_size 64
.visible .entry k() {
    .reg .b32 %id;
    .reg .b128 %response;
    clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %id, %response;
    ret;
}`)
	for _, tc := range []struct {
		name   string
		args   []string
		want   int
		added  int
		reason string
	}{
		{"pass", []string{"-request", write("pass.json", `{"ir":"candidate.ir","launch":"launch.json","contract":"contract.json","baseline_sass":"base.sass","sass":"same.sass"}`)}, 0, 0, ""},
		{"spill", []string{"-request", write("spill.json", `{"ir":"candidate.ir","launch":"launch.json","contract":"contract.json","baseline_sass":"base.sass","sass":"spill.sass"}`)}, 1, 2, "spill_regression"},
		{"clc", []string{"-ptx", clc}, 1, 0, "clc_query_unguarded"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var out, errs bytes.Buffer
			status := runGate(append([]string{"-json"}, tc.args...), &out, &errs)
			if status != tc.want {
				t.Fatalf("exit %d, stdout %s, stderr %s", status, &out, &errs)
			}
			var r kernelfuzz.GateReceipt
			if err := json.Unmarshal(out.Bytes(), &r); err != nil {
				t.Fatal(err)
			}
			if r.Pass != (tc.want == 0) || tc.reason != "" && !slices.Contains(r.RejectReasons, tc.reason) {
				t.Fatalf("unexpected receipt %s", &out)
			}
			if tc.name != "clc" && (r.SpillDelta == nil || r.SpillDelta.AddedSpills != tc.added ||
				r.ContractDigest == "" || !slices.Equal(r.AssumptionIDs, []string{"fair"})) {
				t.Fatalf("missing v2 evidence: %s", &out)
			}
		})
	}
	write("invalid-contract.json", `{"kernel_name":"k","target_arch":"sm_103a","obligations":[{"id":"phase","kind":"mbarrier_phase","assumption_ids":["missing"]}]}`)
	bad := write("invalid.json", `{"ir":"candidate.ir","launch":"launch.json","contract":"invalid-contract.json"}`)
	var diagnostic, diagnosticErr bytes.Buffer
	if status := runGate([]string{"-request", bad, "-json"}, &diagnostic, &diagnosticErr); status != 1 ||
		!strings.Contains(diagnostic.String(), "unknown or duplicate assumption") {
		t.Fatalf("invalid contract: exit=%d stdout=%s stderr=%s", status, &diagnostic, &diagnosticErr)
	}

	var out, errs bytes.Buffer
	if status := runGate([]string{"-ptx", filepath.Join(dir, "missing.ptx"), "-json"}, &out, &errs); status != 2 || out.Len() != 0 {
		t.Fatalf("missing input: exit=%d stdout=%s stderr=%s", status, &out, &errs)
	}
}

func TestLitmusCommand(t *testing.T) {
	dir := t.TempDir()
	var out, errs bytes.Buffer
	args := []string{"-family", "all", "-count", "2", "-out", dir, "-json"}
	if status := runLitmus(args, &out, &errs); status != 0 {
		t.Fatalf("exit %d, stdout %s, stderr %s", status, &out, &errs)
	}
	var manifest litmusManifest
	if err := json.Unmarshal(out.Bytes(), &manifest); err != nil {
		t.Fatal(err)
	}
	if len(manifest.Cases) != 8 || len(manifest.HostAuditFailures) != 0 {
		t.Fatalf("unexpected manifest %s", &out)
	}
	onDisk, err := os.ReadFile(filepath.Join(dir, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	var compact bytes.Buffer
	if err := json.Compact(&compact, onDisk); err != nil || compact.String() != strings.TrimSpace(out.String()) {
		t.Fatalf("manifest mismatch: %v", err)
	}
	for _, c := range manifest.Cases {
		b, err := os.ReadFile(filepath.Join(dir, c.File))
		if err != nil || c.PTXDigest != contract.SHA256Hex(b) || c.Target != "sm_103a" ||
			!bytes.Contains(b, []byte(".target sm_103a")) || c.Oracle == "" {
			t.Fatalf("invalid entry %+v: %v", c, err)
		}
	}
	var replay bytes.Buffer
	if status := runLitmus(args, &replay, &errs); status != 0 || !bytes.Equal(out.Bytes(), replay.Bytes()) {
		t.Fatal("corpus replay changed")
	}
	out.Reset()
	if status := runLitmus([]string{"-family", "tcgen05", "-arch", "sm_80", "-json"}, &out, &errs); status != 1 {
		t.Fatalf("unsupported litmus target: exit=%d stdout=%s stderr=%s", status, &out, &errs)
	}
}
