package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaadmit"
	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/servecert"
)

func TestCertifyCommand(t *testing.T) {
	dir := t.TempDir()
	capDir := filepath.Join(dir, "cap")
	cap := effectsCapture(t, "fill")
	// The same module loaded twice is certified once.
	cap.Modules = append(cap.Modules, cudacapture.Module{ID: "m8", DriverID: 8, Code: cap.Modules[0].Code})
	if err := cudacapture.WriteDir(capDir, cap); err != nil {
		t.Fatal(err)
	}
	write := func(name, text string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(text), 0o666); err != nil {
			t.Fatal(err)
		}
		return p
	}
	model := write("config.json", `{"hidden_size":2048}`)
	settings := write("settings", "precision=f32\n")
	audit := write("audit.tsv", "theorem\taxioms\n")
	out := filepath.Join(dir, "manifest.json")
	var stdout, stderr bytes.Buffer
	err := runCertifyCommand([]string{"-model", model, "-settings", settings, "-receipt", "kv=" + audit + ":TESTED", "-o", out, capDir}, &stdout, &stderr)
	if err != nil {
		t.Fatal(err)
	}
	id, ok := strings.CutPrefix(stderr.String(), "manifest ")
	id, _, _ = strings.Cut(id, ":")
	if !ok || !strings.Contains(stderr.String(), ": 2 kernels, 0 refused by Check") {
		t.Fatalf("stderr = %q", stderr.String())
	}
	f, err := os.Open(out)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	m, err := servecert.Load(f, id)
	if err != nil {
		t.Fatal(err)
	}
	if r := m.Receipts["kv"]; r.Label != servecert.Tested || r.Evidence == "" {
		t.Errorf("receipt = %+v", r)
	}
	if err := m.Clause().Check(cudaadmit.Subject{Point: cudaadmit.Load, Native: cap.Files[cap.Modules[0].Code.CUBIN]}); err != nil {
		t.Errorf("the captured module is refused by its own certificate: %v", err)
	}

	for _, args := range [][]string{
		{capDir},
		{"-model", model, capDir},
		{"-model", model, "-settings", settings, "-receipt", "kv=" + audit, capDir},
		{"-model", model, "-settings", settings, "-receipt", "kv=" + audit + ":PASSED", capDir},
	} {
		if err := runCertifyCommand(args, &stdout, &stderr); err == nil {
			t.Errorf("certify %v succeeded", args)
		}
	}
}
