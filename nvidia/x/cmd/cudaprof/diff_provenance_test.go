package main

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestDiffProvenanceReportsPTXDrift(t *testing.T) {
	write := func(path, op, lib string) {
		t.Helper()
		data := []byte(".version 8.0\n.target sm_90\n.address_size 64\n.visible .entry kernel() { " + op + "; ret; }")
		j := newJournalBuilder()
		j.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "name": "kernel", "valid": true,
			"start": 100, "end": 200, "module_id": 1,
		})
		cap := testCapture(map[string][]byte{"capture.journal": j.finalize()}, completeStatus())
		cap.Files["kernel.ptx"] = data
		cap.Modules = []cudaprof.Module{{
			ID: "jit-module", DriverID: 1, LoadingLibrary: lib, LibraryVersion: librarySONAMEVersion(lib),
			Code: cudaprof.CodeFiles{PTX: "kernel.ptx"}, PTXSHA256: sha256Hex(data),
		}}
		var out bytes.Buffer
		if err := cudaprof.Write(&out, cap); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, out.Bytes(), 0600); err != nil {
			t.Fatal(err)
		}
	}
	dir := t.TempDir()
	base, target := filepath.Join(dir, "a.pprof"), filepath.Join(dir, "b.pprof")
	write(base, "div.rn.f32 %f1, %f2, %f3", "libjit.so.1")
	write(target, "div.approx.f32 %f1, %f2, %f3", "libjit.so.2")
	var out bytes.Buffer
	err := runDiff(&out, []string{"--provenance", "--json", "--fail-on-drift", base, target})
	var code *exitCodeError
	if !errors.As(err, &code) || code.Code != 2 {
		t.Fatalf("runDiff = %v, want exit 2", err)
	}
	for _, want := range []string{`"kind":"lib"`, `"kind":"ptx"`, `"kind":"math"`} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("missing %s from %s", want, out.String())
		}
	}
}
