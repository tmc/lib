package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/nn/serve/cert"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestCertifyCommand(t *testing.T) {
	dir := t.TempDir()
	capDir := filepath.Join(dir, "cap")
	cap := effectsCapture(t, "fill")
	// The same module loaded twice is certified once.
	cap.Modules = append(cap.Modules, cudaprof.Module{ID: "m8", DriverID: 8, Code: cap.Modules[0].Code})
	if err := cudaprof.WriteDir(capDir, cap); err != nil {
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
	m, err := cert.Load(f, id)
	if err != nil {
		t.Fatal(err)
	}
	if r := m.Receipts["kv"]; r.Label != cert.Tested || r.Evidence == "" {
		t.Errorf("receipt = %+v", r)
	}
	if err := m.Clause().Check(kernel.Subject{Point: kernel.Load, Native: cap.Files[cap.Modules[0].Code.CUBIN]}); err != nil {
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

func TestCertifyStandaloneCubinsAndVerify(t *testing.T) {
	dir := t.TempDir()
	thirdParty := "../testdata/thirdparty"
	tritonVec := filepath.Join(thirdParty, "triton_add_vec4.cubin.hex")
	tritonScalar := filepath.Join(thirdParty, "triton_add_scalar.cubin.hex")
	cuteVec := filepath.Join(thirdParty, "cutedsl_add_vec4.cubin.hex")
	boundedMutant := "../../isa/sass/testdata/waits/bounded.mutant.sm_121a.cubin.hex"
	boundedMutantSASS := "../../isa/sass/testdata/waits/bounded.mutant.sm_121a.sass"

	write := func(name, text string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(text), 0o600); err != nil {
			t.Fatal(err)
		}
		return p
	}
	model := write("config.json", `{"model_type":"llama","hidden_size":2048}`)
	settings := write("settings.cfg", "dtype=f32\n")
	manifestPath := filepath.Join(dir, "manifest.json")

	// Emit serving certificate over both standalone Triton and CuTeDSL cubins
	// (including a duplicate path, which must deduplicate to 2 kernels).
	var stdout, stderr bytes.Buffer
	err := runCertifyCommand([]string{"-model", model, "-settings", settings, "-o", manifestPath, tritonVec, cuteVec, tritonVec}, &stdout, &stderr)
	if err != nil {
		t.Fatalf("certify standalone cubins: %v", err)
	}
	id, ok := strings.CutPrefix(stderr.String(), "manifest ")
	id, _, _ = strings.Cut(id, ":")
	if !ok || !strings.Contains(stderr.String(), ": 2 kernels, 0 refused by Check") {
		t.Fatalf("unexpected stderr: %q", stderr.String())
	}

	// Verify pinned certificate against both modules, model, and settings.
	stdout.Reset()
	stderr.Reset()
	err = runCertifyCommand([]string{"-verify", manifestPath, "-id", id, "-model", model, "-settings", settings, "-json", tritonVec, cuteVec}, &stdout, &stderr)
	if err != nil {
		t.Fatalf("verify valid modules: %v\nstdout:\n%s", err, stdout.String())
	}
	var vrep CertifyVerifyReport
	if err := json.Unmarshal(stdout.Bytes(), &vrep); err != nil {
		t.Fatalf("unmarshal verify report: %v", err)
	}
	if !vrep.OK || vrep.Kernels != 2 || vrep.ModulesChecked != 2 {
		t.Fatalf("unexpected verify report: %+v", vrep)
	}

	// Refuse an unpinned cubin (triton_add_scalar is not in manifest.json).
	stdout.Reset()
	err = runCertifyCommand([]string{"-verify", manifestPath, "-id", id, "-json", tritonScalar}, &stdout, &stderr)
	if err == nil || !strings.Contains(err.Error(), "not in the certificate") {
		t.Fatalf("unpinned cubin verify err = %v, want not in the certificate", err)
	}

	// Refuse tampered model configuration.
	badModel := write("bad_config.json", `{"model_type":"llama","hidden_size":4096}`)
	stdout.Reset()
	err = runCertifyCommand([]string{"-verify", manifestPath, "-id", id, "-model", badModel, "-settings", settings, "-json", tritonVec}, &stdout, &stderr)
	if err == nil || !strings.Contains(err.Error(), "model configuration hashes") {
		t.Fatalf("tampered model verify err = %v, want model hash mismatch", err)
	}

	// Refuse wrong manifest ID.
	stdout.Reset()
	wrongID := strings.Repeat("0", 64)
	err = runCertifyCommand([]string{"-verify", manifestPath, "-id", wrongID, "-json", tritonVec}, &stdout, &stderr)
	if err == nil {
		t.Fatal("wrong manifest ID unexpectedly succeeded")
	}

	// Certifying a cubin with an unbounded wait loop records 1 kernel refused by
	// Check, and -verify refuses that manifest.
	badManifest := filepath.Join(dir, "bad_manifest.json")
	stdout.Reset()
	stderr.Reset()
	if err := runCertifyCommand([]string{"-model", model, "-settings", settings, "-sass", boundedMutantSASS, "-o", badManifest, boundedMutant}, &stdout, &stderr); err != nil {
		t.Fatalf("certify bounded.mutant: %v", err)
	}
	if !strings.Contains(stderr.String(), "2 refused by Check") {
		t.Fatalf("expected 2 refused by Check, got %q", stderr.String())
	}
	badID, _ := strings.CutPrefix(stderr.String(), "manifest ")
	badID, _, _ = strings.Cut(badID, ":")
	stdout.Reset()
	err = runCertifyCommand([]string{"-verify", badManifest, "-id", badID, "-json", boundedMutant}, &stdout, &stderr)
	if err == nil || !strings.Contains(err.Error(), "unbounded") {
		t.Fatalf("verify unbounded-wait manifest err = %v, want unbounded refusal", err)
	}

	// Negative controls for standalone SASS listing tampering:
	// 1. An empty .sass listing must NEVER classify an executable cubin as a data module.
	emptySASS := write("empty.sass", "\t.target\tsm_121a\n")
	if err := runCertifyCommand([]string{"-model", model, "-settings", settings, "-sass", emptySASS, "-o", filepath.Join(dir, "empty_cert.json"), tritonVec}, &stdout, &stderr); err == nil || !strings.Contains(err.Error(), "has no function") {
		t.Fatalf("empty .sass on executable cubin err = %v, want missing function refusal", err)
	}

	// 2. A partial .sass listing omitting one of a multi-kernel cubin's kernels
	// (omitting bounded from bounded.mutant.sm_121a) must be refused.
	fullMutSASS, err := os.ReadFile(boundedMutantSASS)
	if err != nil {
		t.Fatal(err)
	}
	beforeBounded, _, ok := strings.Cut(string(fullMutSASS), "//--------------------- .text.bounded")
	if !ok {
		t.Fatal("missing .text.bounded header in fixture")
	}
	partialSASS := write("partial.sass", beforeBounded)
	if err := runCertifyCommand([]string{"-model", model, "-settings", settings, "-sass", partialSASS, "-o", filepath.Join(dir, "partial_cert.json"), boundedMutant}, &stdout, &stderr); err == nil || !strings.Contains(err.Error(), `SASS listing has no function "`) {
		t.Fatalf("partial multi-kernel .sass err = %v, want missing function refusal", err)
	}

	// 3. Deleting an instruction line (0x0120 LDG.E.128) from .sass must be refused.
	tritonSASSText, err := os.ReadFile(filepath.Join(thirdParty, "triton_add_vec4.sass"))
	if err != nil {
		t.Fatal(err)
	}
	var strippedLines []string
	skipHex := false
	for _, line := range strings.Split(string(tritonSASSText), "\n") {
		if strings.Contains(line, "/*0120*/") {
			skipHex = true
			continue
		}
		if skipHex {
			skipHex = false
			continue
		}
		strippedLines = append(strippedLines, line)
	}
	strippedSASS := write("stripped.sass", strings.Join(strippedLines, "\n"))
	if err := runCertifyCommand([]string{"-model", model, "-settings", settings, "-sass", strippedSASS, "-o", filepath.Join(dir, "stripped_cert.json"), tritonVec}, &stdout, &stderr); err == nil || !strings.Contains(err.Error(), "lists 39 instructions, .text.add_kernel has 40") {
		t.Fatalf("stripped .sass err = %v, want instruction count mismatch", err)
	}

	// 4. Single-cubin .fatbin is certified and verified identically to .cubin.
	tritonRaw, err := readCertCubinBytes(tritonVec)
	if err != nil {
		t.Fatal(err)
	}
	fbBytes, err := elfinspect.WrapCubinFatbin(tritonRaw, true)
	if err != nil {
		t.Fatal(err)
	}
	fbPath := filepath.Join(dir, "triton.fatbin")
	if err := os.WriteFile(fbPath, fbBytes, 0o600); err != nil {
		t.Fatal(err)
	}
	fbManifest := filepath.Join(dir, "fb_manifest.json")
	stdout.Reset()
	stderr.Reset()
	if err := runCertifyCommand([]string{"-model", model, "-settings", settings, "-sass", filepath.Join(thirdParty, "triton_add_vec4.sass"), "-o", fbManifest, fbPath}, &stdout, &stderr); err != nil {
		t.Fatalf("certify .fatbin: %v", err)
	}
	fbID, _ := strings.CutPrefix(stderr.String(), "manifest ")
	fbID, _, _ = strings.Cut(fbID, ":")
	stdout.Reset()
	if err := runCertifyCommand([]string{"-verify", fbManifest, "-id", fbID, "-model", model, "-settings", settings, "-json", fbPath}, &stdout, &stderr); err != nil {
		t.Fatalf("verify .fatbin: %v", err)
	}
}
