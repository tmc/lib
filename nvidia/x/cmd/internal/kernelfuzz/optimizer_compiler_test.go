package kernelfuzz

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/batchargmax"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/ir/contract"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

func TestOptimizerCompilerCandidate(t *testing.T) {
	const entry, target = "BatchArgmax", "sm_103a"
	const baselineCode = ".version 9.4\n.target sm_103a\n.address_size 64\n.visible .entry BatchArgmax() { ret; }"
	candidate := []byte("// exact compiler bytes\n" + strings.Replace(baselineCode, "() {", "()\n.maxnreg 48 {", 1))
	baseline := GateRequest{KernelName: entry, TargetArch: target, PTX: []byte(baselineCode)}
	m, err := ptxast.Parse(candidate)
	if err != nil {
		t.Fatal(err)
	}
	normalized, err := CheckPTXRoundTrip(m)
	if err != nil {
		t.Fatal(err)
	}
	baseCubin, targetCubin := []byte("baseline fixture bytes"), []byte("candidate fixture bytes")
	p := OptimizerPlan{
		BaselinePTXSHA256: contract.SHA256Hex(baseline.PTX), BaselineCubinSHA256: contract.SHA256Hex(baseCubin),
		CandidatePTX: normalized,
		Candidate:    HillClimbEntry{Verdict: PendingGPU, Stage1: &GateReceipt{KernelName: entry, TargetArch: target}},
	}
	artifact := func(role string, ptx, cubin []byte) map[string]string {
		return map[string]string{"role": role, "source_sha256": receipt.DigestBytes([]byte(role)),
			"ptx_sha256": receipt.DigestBytes(ptx), "cubin_sha256": receipt.DigestBytes(cubin),
			"target": target, "nvrtc_cache_key": role}
	}
	witness := func(ptx, cubin []byte) []byte {
		b, err := json.Marshal(map[string]any{
			"schema": "llama-batch-argmax-campaign/v1", "entry": entry, "source_filename": "llama_forward.cu",
			"gpu_uuid": "GPU-01000000-0000-0000-0000-000000000001", "nvrtc_version": "13.5",
			"cuda_driver_version": 13050, "vocab": 128256,
			"artifacts": []map[string]string{artifact("base", baseline.PTX, baseCubin), artifact("target", ptx, cubin)},
		})
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	raw := witness(candidate, targetCubin)
	if err := p.checkCompilerCandidate(baseline, candidate, targetCubin, raw); err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name       string
		ptx, cubin []byte
		witness    []byte
		want       string
	}{
		{"replace cubin", candidate, baseCubin, raw, "does not bind"},
		{"replace original PTX", append([]byte("\n"), candidate...), targetCubin, raw, "does not bind"},
		{"duplicate compiler field", candidate, targetCubin, append([]byte(`{"entry":"another",`), raw[1:]...), "duplicate"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			err := p.checkCompilerCandidate(baseline, tt.ptx, tt.cubin, tt.witness)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("got %v, want %s", err, tt.want)
			}
		})
	}
	for _, changed := range []string{
		strings.Replace(string(candidate), ".maxnreg 48", ".maxnreg 44", 1),
		strings.Replace(string(candidate), "ret;", "ret; ret;", 1),
	} {
		err := p.checkCompilerCandidate(baseline, []byte(changed), targetCubin, witness([]byte(changed), targetCubin))
		if err == nil || !strings.Contains(err.Error(), "normalized register-only") {
			t.Fatalf("changed PTX %q: %v", changed, err)
		}
	}
	p.SourceRecipe = batchargmax.PairedLoad
	p.BaselineSourceSHA256 = contract.SHA256Hex([]byte("base"))
	p.CandidateSourceSHA256 = contract.SHA256Hex([]byte("target"))
	if err := p.checkBatchArgmaxCompilerReceipt(baseline, candidate, targetCubin, raw); err != nil {
		t.Fatal(err)
	}
	p.CandidateSourceSHA256 = contract.SHA256Hex([]byte("substituted source"))
	if err := p.checkBatchArgmaxCompilerReceipt(baseline, candidate, targetCubin, raw); err == nil ||
		!strings.Contains(err.Error(), "exact source recipe") {
		t.Fatalf("substituted source: %v", err)
	}

}
