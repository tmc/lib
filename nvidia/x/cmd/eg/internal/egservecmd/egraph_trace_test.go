package egservecmd

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestEGraphTraceBuildAll24Candidates(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{
		Arch:      "sm_121a",
		HiddenDim: 256,
		IntermDim: 512,
		Layers:    4,
	})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}

	iters := srv.buildSimpleKernelStreamIterations(1)
	if len(iters) != 24 {
		t.Fatalf("len(iters) = %d, want 24", len(iters))
	}

	rep, err := BuildEGraphDerivationTrace("sm_121a", iters)
	if err != nil {
		t.Fatalf("BuildEGraphDerivationTrace: %v", err)
	}
	if rep.Arch != "sm_121a" {
		t.Fatalf("Arch = %q, want sm_121a", rep.Arch)
	}
	if rep.KernelName == "" {
		t.Fatalf("expected non-empty KernelName")
	}
	if rep.Measurement != MeasurementUnknown {
		t.Fatalf("Measurement = %q, want %q", rep.Measurement, MeasurementUnknown)
	}
	if len(rep.Derivations) != 24 {
		t.Fatalf("len(Derivations) = %d, want 24", len(rep.Derivations))
	}

	wantRules := []string{
		"init-scalar-graph",
		"loop-unroll-2x",
		"loop-unroll-8x",
		"loop-unroll-16x-spill",
		"vectorize-ldg-float2",
		"vectorize-ldg-float4",
		"transpose-weight-strided",
		"reduce-tree-to-warp-shfl",
		"elide-cross-warp-sum",
		"vectorize-gemv-float4",
		"smem-tile-lane-striped",
		"smem-pad-stride33",
		"smem-swizzle-64b-xor",
		"smem-swizzle-128b-lop3",
		"elide-stage-bar-sync",
		"predicate-bar-sync-halfcta",
		"register-tile-2x4",
		"register-tile-4x4-overreg",
		"launch-bounds-256-4cta",
		"silu-mufu-ex2-rcp",
		"cp-async-unawaited",
		"cp-async-2stage-pipeline",
		"l2-evict-last-residency",
		"cugraphexec-zero-host-hotswap",
	}

	var pruned []int
	for i, d := range rep.Derivations {
		it := iters[i]
		if d.Iteration != i {
			t.Fatalf("derivation[%d].Iteration = %d, want %d", i, d.Iteration, i)
		}
		if d.RuleName != wantRules[i] {
			t.Fatalf("derivation[%d].RuleName = %q, want %q", i, d.RuleName, wantRules[i])
		}
		if d.RuleCategory == "" {
			t.Fatalf("derivation[%d] empty RuleCategory", i)
		}
		if d.PatternLHS == "" || d.PatternRHS == "" {
			t.Fatalf("derivation[%d] empty pattern: LHS=%q RHS=%q", i, d.PatternLHS, d.PatternRHS)
		}
		if d.Pruned != (it.RejectReason != "") || d.PruneReason != it.RejectReason {
			t.Fatalf("derivation[%d] Pruned=%t PruneReason=%q, want the record's RejectReason %q", i, d.Pruned, d.PruneReason, it.RejectReason)
		}
		if d.Pruned {
			pruned = append(pruned, i)
		}
	}
	// The source check rejects #08 (missing cross-warp sum), #14 (elided
	// stage barrier), #15 (non-uniform named barrier) and #20 (cp.async
	// without wait_group).
	if fmt.Sprint(pruned) != "[8 14 15 20]" {
		t.Fatalf("pruned = %v, want [8 14 15 20]", pruned)
	}

	if _, err := BuildEGraphDerivationTrace("sm_121a", nil); err == nil {
		t.Fatalf("expected error on empty iterations slice")
	}
}

func TestEGraphTraceHTTPHandler(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{
		Arch:      "sm_121a",
		HiddenDim: 256,
		IntermDim: 512,
		Layers:    4,
	})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}

	// 1. Default GET /v1/egraph/trace
	req := httptest.NewRequest(http.MethodGet, "/v1/egraph/trace", nil)
	rec := httptest.NewRecorder()
	srv.handleEGraphTrace(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /v1/egraph/trace status = %d, want 200; body=%s", rec.Code, rec.Body.String())
	}
	var rep EGraphSaturationReport
	if err := json.NewDecoder(rec.Body).Decode(&rep); err != nil {
		t.Fatalf("decode EGraphSaturationReport JSON: %v", err)
	}
	if len(rep.Derivations) != 24 {
		t.Fatalf("len(Derivations) = %d, want 24", len(rep.Derivations))
	}
	if rep.Measurement != MeasurementUnknown {
		t.Fatalf("Measurement = %q, want %q", rep.Measurement, MeasurementUnknown)
	}

	// 3. POST /v1/egraph/trace returns 405 Method Not Allowed
	reqPost := httptest.NewRequest(http.MethodPost, "/v1/egraph/trace", nil)
	recPost := httptest.NewRecorder()
	srv.handleEGraphTrace(recPost, reqPost)
	if recPost.Code != http.StatusMethodNotAllowed {
		t.Fatalf("POST /v1/egraph/trace status = %d, want 405", recPost.Code)
	}
}
