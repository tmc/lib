package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestDispatchProofCLI(t *testing.T) {
	const (
		goodDigest  = "1111111111111111111111111111111111111111111111111111111111111111"
		staleDigest = "2222222222222222222222222222222222222222222222222222222222222222"
	)

	tests := []struct {
		name          string
		subcommand    string
		trace         cudaprof.DispatchTrace
		expect        cudaprof.DispatchExpectation
		wantExitCode  int
		wantStatus    cudaprof.DispatchVerdictStatus
		wantReasonSub string
	}{
		{
			name:       "clean dispatch match",
			subcommand: "dispatch-proof",
			trace: cudaprof.DispatchTrace{
				Launches: []cudaprof.DispatchLaunch{
					{Name: "moe_dispatch_v3_2", Stream: 1, CubinSHA256: goodDigest, Count: 8},
				},
			},
			expect: cudaprof.DispatchExpectation{
				Required: []cudaprof.KernelExpectation{
					{Name: "moe_dispatch_v3_2", ExpectedCubinSHA256: []string{goodDigest}, MinLaunches: 4},
				},
				Forbidden: []cudaprof.ForbiddenKernel{
					{Pattern: `gatherTopK`, Reason: "stock fallback"},
				},
			},
			wantExitCode: 0,
			wantStatus:   cudaprof.DispatchVerdictPass,
		},
		{
			name:       "stale staging binary right symbol wrong cubin",
			subcommand: "verify-dispatch",
			trace: cudaprof.DispatchTrace{
				Launches: []cudaprof.DispatchLaunch{
					{Name: "moe_dispatch_v3_2", Stream: 1, CubinSHA256: staleDigest, Count: 8},
				},
			},
			expect: cudaprof.DispatchExpectation{
				Required: []cudaprof.KernelExpectation{
					{Name: "moe_dispatch_v3_2", ExpectedCubinSHA256: []string{goodDigest}},
				},
			},
			wantExitCode:  1,
			wantStatus:    cudaprof.DispatchVerdictFail,
			wantReasonSub: staleDigest,
		},
		{
			name:       "silent fallback forbidden stock kernel ran",
			subcommand: "dispatch-proof",
			trace: cudaprof.DispatchTrace{
				Launches: []cudaprof.DispatchLaunch{
					{Name: "gatherTopK_fallback", Stream: 1, CubinSHA256: staleDigest, Count: 2},
				},
			},
			expect: cudaprof.DispatchExpectation{
				Required: []cudaprof.KernelExpectation{
					{Name: "moe_dispatch_v3_2", ExpectedCubinSHA256: []string{goodDigest}},
				},
				Forbidden: []cudaprof.ForbiddenKernel{
					{Pattern: `gatherTopK`, Reason: "stock fallback"},
				},
			},
			wantExitCode:  1,
			wantStatus:    cudaprof.DispatchVerdictFail,
			wantReasonSub: "gatherTopK_fallback",
		},
		{
			name:       "missing cubin metadata fail closed unproven",
			subcommand: "dispatch-proof",
			trace: cudaprof.DispatchTrace{
				Launches: []cudaprof.DispatchLaunch{
					{Name: "moe_dispatch_v3_2", Stream: 1, Count: 4},
				},
			},
			expect: cudaprof.DispatchExpectation{
				Required: []cudaprof.KernelExpectation{
					{Name: "moe_dispatch_v3_2", ExpectedCubinSHA256: []string{goodDigest}},
				},
			},
			wantExitCode:  3,
			wantStatus:    cudaprof.DispatchVerdictUnproven,
			wantReasonSub: "lack CUBIN SHA-256 metadata",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			tracePath := filepath.Join(dir, "trace.json")
			expectPath := filepath.Join(dir, "expect.json")

			writeDispatchProofJSON(t, tracePath, tc.trace)
			writeDispatchProofJSON(t, expectPath, tc.expect)

			args := []string{tc.subcommand, "-trace", tracePath, "-expect", expectPath, "-format=json"}
			if !isDispatchProofInvocation(args) {
				t.Fatalf("isDispatchProofInvocation(%v) = false, want true", args)
			}

			var out bytes.Buffer
			err := runDispatchProofCLI(args, &out)
			gotCode := 0
			if err != nil {
				var exitErr *exitCodeError
				if !errors.As(err, &exitErr) {
					t.Fatalf("unexpected non-exit error: %v", err)
				}
				gotCode = exitErr.Code
			}
			if gotCode != tc.wantExitCode {
				t.Fatalf("exit code = %d, want %d (output: %s)", gotCode, tc.wantExitCode, out.String())
			}

			var verdict cudaprof.DispatchProofVerdict
			if err := json.Unmarshal(out.Bytes(), &verdict); err != nil {
				t.Fatalf("decode JSON verdict: %v\nraw: %s", err, out.String())
			}
			if verdict.Status != tc.wantStatus {
				t.Fatalf("verdict status = %q, want %q", verdict.Status, tc.wantStatus)
			}
			if tc.wantReasonSub != "" && !strings.Contains(verdict.Summary, tc.wantReasonSub) {
				t.Errorf("summary %q does not contain %q", verdict.Summary, tc.wantReasonSub)
			}
		})
	}
}

func TestDispatchProofGraphTraceOnlyDiagnostic(t *testing.T) {
	dir := t.TempDir()
	tracePath := filepath.Join(dir, "trace.json")
	expectPath := filepath.Join(dir, "expect.json")
	writeDispatchProofJSON(t, tracePath, cudaprof.DispatchTrace{
		GraphTraceOnly: true,
		GraphReplays:   []cudaprof.DispatchGraphReplay{{GraphID: 42, Opaque: true}},
	})
	writeDispatchProofJSON(t, expectPath, cudaprof.DispatchExpectation{
		Required: []cudaprof.KernelExpectation{{Name: "target_kernel"}},
	})
	var out bytes.Buffer
	err := runDispatchProofCLI([]string{"dispatch-proof", "-trace", tracePath, "-expect", expectPath}, &out)
	var exitErr *exitCodeError
	if !errors.As(err, &exitErr) || exitErr.Code != 3 {
		t.Fatalf("runDispatchProofCLI = %v, want exit 3; output: %s", err, &out)
	}
	want := "reason: required kernel \"target_kernel\" cannot be proven: graph-trace-only capture (1 opaque graph replay(s)) lacks per-node name, graph_node_id, module_id, and CUBIN SHA-256 (cubin_sha256) evidence; --graph-trace=graph records replay timing only for these graphs; recapture with --graph-trace=node"
	for _, line := range strings.Split(out.String(), "\n") {
		if line == want {
			return
		}
	}
	t.Fatalf("output missing exact reason %q; got:\n%s", want, &out)
}

func writeDispatchProofJSON(t *testing.T, path string, v any) {
	t.Helper()
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		t.Fatalf("marshal %s: %v", path, err)
	}
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

func TestDispatchProofJournalModule(t *testing.T) {
	digest := strings.Repeat("a", 64)
	b := newProcessJournalBuilder(1, 1)
	b.append(wire.KindModule, map[string]any{
		"kind": "module", "module_id": 22, "module_sha256": digest,
	})
	b.append(wire.KindActivity, map[string]any{
		"kind": "activity", "subtype": "kernel", "valid": true, "start": 1, "end": 2,
		"name": "required", "module_id": 22,
	})
	b.append(wire.KindFinalized, map[string]any{"kind": "finalized"})
	dir := t.TempDir()
	trace := filepath.Join(dir, "trace.journal")
	if err := os.WriteFile(trace, b.buf.Bytes(), 0600); err != nil {
		t.Fatal(err)
	}
	expect := filepath.Join(dir, "expect.json")
	writeDispatchProofJSON(t, expect, cudaprof.DispatchExpectation{
		Required: []cudaprof.KernelExpectation{{Name: "required", ExpectedCubinSHA256: []string{digest}}},
	})
	var out bytes.Buffer
	if err := runDispatchProofCLI([]string{"dispatch-proof", "-trace", trace, "-expect", expect}, &out); err != nil {
		t.Fatalf("dispatch proof: %v: %s", err, &out)
	}
}
