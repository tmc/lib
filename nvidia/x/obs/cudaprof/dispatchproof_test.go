package cudaprof

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func TestDispatchProof(t *testing.T) {
	const (
		goodDigest  = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
		staleDigest = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
	)
	stream7 := uint32(7)
	graph42 := uint32(42)

	tests := []struct {
		name            string
		trace           DispatchTrace
		expectation     DispatchExpectation
		wantStatus      DispatchVerdictStatus
		wantCubinStatus string
		wantReasonSub   string
		wantMissing     int
		wantForbidden   int
	}{
		{
			name: "clean dispatch match with cubin digest",
			trace: DispatchTrace{
				Modules: []DispatchModule{
					{DriverID: 11, CubinSHA256: goodDigest},
				},
				Launches: []DispatchLaunch{
					{Name: "fused_moe_v3_2_kernel", Stream: 7, GraphID: 42, GraphNodeID: 101, ModuleID: 11, Count: 4},
				},
			},
			expectation: DispatchExpectation{
				TargetStream:  &stream7,
				TargetGraphID: &graph42,
				Required: []KernelExpectation{
					{
						Pattern:                `fused_moe_v3_2`,
						ExpectedCubinSHA256:    []string{"sha256:" + strings.ToUpper(goodDigest)},
						ExpectedModuleIDs:      []uint32{11},
						MinLaunches:            4,
						MinGraphNodeExecutions: 4,
					},
				},
				Forbidden: []ForbiddenKernel{
					{Pattern: `gatherTopK`, Reason: "stock fallback must not run"},
				},
			},
			wantStatus:      DispatchVerdictPass,
			wantCubinStatus: CubinStatusVerified,
		},
		{
			name: "stale staging binary right symbol wrong cubin",
			trace: DispatchTrace{
				Launches: []DispatchLaunch{
					{Name: "fused_moe_v3_2_kernel", Stream: 7, CubinSHA256: staleDigest, Count: 2},
				},
			},
			expectation: DispatchExpectation{
				Required: []KernelExpectation{
					{
						Name:                "fused_moe_v3_2_kernel",
						ExpectedCubinSHA256: []string{goodDigest},
						MinLaunches:         1,
					},
				},
			},
			wantStatus:      DispatchVerdictFail,
			wantCubinStatus: CubinStatusMismatch,
			wantReasonSub:   staleDigest,
		},
		{
			name: "silent fallback forbidden stock kernel ran",
			trace: DispatchTrace{
				Launches: []DispatchLaunch{
					{Name: "fused_moe_v3_2_kernel", CubinSHA256: goodDigest, Count: 2},
					{Name: "gatherTopK_v2", CubinSHA256: staleDigest, Count: 1},
				},
			},
			expectation: DispatchExpectation{
				Required: []KernelExpectation{
					{
						Name:                "fused_moe_v3_2_kernel",
						ExpectedCubinSHA256: []string{goodDigest},
					},
				},
				Forbidden: []ForbiddenKernel{
					{Pattern: `gatherTopK`, Reason: "stock fallback"},
				},
			},
			wantStatus:      DispatchVerdictFail,
			wantCubinStatus: CubinStatusVerified,
			wantReasonSub:   "gatherTopK_v2",
			wantForbidden:   1,
		},
		{
			name: "missing cubin metadata when cubin proof required",
			trace: DispatchTrace{
				Launches: []DispatchLaunch{
					{Name: "fused_moe_v3_2_kernel", Stream: 7, Count: 3},
				},
			},
			expectation: DispatchExpectation{
				Required: []KernelExpectation{
					{
						Name:                "fused_moe_v3_2_kernel",
						ExpectedCubinSHA256: []string{goodDigest},
					},
				},
			},
			wantStatus:      DispatchVerdictUnproven,
			wantCubinStatus: CubinStatusUnprovenMissingCubin,
			wantReasonSub:   "lack CUBIN SHA-256 metadata",
		},
		{
			name: "graph trace only capture lacks per-node kernel and cubin identity",
			trace: DispatchTrace{
				GraphTraceOnly: true,
				GraphReplays: []DispatchGraphReplay{
					{GraphID: 42, Stream: 7, Opaque: true},
				},
			},
			expectation: DispatchExpectation{
				Required: []KernelExpectation{
					{
						Name:                "fused_moe_v3_2_kernel",
						ExpectedCubinSHA256: []string{goodDigest},
					},
				},
			},
			wantStatus:      DispatchVerdictUnproven,
			wantCubinStatus: CubinStatusUnprovenGraphTrace,
			wantReasonSub:   "graph-trace-only",
		},
		{
			name: "missing required kernel on kernel-record trace",
			trace: DispatchTrace{
				Launches: []DispatchLaunch{
					{Name: "unrelated_gemm", Stream: 7, CubinSHA256: goodDigest, Count: 5},
				},
			},
			expectation: DispatchExpectation{
				Required: []KernelExpectation{
					{
						Name:        "fused_moe_v3_2_kernel",
						MinLaunches: 2,
					},
				},
			},
			wantStatus:      DispatchVerdictFail,
			wantCubinStatus: CubinStatusNotRequired,
			wantReasonSub:   "observed 0 launch(es)",
			wantMissing:     1,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			verdict, err := VerifyDispatchProof(tc.trace, tc.expectation)
			if err != nil {
				t.Fatalf("VerifyDispatchProof returned unexpected error: %v", err)
			}
			if verdict.Status != tc.wantStatus {
				t.Fatalf("status = %q, want %q (summary: %s)", verdict.Status, tc.wantStatus, verdict.Summary)
			}
			if len(verdict.RequiredResults) > 0 && tc.wantCubinStatus != "" {
				if got := verdict.RequiredResults[0].CubinStatus; got != tc.wantCubinStatus {
					t.Errorf("cubin_status = %q, want %q", got, tc.wantCubinStatus)
				}
			}
			if tc.wantReasonSub != "" && !strings.Contains(verdict.Summary, tc.wantReasonSub) {
				t.Errorf("summary %q does not contain %q", verdict.Summary, tc.wantReasonSub)
			}
			if len(verdict.MissingRequired) != tc.wantMissing {
				t.Errorf("missing_required = %d, want %d", len(verdict.MissingRequired), tc.wantMissing)
			}
			if len(verdict.UnexpectedForbidden) != tc.wantForbidden {
				t.Errorf("unexpected_forbidden = %d, want %d", len(verdict.UnexpectedForbidden), tc.wantForbidden)
			}
		})
	}
}

func TestDispatchProofExtractFromTimeline(t *testing.T) {
	const digest = "1234567890abcdef1234567890abcdef1234567890abcdef1234567890abcdef"
	records := timeline.Records{
		Activities: []timeline.Activity{
			{Subtype: "kernel", Name: "candidate_v3_2", Stream: 3, GraphID: 9, GraphNodeID: 55, Module: 21},
			{Subtype: "memcpy", Name: "DtoD", Stream: 3},
		},
		Graphs: []timeline.Activity{
			{Subtype: "graph", GraphID: 9, Stream: 3},
		},
		GraphNodes: 1,
	}
	modules := []Module{
		{ID: "mod-21", DriverID: 21, ImageSHA256: digest},
	}

	trace := ExtractDispatchTrace(records, modules)
	verdict, err := VerifyDispatchProof(trace, DispatchExpectation{
		Required: []KernelExpectation{
			{
				Name:                   "candidate_v3_2",
				ExpectedCubinSHA256:    []string{digest},
				MinLaunches:            1,
				MinGraphNodeExecutions: 1,
			},
		},
	})
	if err != nil {
		t.Fatalf("VerifyDispatchProof: %v", err)
	}
	if verdict.Status != DispatchVerdictPass {
		t.Fatalf("status = %q, want PASS: %s", verdict.Status, verdict.Summary)
	}

	opaqueTrace := ExtractDispatchTrace(timeline.Records{
		Graphs: []timeline.Activity{
			{Subtype: "graph", GraphID: 99, Stream: 3},
		},
		GraphNodes: 0,
	}, nil)
	if !opaqueTrace.GraphTraceOnly {
		t.Fatalf("expected GraphTraceOnly=true for opaque graph-only records")
	}
}

func TestDispatchProofSASSFallback(t *testing.T) {
	cubin := strings.Repeat("a", 64)
	repacked := strings.Repeat("b", 64)
	sass := strings.Repeat("c", 64)
	expect := DispatchExpectation{
		Required: []KernelExpectation{{
			Pattern: ".*", ExpectedCubinSHA256: []string{cubin},
			ExpectedSassSHA256: []string{" SHA256:" + strings.ToUpper(sass) + " "},
		}},
	}
	for _, tt := range []struct {
		name, binary, section string
		want                  DispatchVerdictStatus
	}{
		{"same cubin", cubin, "", DispatchVerdictPass},
		{"repacked", repacked, sass, DispatchVerdictPass},
		{"wrong section", repacked, strings.Repeat("d", 64), DispatchVerdictFail},
		{"unattributable real launch", "", "", DispatchVerdictUnproven},
	} {
		t.Run(tt.name, func(t *testing.T) {
			trace := DispatchTrace{Launches: []DispatchLaunch{
				{Name: "kernel", CubinSHA256: tt.binary, SassSHA256: tt.section, ModuleID: 22},
				{Name: "<false>"},
			}}
			got, err := VerifyDispatchProof(trace, expect)
			if err != nil {
				t.Fatal(err)
			}
			if got.Status != tt.want || got.TotalLaunches != 1 {
				t.Fatalf("status = %s, launches = %d, want %s and 1: %s", got.Status, got.TotalLaunches, tt.want, got.Summary)
			}
		})
	}
}

func TestDispatchProofSampledNodesUnproven(t *testing.T) {
	trace := DispatchTrace{
		SampledGraphNodes: true,
		Launches:          []DispatchLaunch{{Name: "kernel", Count: 1, GraphNodeID: 1}},
	}
	verdict, err := VerifyDispatchProof(trace, DispatchExpectation{
		Required: []KernelExpectation{{Name: "kernel"}},
	})
	if err != nil || verdict.Status != DispatchVerdictUnproven {
		t.Fatalf("observed sampled launch: got %+v, %v, want UNPROVEN", verdict, err)
	}
}
