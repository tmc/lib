package main

import (
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

func TestMCPServerToolsAndValidity(t *testing.T) {
	probes := DefaultTierCalibrationCandidates()
	queue, err := NewCandidateJobQueue(probes[3])
	if err != nil {
		t.Fatalf("NewCandidateJobQueue: %v", err)
	}
	srv := NewMKMCPServer(queue)

	abbaPct := 1.4
	// 1. Register a clean, validated capture on sm_121a.
	validCap := MKCaptureReportRecord{
		CaptureID:  "cap_valid_sm121a_decode",
		DeviceArch: "sm_121a",
		CreatedAt:  time.Date(2026, 11, 7, 17, 0, 0, 0, time.UTC),
		StepSummary: &cudaprof.StepSummary{
			StepSpanNs:         4820000,
			KernelSpanNs:       4610000,
			AttributedLaunches: 16,
		},
		TopKernels: []KernelReportEntry{
			{
				KernelName:        "mk_fused_rmsnorm_qkv_bf16",
				OpCategory:        "qkv_proj",
				Calls:             16,
				TotalDurationUS:   1420.5,
				StepSharePct:      29.47,
				AchievedOccupancy: 0.62,
				Bottleneck:        "dram_bandwidth",
			},
		},
		AdviceSummary: []string{
			"fuse residual add + rmsnorm epilogue into gate_up_proj",
		},
		Validity: advise.Validity{
			LivenessControls: advise.ValidityLivenessControls{
				Passed:      3,
				Failed:      0,
				PassedNames: []string{"cupti_activity_nonempty", "step_profiler_attributed", "clock_sampled"},
				Status:      "3 passed, 0 failed",
			},
			Overhead: advise.ValidityOverhead{
				Mode:            "measured-abba",
				MeasuredABBAPct: &abbaPct,
				Summary:         "1.40% (measured ABBA)",
			},
			Contention: advise.ValidityContention{
				Status:  "uncontended",
				Summary: "uncontended (gb10_host_cpu=clean)",
			},
			ClockThrottle: advise.ValidityClockThrottle{
				StartSMClockMHz: 2400,
				EndSMClockMHz:   2400,
				Status:          "start=2400MHz end=2400MHz SwPowerCap=false HwThermalSlowdown=false (unthrottled)",
			},
		},
	}
	if err := srv.RegisterCapture(validCap); err != nil {
		t.Fatalf("RegisterCapture valid: %v", err)
	}

	// 2. Register an unvalidated capture (failed liveness control).
	unvalidatedCap := validCap
	unvalidatedCap.CaptureID = "cap_unvalidated_liveness_fail"
	unvalidatedCap.Validity.LivenessControls = advise.ValidityLivenessControls{
		Passed:      1,
		Failed:      1,
		PassedNames: []string{"clock_sampled"},
		FailedNames: []string{"cupti_activity_nonempty"},
		Status:      "1 passed, 1 failed (failed: cupti_activity_nonempty)",
	}
	if err := srv.RegisterCapture(unvalidatedCap); err != nil {
		t.Fatalf("RegisterCapture unvalidated: %v", err)
	}

	// 3. Register a contended capture (foreign GPU PID + host CPU contention).
	contendedCap := validCap
	contendedCap.CaptureID = "cap_contended_foreign_pid"
	contendedCap.Validity.Contention = advise.ValidityContention{
		Status:           "contended",
		ForeignPIDs:      []uint32{98123},
		ForeignIntervals: 4,
		HostCPUContended: true,
		HostTopCPUProcs:  []string{"python3"},
		Summary:          "contended (foreign_pids=[98123] intervals=4, gb10_host_cpu=contended(python3))",
	}
	if err := srv.RegisterCapture(contendedCap); err != nil {
		t.Fatalf("RegisterCapture contended: %v", err)
	}

	// 4. Register an unfinalized child PID capture.
	unfinalizedCap := validCap
	unfinalizedCap.CaptureID = "cap_unfinalized_child"
	unfinalizedCap.Validity.UnfinalizedChildPIDs = []uint64{55102}
	if err := srv.RegisterCapture(unfinalizedCap); err != nil {
		t.Fatalf("RegisterCapture unfinalized: %v", err)
	}

	// Verify initialize and tools/list schema discovery via raw JSON-RPC.
	rawInit, err := srv.HandleJSONRPC([]byte(`{"jsonrpc":"2.0","id":1,"method":"initialize"}`))
	if err != nil {
		t.Fatalf("HandleJSONRPC initialize: %v", err)
	}
	if !strings.Contains(string(rawInit), "mk-continual-serving-mcp") {
		t.Fatalf("unexpected initialize response: %s", string(rawInit))
	}

	listResp := srv.HandleRequest(MCPRequest{
		JSONRPC: "2.0",
		ID:      2,
		Method:  "tools/list",
	})
	if listResp.Error != nil {
		t.Fatalf("tools/list error: %+v", listResp.Error)
	}
	toolsMap, ok := listResp.Result.(map[string]any)
	if !ok {
		t.Fatalf("tools/list unexpected result type %T", listResp.Result)
	}
	toolsSlice, ok := toolsMap["tools"].([]MCPToolSchema)
	if !ok || len(toolsSlice) != 5 {
		t.Fatalf("tools/list returned %d tools, want 5", len(toolsSlice))
	}
	for _, tool := range toolsSlice {
		if tool.Name == "" || tool.Description == "" || tool.InputSchema["type"] != "object" {
			t.Errorf("invalid schema for tool %+v", tool)
		}
	}

	// Verify get_cudaprof_report succeeds on the valid capture.
	validCall := callMCPTool(t, srv, "get_cudaprof_report", map[string]any{
		"capture_id": "cap_valid_sm121a_decode",
	})
	if validCall.IsError {
		t.Fatalf("expected valid capture report to succeed, got error: %+v", validCall.Content)
	}
	if !strings.Contains(validCall.Content[0].Text, "mk_fused_rmsnorm_qkv_bf16") {
		t.Errorf("valid report missing kernel entry: %s", validCall.Content[0].Text)
	}

	// Verify get_cudaprof_report refuses unvalidated, contended, and unfinalized captures.
	for _, badID := range []string{
		"cap_unvalidated_liveness_fail",
		"cap_contended_foreign_pid",
		"cap_unfinalized_child",
	} {
		badCall := callMCPTool(t, srv, "get_cudaprof_report", map[string]any{
			"capture_id": badID,
		})
		if !badCall.IsError {
			t.Errorf("expected get_cudaprof_report(%q) to be refused by Phase 6d Validity gate, but succeeded", badID)
		}
		t.Logf("refused %s as expected: %s", badID, badCall.Content[0].Text)
	}

	// Verify submit_mk_candidate refuses a candidate backed by a contended capture.
	badSubmit := callMCPTool(t, srv, "submit_mk_candidate", map[string]any{
		"candidate_id":          "cand_from_contended_capture",
		"agent_id":              "agent-mcp-client",
		"kind":                  string(CandidateKindRebuiltProcess),
		"reference_capture_id":  "cap_contended_foreign_pid",
		"priority":              10,
		"warm_start_ms":         3200,
		"schedule_preset_index": 0,
	})
	if !badSubmit.IsError {
		t.Fatalf("expected submit_mk_candidate with contended reference capture to be refused")
	}

	// Verify submit_mk_candidate succeeds when backed by the valid capture, and promotes via evaluate_next_mk_candidate.
	goodSubmit := callMCPTool(t, srv, "submit_mk_candidate", map[string]any{
		"candidate_id":          "cand_from_valid_capture_gb10",
		"agent_id":              "agent-mcp-client",
		"kind":                  string(CandidateKindRebuiltProcess),
		"reference_capture_id":  "cap_valid_sm121a_decode",
		"priority":              25,
		"warm_start_ms":         3200,
		"schedule_preset_index": 0, // fastest fused schedule
	})
	if goodSubmit.IsError {
		t.Fatalf("submit_mk_candidate failed on valid capture: %s", goodSubmit.Content[0].Text)
	}

	evalCall := callMCPTool(t, srv, "evaluate_next_mk_candidate", map[string]any{})
	if evalCall.IsError {
		t.Fatalf("evaluate_next_mk_candidate failed: %s", evalCall.Content[0].Text)
	}

	statusCall := callMCPTool(t, srv, "get_mk_queue_status", map[string]any{})
	if statusCall.IsError {
		t.Fatalf("get_mk_queue_status failed: %s", statusCall.Content[0].Text)
	}
	if !strings.Contains(statusCall.Content[0].Text, `"champion_candidate_id":"cand_from_valid_capture_gb10"`) {
		t.Errorf("expected champion_candidate_id to be updated to cand_from_valid_capture_gb10, got: %s",
			statusCall.Content[0].Text)
	}
}

func callMCPTool(t *testing.T, srv *MKMCPServer, name string, args map[string]any) MCPToolCallResult {
	t.Helper()
	argBytes, err := json.Marshal(args)
	if err != nil {
		t.Fatalf("marshal args: %v", err)
	}
	paramBytes, err := json.Marshal(MCPToolCallParams{
		Name:      name,
		Arguments: argBytes,
	})
	if err != nil {
		t.Fatalf("marshal params: %v", err)
	}
	resp := srv.HandleRequest(MCPRequest{
		JSONRPC: "2.0",
		ID:      99,
		Method:  "tools/call",
		Params:  paramBytes,
	})
	if resp.Error != nil {
		t.Fatalf("tools/call %s RPC error: %+v", name, resp.Error)
	}
	res, ok := resp.Result.(MCPToolCallResult)
	if !ok {
		t.Fatalf("tools/call %s unexpected result type %T", name, resp.Result)
	}
	return res
}
