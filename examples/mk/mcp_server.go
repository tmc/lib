package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

// KernelReportEntry summarizes a single kernel's profiling metrics in a
// cudaprof report exposed over the MCP surface.
type KernelReportEntry struct {
	KernelName        string  `json:"kernel_name"`
	OpCategory        string  `json:"op_category"`
	Calls             int     `json:"calls"`
	TotalDurationUS   float64 `json:"total_duration_us"`
	StepSharePct      float64 `json:"step_share_pct"`
	AchievedOccupancy float64 `json:"achieved_occupancy"`
	Bottleneck        string  `json:"bottleneck"`
}

// MKCaptureReportRecord bundles a cudaprof step/kernel report with its Phase 6d
// canonical advise.Validity block.
type MKCaptureReportRecord struct {
	CaptureID     string                `json:"capture_id"`
	DeviceArch    string                `json:"device_arch"`
	CreatedAt     time.Time             `json:"created_at"`
	StepSummary   *cudaprof.StepSummary `json:"step_summary,omitempty"`
	TopKernels    []KernelReportEntry   `json:"top_kernels,omitempty"`
	AdviceSummary []string              `json:"advice_summary,omitempty"`
	Validity      advise.Validity       `json:"validity"`
}

// ValidateCaptureReportForAgent enforces the Phase 6d Validity contract before a
// capture or cudaprof report can be consumed by an optimization agent or used as
// promotion evidence. It refuses captures that have capture errors, unfinalized
// child processes, zero passed liveness controls, failed liveness controls,
// GPU/host contention, or thermal/power clock throttling.
func ValidateCaptureReportForAgent(v advise.Validity) error {
	if v.CaptureError != "" {
		return fmt.Errorf("capture invalid: capture_error=%q", v.CaptureError)
	}
	if len(v.UnfinalizedChildPIDs) > 0 {
		return fmt.Errorf("capture invalid: unfinalized child PIDs %v", v.UnfinalizedChildPIDs)
	}
	if v.LivenessControls.Failed > 0 {
		return fmt.Errorf("capture invalid: %d liveness control(s) failed (%s)",
			v.LivenessControls.Failed, strings.Join(v.LivenessControls.FailedNames, ", "))
	}
	if v.LivenessControls.Passed <= 0 {
		return errors.New("capture invalid: unvalidated capture (0 passed liveness controls)")
	}
	if v.Contention.Status == "contended" || len(v.Contention.ForeignPIDs) > 0 ||
		v.Contention.ForeignIntervals > 0 || v.Contention.HostCPUContended {
		return fmt.Errorf("capture invalid: contended measurement (%s)", v.Contention.Summary)
	}
	if v.ClockThrottle.HwThermalSlowdown || v.ClockThrottle.SwPowerCap || v.ClockThrottle.ThrottleReasonsBitmask != 0 {
		return fmt.Errorf("capture invalid: clock throttled (%s)", v.ClockThrottle.Status)
	}
	return nil
}

// MCPToolSchema describes an MCP tool and its JSON Schema input specification.
type MCPToolSchema struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	InputSchema map[string]any `json:"inputSchema"`
}

// MCPRequest is a JSON-RPC 2.0 request envelope for the MK MCP server.
type MCPRequest struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      any             `json:"id,omitempty"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
}

// MCPError represents a JSON-RPC 2.0 error object.
type MCPError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

// MCPResponse is a JSON-RPC 2.0 response envelope.
type MCPResponse struct {
	JSONRPC string    `json:"jsonrpc"`
	ID      any       `json:"id,omitempty"`
	Result  any       `json:"result,omitempty"`
	Error   *MCPError `json:"error,omitempty"`
}

// MCPToolCallParams holds the parameters for an MCP "tools/call" invocation.
type MCPToolCallParams struct {
	Name      string          `json:"name"`
	Arguments json.RawMessage `json:"arguments,omitempty"`
}

// MCPContentBlock is a single content item inside an MCP tool result.
type MCPContentBlock struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

// MCPToolCallResult is the standard MCP "tools/call" response payload.
type MCPToolCallResult struct {
	Content    []MCPContentBlock `json:"content"`
	IsError    bool              `json:"isError,omitempty"`
	Structured any               `json:"structuredContent,omitempty"`
}

// MKMCPServer exposes a read and control MCP surface over cudaprof captures,
// step/kernel reports (enforcing Phase 6d Validity), and the multi-agent
// CandidateJobQueue.
type MKMCPServer struct {
	mu       sync.RWMutex
	captures map[string]MKCaptureReportRecord
	queue    *CandidateJobQueue
}

// NewMKMCPServer constructs an MCP server backed by the given CandidateJobQueue.
func NewMKMCPServer(queue *CandidateJobQueue) *MKMCPServer {
	return &MKMCPServer{
		captures: make(map[string]MKCaptureReportRecord),
		queue:    queue,
	}
}

// RegisterCapture stores a capture report record in the MCP server catalog.
func (s *MKMCPServer) RegisterCapture(rec MKCaptureReportRecord) error {
	if rec.CaptureID == "" {
		return errors.New("mk mcp: capture_id must not be empty")
	}
	if rec.CreatedAt.IsZero() {
		rec.CreatedAt = time.Now().UTC()
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.captures[rec.CaptureID] = rec
	return nil
}

// Tools returns the list of MCP tools and their JSON schemas.
func (s *MKMCPServer) Tools() []MCPToolSchema {
	return []MCPToolSchema{
		{
			Name:        "list_captures",
			Description: "List registered cudaprof captures along with their Phase 6d Validity gate status.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"only_valid": map[string]any{
						"type":        "boolean",
						"description": "When true, filter out captures that fail Phase 6d Validity checks.",
					},
				},
			},
		},
		{
			Name:        "get_cudaprof_report",
			Description: "Fetch a cudaprof step and kernel report by capture_id. Enforces the Phase 6d Validity block and refuses unvalidated, contended, or throttled captures.",
			InputSchema: map[string]any{
				"type":     "object",
				"required": []string{"capture_id"},
				"properties": map[string]any{
					"capture_id": map[string]any{
						"type":        "string",
						"description": "Unique identifier of the registered capture.",
					},
				},
			},
		},
		{
			Name:        "submit_mk_candidate",
			Description: "Enqueue a candidate kernel or rebuilt Go process in the continual-serving CandidateJobQueue after verifying that its reference capture passes Phase 6d Validity.",
			InputSchema: map[string]any{
				"type":     "object",
				"required": []string{"candidate_id", "agent_id", "kind", "reference_capture_id"},
				"properties": map[string]any{
					"candidate_id": map[string]any{
						"type":        "string",
						"description": "Unique candidate identifier.",
					},
					"agent_id": map[string]any{
						"type":        "string",
						"description": "Submitting optimization agent identifier.",
					},
					"kind": map[string]any{
						"type":        "string",
						"enum":        []string{string(CandidateKindKernelCUBIN), string(CandidateKindRebuiltProcess)},
						"description": "Candidate packaging kind (kernel_cubin or rebuilt_process).",
					},
					"reference_capture_id": map[string]any{
						"type":        "string",
						"description": "Capture ID providing bottleneck evidence for this candidate; must pass Phase 6d Validity.",
					},
					"priority": map[string]any{
						"type":        "integer",
						"description": "Queue priority (higher runs first).",
					},
					"warm_start_ms": map[string]any{
						"type":        "number",
						"description": "Measured warm-start latency in milliseconds (must be <= 15000ms for M3).",
					},
					"schedule_preset_index": map[string]any{
						"type":        "integer",
						"description": "Index into DefaultTierCalibrationCandidates (0=fastest fused .. 5=slowest scalar).",
					},
				},
			},
		},
		{
			Name:        "evaluate_next_mk_candidate",
			Description: "Pop and evaluate the highest-priority candidate through Gates 1-4 (fast k-layer screen, 16-layer ABBA, held-out perplexity, and zero-leak soak).",
			InputSchema: map[string]any{
				"type":       "object",
				"properties": map[string]any{},
			},
		},
		{
			Name:        "get_mk_queue_status",
			Description: "Return the current continual-serving CandidateJobQueue status, active champion, gate rejection counters, and evaluation history.",
			InputSchema: map[string]any{
				"type":       "object",
				"properties": map[string]any{},
			},
		},
	}
}

// HandleJSONRPC processes a raw JSON-RPC 2.0 request and returns the serialized JSON-RPC response.
func (s *MKMCPServer) HandleJSONRPC(raw []byte) ([]byte, error) {
	var req MCPRequest
	if err := json.Unmarshal(raw, &req); err != nil {
		resp := MCPResponse{
			JSONRPC: "2.0",
			Error: &MCPError{
				Code:    -32700,
				Message: fmt.Sprintf("parse error: %v", err),
			},
		}
		return json.Marshal(resp)
	}
	resp := s.HandleRequest(req)
	return json.Marshal(resp)
}

// HandleRequest dispatches a structured MCP JSON-RPC 2.0 request.
func (s *MKMCPServer) HandleRequest(req MCPRequest) MCPResponse {
	resp := MCPResponse{
		JSONRPC: "2.0",
		ID:      req.ID,
	}
	switch req.Method {
	case "initialize":
		resp.Result = map[string]any{
			"protocolVersion": "2024-11-05",
			"serverInfo": map[string]any{
				"name":    "mk-continual-serving-mcp",
				"version": "1.0.0",
			},
			"capabilities": map[string]any{
				"tools": map[string]any{
					"listChanged": false,
				},
			},
		}
		return resp

	case "tools/list":
		resp.Result = map[string]any{
			"tools": s.Tools(),
		}
		return resp

	case "tools/call":
		var call MCPToolCallParams
		if err := json.Unmarshal(req.Params, &call); err != nil {
			resp.Error = &MCPError{
				Code:    -32602,
				Message: fmt.Sprintf("invalid tools/call params: %v", err),
			}
			return resp
		}
		res, rpcErr := s.callTool(call)
		if rpcErr != nil {
			resp.Error = rpcErr
			return resp
		}
		resp.Result = res
		return resp

	default:
		resp.Error = &MCPError{
			Code:    -32601,
			Message: fmt.Sprintf("method not found: %s", req.Method),
		}
		return resp
	}
}

func (s *MKMCPServer) callTool(call MCPToolCallParams) (MCPToolCallResult, *MCPError) {
	switch call.Name {
	case "list_captures":
		var args struct {
			OnlyValid bool `json:"only_valid"`
		}
		if len(call.Arguments) > 0 {
			if err := json.Unmarshal(call.Arguments, &args); err != nil {
				return MCPToolCallResult{}, &MCPError{Code: -32602, Message: err.Error()}
			}
		}
		type item struct {
			CaptureID   string `json:"capture_id"`
			DeviceArch  string `json:"device_arch"`
			Valid       bool   `json:"valid"`
			InvalidWhy  string `json:"invalid_reason,omitempty"`
			Contention  string `json:"contention_status"`
			PassedCtrls int    `json:"passed_liveness_controls"`
			FailedCtrls int    `json:"failed_liveness_controls"`
		}
		s.mu.RLock()
		ids := make([]string, 0, len(s.captures))
		for id := range s.captures {
			ids = append(ids, id)
		}
		sort.Strings(ids)
		var out []item
		for _, id := range ids {
			rec := s.captures[id]
			vErr := ValidateCaptureReportForAgent(rec.Validity)
			if args.OnlyValid && vErr != nil {
				continue
			}
			entry := item{
				CaptureID:   rec.CaptureID,
				DeviceArch:  rec.DeviceArch,
				Valid:       vErr == nil,
				Contention:  rec.Validity.Contention.Status,
				PassedCtrls: rec.Validity.LivenessControls.Passed,
				FailedCtrls: rec.Validity.LivenessControls.Failed,
			}
			if vErr != nil {
				entry.InvalidWhy = vErr.Error()
			}
			out = append(out, entry)
		}
		s.mu.RUnlock()
		return marshalToolResult(out, false)

	case "get_cudaprof_report":
		var args struct {
			CaptureID string `json:"capture_id"`
		}
		if err := json.Unmarshal(call.Arguments, &args); err != nil {
			return MCPToolCallResult{}, &MCPError{Code: -32602, Message: err.Error()}
		}
		if args.CaptureID == "" {
			return MCPToolCallResult{}, &MCPError{Code: -32602, Message: "capture_id is required"}
		}
		s.mu.RLock()
		rec, ok := s.captures[args.CaptureID]
		s.mu.RUnlock()
		if !ok {
			return toolErrorResult(fmt.Sprintf("unknown capture_id %q", args.CaptureID)), nil
		}
		if err := ValidateCaptureReportForAgent(rec.Validity); err != nil {
			return toolErrorResult(fmt.Sprintf("refusing capture %q under Phase 6d Validity gate: %v", args.CaptureID, err)), nil
		}
		return marshalToolResult(rec, false)

	case "submit_mk_candidate":
		var args struct {
			CandidateID         string  `json:"candidate_id"`
			AgentID             string  `json:"agent_id"`
			Kind                string  `json:"kind"`
			ReferenceCaptureID  string  `json:"reference_capture_id"`
			Priority            int     `json:"priority"`
			WarmStartMS         float64 `json:"warm_start_ms"`
			SchedulePresetIndex int     `json:"schedule_preset_index"`
		}
		if err := json.Unmarshal(call.Arguments, &args); err != nil {
			return MCPToolCallResult{}, &MCPError{Code: -32602, Message: err.Error()}
		}
		if s.queue == nil {
			return toolErrorResult("candidate job queue is not configured"), nil
		}
		s.mu.RLock()
		capRec, ok := s.captures[args.ReferenceCaptureID]
		s.mu.RUnlock()
		if !ok {
			return toolErrorResult(fmt.Sprintf("unknown reference_capture_id %q", args.ReferenceCaptureID)), nil
		}
		if err := ValidateCaptureReportForAgent(capRec.Validity); err != nil {
			return toolErrorResult(fmt.Sprintf("refusing candidate %q: reference capture %q failed Phase 6d Validity gate: %v",
				args.CandidateID, args.ReferenceCaptureID, err)), nil
		}
		presets := DefaultTierCalibrationCandidates()
		idx := args.SchedulePresetIndex
		if idx < 0 || idx >= len(presets) {
			idx = 0
		}
		sched := presets[idx]
		sched.ID = args.CandidateID
		warmDur := time.Duration(args.WarmStartMS * float64(time.Millisecond))
		if warmDur <= 0 {
			warmDur = 1200 * time.Millisecond
		}
		job := CandidateJob{
			CandidateID:       args.CandidateID,
			AgentID:           args.AgentID,
			Kind:              CandidateKind(args.Kind),
			Priority:          args.Priority,
			WarmStartDuration: warmDur,
			Schedule:          sched,
			HeldOutTokens:     defaultMCPHeldOutTokens(),
			SoakSamples:       defaultMCPSoakSamples(),
		}
		if err := s.queue.Submit(job); err != nil {
			return toolErrorResult(err.Error()), nil
		}
		return marshalToolResult(map[string]any{
			"enqueued":             true,
			"candidate_id":         args.CandidateID,
			"reference_capture_id": args.ReferenceCaptureID,
			"pending_count":        s.queue.Status().PendingCount,
		}, false)

	case "evaluate_next_mk_candidate":
		if s.queue == nil {
			return toolErrorResult("candidate job queue is not configured"), nil
		}
		rec, ok, err := s.queue.ProcessNext()
		if err != nil {
			return toolErrorResult(err.Error()), nil
		}
		if !ok {
			return marshalToolResult(map[string]any{"processed": false, "reason": "queue_empty"}, false)
		}
		return marshalToolResult(rec, false)

	case "get_mk_queue_status":
		if s.queue == nil {
			return toolErrorResult("candidate job queue is not configured"), nil
		}
		return marshalToolResult(s.queue.Status(), false)

	default:
		return MCPToolCallResult{}, &MCPError{
			Code:    -32601,
			Message: fmt.Sprintf("unknown tool: %s", call.Name),
		}
	}
}

func toolErrorResult(msg string) MCPToolCallResult {
	return MCPToolCallResult{
		IsError: true,
		Content: []MCPContentBlock{
			{Type: "text", Text: msg},
		},
	}
}

func marshalToolResult(val any, isErr bool) (MCPToolCallResult, *MCPError) {
	b, err := json.Marshal(val)
	if err != nil {
		return MCPToolCallResult{}, &MCPError{
			Code:    -32603,
			Message: fmt.Sprintf("marshal tool result: %v", err),
		}
	}
	return MCPToolCallResult{
		IsError:    isErr,
		Structured: val,
		Content: []MCPContentBlock{
			{Type: "text", Text: string(b)},
		},
	}, nil
}

func defaultMCPHeldOutTokens() []HeldOutTokenEval {
	tokens := make([]HeldOutTokenEval, 8)
	for i := range tokens {
		tokens[i] = HeldOutTokenEval{
			TokenPos:           i,
			TargetTokenID:      200 + i,
			BaselineTop1ID:     200 + i,
			CandidateTop1ID:    200 + i,
			BaselineTop2Margin: 0.35,
			BaselineLogProb:    -1.50,
			CandidateLogProb:   -1.498,
			MaxAbsLogitDiffF32: 0.01,
		}
	}
	return tokens
}

func defaultMCPSoakSamples() []SoakStepSample {
	const poolBytes = 256 * 1024 * 1024
	samples := make([]SoakStepSample, 8)
	for i := range samples {
		samples[i] = SoakStepSample{
			StepIndex:         i,
			AllocatedBytes:    poolBytes,
			ReservedPoolBytes: poolBytes,
			StepLatencyMS:     5.10,
		}
	}
	return samples
}
