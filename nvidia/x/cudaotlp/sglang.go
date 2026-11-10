package cudaotlp

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"strconv"

	"github.com/tmc/lib/nvidia/x/spanschema"
)

// SGLangAttribution summarizes the observed token-to-step joins in a SGLang
// export. Sampling weights do not turn missing observations into coverage.
type SGLangAttribution struct {
	Steps          int                      `json:"steps"`
	Requests       int                      `json:"requests"`
	Tokens         int                      `json:"tokens"`
	JoinedTokens   int                      `json:"joined_tokens"`
	UnjoinedTokens int                      `json:"unjoined_tokens"`
	JoinFraction   float64                  `json:"join_fraction"`
	WeightedTokens uint64                   `json:"weighted_tokens"`
	Samples        []SGLangTokenAttribution `json:"samples"`
}

// SGLangTokenAttribution binds one observed token event to its producer step.
// Unknown device duration is absent, not zero. ITL includes scheduler, device,
// output processing, and IPC time; it is not the CPU scheduling interval alone.
type SGLangTokenAttribution struct {
	RequestID       string   `json:"request_id"`
	TokenIndex      uint64   `json:"token_index"`
	TimeNS          uint64   `json:"time_ns"`
	StepID          string   `json:"step_id,omitempty"`
	Joined          bool     `json:"joined"`
	SampleRate      uint64   `json:"SampleRate"`
	ITLMS           *float64 `json:"itl_ms,omitempty"`
	GPUDurationMS   *float64 `json:"gpu_duration_ms,omitempty"`
	InjectedSleepMS float64  `json:"injected_sleep_ms,omitempty"`
	Cause           string   `json:"cause"`
}

// SGLangAttributeKeys returns the registered attributes of the local SGLang
// step/request adapter. These keys also belong to the shared vocabulary.
func SGLangAttributeKeys() []string {
	return []string{"engine", "span_kind", "step_id", "request_id", "token_index", "SampleRate", "tail", "forward_mode", "decode_rows", "prefill_rows", "prefill_tokens", "chunk_index", "chunk_size", "running_queue_size", "waiting_queue_size", "exec_mode", "graph_bs_bucket", "gpu_duration_ms", "host_scheduler_ms", "ipc_wait_ms", "cpu_start_ns", "cpu_end_ns", "gpu_start_ns", "gpu_end_ns", "injected_sleep_ms", "timing_status", "gpu_clock", "token_count", "schema_version", "ipc_status", "gpu_timing_status", "gpu_origin_host_ns", "host_result_ms", "emission_stage", "graph_bucket_status", "chunk_status", "error"}
}

// ReadSGLangSpans reads the ordinary cudaotlp JSONL representation and checks
// the local adapter's vocabulary and sampling stamps. It does not require
// complete token joins; AttributeSGLang reports missing step observations.
// Exports containing only aborted requests with no token events remain readable;
// AttributeSGLang returns an error because their join coverage is undefined.
func ReadSGLangSpans(r io.Reader) ([]Span, error) {
	spans, err := ReadSpansJSONL(r)
	if err != nil {
		return nil, err
	}
	if _, err := AttributeSGLang(spans); err != nil && !errors.Is(err, errNoSGLangTokens) {
		return nil, err
	}
	return spans, nil
}

// AttributeSGLang joins observed request token events to step spans regardless
// of file order. It joins within each trace and rejects ambiguous producer step IDs and
// missing sampling stamps.
// JoinFraction's denominator is all observed token events, including tokens
// with absent or unknown step IDs. An empty token stream is an error.
func AttributeSGLang(spans []Span) (SGLangAttribution, error) {
	var out SGLangAttribution
	type producerKey struct{ traceID, stepID string }
	steps := make(map[producerKey]Span)
	for i, s := range spans {
		if _, err := decodeID(s.TraceID, 16); err != nil {
			return out, fmt.Errorf("sglang span %d trace_id: %w", i, err)
		}
		if _, err := decodeID(s.SpanID, 8); err != nil {
			return out, fmt.Errorf("sglang span %d span_id: %w", i, err)
		}
		if s.ParentID != "" {
			if _, err := decodeID(s.ParentID, 8); err != nil {
				return out, fmt.Errorf("sglang span %d parent_id: %w", i, err)
			}
		}
		if s.Attrs["engine"] != "sglang" {
			return out, fmt.Errorf("sglang span %d: engine must be sglang", i)
		}
		if s.End < s.Start {
			return out, fmt.Errorf("sglang span %d: %w", i, ErrInvertedStageSpan)
		}
		if err := checkSGLangAttrs(s.Attrs); err != nil {
			return out, fmt.Errorf("sglang span %d: %w", i, err)
		}
		rate, err := sampleRate(s.Attrs)
		if err != nil {
			return out, fmt.Errorf("sglang span %d: %w", i, err)
		}
		if tail, _ := s.Attrs["tail"].(bool); tail && rate != 1 {
			return out, fmt.Errorf("sglang span %d: tail SampleRate must be one", i)
		}
		switch s.Attrs["span_kind"] {
		case "step":
			id, ok := stepID(s.Attrs["step_id"])
			if !ok {
				return out, fmt.Errorf("sglang span %d: step_id is required", i)
			}
			key := producerKey{s.TraceID, id}
			if _, ok := steps[key]; ok {
				return out, fmt.Errorf("sglang step %s: duplicate step_id", id)
			}
			steps[key] = s
			out.Steps++
		case "request":
			out.Requests++
		default:
			return out, fmt.Errorf("sglang span %d: span_kind must be step or request", i)
		}
	}
	for _, s := range spans {
		if s.Attrs["span_kind"] != "request" {
			continue
		}
		rid, _ := s.Attrs["request_id"].(string)
		if rid == "" {
			rid = s.SpanID
		}
		seen := make(map[uint64]bool)
		var previous uint64
		for _, e := range s.Events {
			if e.Name != "token" {
				continue
			}
			if err := checkSGLangAttrs(e.Attrs); err != nil {
				return out, fmt.Errorf("sglang request %s: %w", rid, err)
			}
			rate, err := sampleRate(e.Attrs)
			if err != nil {
				return out, fmt.Errorf("sglang request %s token: %w", rid, err)
			}
			if tail, _ := e.Attrs["tail"].(bool); tail && rate != 1 {
				return out, fmt.Errorf("sglang request %s: tail token SampleRate must be one", rid)
			}
			index, ok := unsignedInteger(e.Attrs["token_index"])
			if !ok || seen[index] {
				return out, fmt.Errorf("sglang request %s: invalid or duplicate token_index", rid)
			}
			seen[index] = true
			if e.Time < s.Start || e.Time > s.End || previous > e.Time {
				return out, fmt.Errorf("sglang request %s: token timestamps out of order or range", rid)
			}
			a := SGLangTokenAttribution{RequestID: rid, TokenIndex: index, TimeNS: e.Time, SampleRate: rate, Cause: "unjoined"}
			if previous != 0 {
				ms := float64(e.Time-previous) / 1e6
				a.ITLMS = &ms
			}
			previous = e.Time
			a.StepID, _ = stepID(e.Attrs["step_id"])
			step, found := steps[producerKey{s.TraceID, a.StepID}]
			if a.StepID != "" && found {
				a.Joined = true
				a.Cause = "unattributed"
				if v, ok := nonnegativeNumber(step.Attrs["gpu_duration_ms"]); ok {
					a.GPUDurationMS = &v
				}
				if v, ok := nonnegativeNumber(step.Attrs["injected_sleep_ms"]); ok {
					a.InjectedSleepMS = v
					if v > 0 {
						a.Cause = "injected_sleep"
					}
				}
				if tail, _ := e.Attrs["tail"].(bool); tail {
					stepRate, _ := sampleRate(step.Attrs)
					if rate != 1 || stepRate != 1 {
						return out, fmt.Errorf("sglang request %s: tail token and producer step SampleRate must be one", rid)
					}
				}
				out.JoinedTokens++
			} else {
				out.UnjoinedTokens++
			}
			if ^uint64(0)-out.WeightedTokens < rate {
				return out, fmt.Errorf("sglang weighted token count overflow")
			}
			out.WeightedTokens += rate
			out.Tokens++
			out.Samples = append(out.Samples, a)
		}
	}
	if out.Tokens == 0 {
		return out, errNoSGLangTokens
	}
	out.JoinFraction = float64(out.JoinedTokens) / float64(out.Tokens)
	return out, nil
}

var errNoSGLangTokens = errors.New("sglang export has no token observations")

func checkSGLangAttrs(attrs map[string]any) error {
	for k := range attrs {
		if !spanschema.Valid(k) {
			return fmt.Errorf("unregistered attribute %s", k)
		}
	}
	return nil
}

func sampleRate(attrs map[string]any) (uint64, error) {
	n, ok := unsignedInteger(attrs["SampleRate"])
	if !ok || n == 0 {
		return 0, fmt.Errorf("SampleRate must be a positive integer")
	}
	return n, nil
}

func unsignedInteger(v any) (uint64, bool) {
	var raw string
	switch n := v.(type) {
	case json.Number:
		raw = string(n)
	case int:
		if n < 0 {
			return 0, false
		}
		return uint64(n), true
	case int64:
		if n < 0 {
			return 0, false
		}
		return uint64(n), true
	case uint64:
		return n, true
	case float64:
		if math.IsNaN(n) || math.IsInf(n, 0) || n < 0 || n >= math.Exp2(64) || math.Trunc(n) != n {
			return 0, false
		}
		return uint64(n), true
	default:
		return 0, false
	}
	n, err := strconv.ParseUint(raw, 10, 64)
	return n, err == nil
}

func stepID(v any) (string, bool) {
	if s, ok := v.(string); ok {
		return s, s != ""
	}
	if n, ok := unsignedInteger(v); ok {
		return strconv.FormatUint(n, 10), true
	}
	return "", false
}

func nonnegativeNumber(v any) (float64, bool) {
	var f float64
	switch n := v.(type) {
	case float64:
		f = n
	case json.Number:
		var err error
		f, err = n.Float64()
		if err != nil {
			return 0, false
		}
	case int:
		f = float64(n)
	default:
		return 0, false
	}
	return f, !math.IsNaN(f) && !math.IsInf(f, 0) && f >= 0
}
