package cudaotlp

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"sort"
	"strings"
)

// Engines whose request traces [MapRequestSpans] understands.
const (
	// EngineLlamaInfer is examples/llama-infer, whose traced requests have a
	// request root span with llama_infer.request.{queue_wait,prefill,
	// decode_loop} children and llama_infer.token events. A phase-only
	// trace has only the first token's event and states the token counts on
	// the root as gen_ai.usage.{input,output}_tokens.
	EngineLlamaInfer = "llama-infer"
	// EngineVLLM is vLLM's --otlp-traces-endpoint export: one llm_request
	// span per finished request carrying gen_ai.latency.* seconds.
	EngineVLLM = "vllm"
	// EngineSGLang is the local SGLang adapter read by [ReadSGLangSpans]:
	// request spans with token events. Upstream SGLang tracing is not mapped.
	EngineSGLang = "sglang"
)

// Attributes of the spans [MapRequestSpans] returns. Durations are
// milliseconds. An attribute is absent when the engine does not expose it.
const (
	RequestIDKey           = "gen_ai.request.id"
	RequestInputTokensKey  = "gen_ai.usage.input_tokens"
	RequestOutputTokensKey = "gen_ai.usage.output_tokens"
	RequestQueueKey        = "serve.request.queue_ms"
	RequestPrefillKey      = "serve.request.prefill_ms"
	RequestTTFTKey         = "serve.request.ttft_ms"
	RequestDecodeKey       = "serve.request.decode_ms"
	RequestE2EKey          = "serve.request.e2e_ms"
	// RequestTTFTOtherKey is the part of TTFT outside queue and prefill:
	// ttft_ms - queue_ms - prefill_ms, set only when all three are. It holds
	// tokenization, IPC and whatever else precedes queueing or follows the
	// first token's sampling. It may be negative when the engine measures
	// the three on different clocks.
	RequestTTFTOtherKey = "serve.request.ttft_other_ms"
	// RequestSourcesKey lists, for each mapped attribute, the engine field
	// it came from, as "attr=source" pairs joined by ";".
	RequestSourcesKey = "serve.request.sources"
	// RequestRejectedKey lists the engine fields that were present but
	// invalid (such as a negative duration from an unset vLLM timestamp)
	// and so were not mapped, in the same form as RequestSourcesKey.
	RequestRejectedKey = "serve.request.rejected"
)

// MapRequestSpans returns one span named "serve.request" for each request
// in an engine's trace, carrying the engine-neutral request attributes
// (RequestIDKey through RequestRejectedKey) plus span_kind "request" and
// engine. Each keeps the trace, span and parent IDs and the start and end
// of the engine's request span, so the result can replace it. A request's
// SampleRate is copied when the engine sets one.
//
// Nothing an engine does not expose is filled in: a missing duration is an
// absent attribute, not zero. The definitions differ by engine in where the
// clock starts (HTTP arrival for llama-infer, engine arrival for vLLM, the
// adapter's request span for SGLang); RequestSourcesKey records each one.
func MapRequestSpans(engine string, spans []Span) ([]Span, error) {
	// mapOne maps a request root given every span keyed by
	// traceID/parentID/name.
	var mapOne func(root Span, children map[string]Span) (requestFields, error)
	var isRoot func(Span) bool
	switch engine {
	case EngineLlamaInfer:
		isRoot = func(s Span) bool {
			return s.Attrs["span_kind"] == SpanKindRequest && s.Attrs["engine"] == EngineLlamaInfer
		}
		mapOne = mapLlamaInferRequest
	case EngineVLLM:
		isRoot = func(s Span) bool { return s.Name == "llm_request" }
		mapOne = mapVLLMRequest
	case EngineSGLang:
		isRoot = func(s Span) bool { return s.Attrs["span_kind"] == SpanKindRequest && s.Attrs["engine"] == EngineSGLang }
		mapOne = mapSGLangRequest
	default:
		return nil, fmt.Errorf("map requests: unknown engine %q", engine)
	}
	children := make(map[string]Span)
	for _, s := range spans {
		if s.ParentID != "" {
			children[s.TraceID+"/"+s.ParentID+"/"+s.Name] = s
		}
	}
	var out []Span
	for _, s := range spans {
		if !isRoot(s) {
			continue
		}
		f, err := mapOne(s, children)
		if err != nil {
			return nil, fmt.Errorf("map %s request span %s: %w", engine, s.SpanID, err)
		}
		f.derive()
		attrs := f.attrs
		attrs["span_kind"] = SpanKindRequest
		attrs["engine"] = engine
		if rate, ok := s.Attrs["SampleRate"]; ok {
			attrs["SampleRate"] = rate
		}
		if len(f.sources) > 0 {
			attrs[RequestSourcesKey] = joinSources(f.sources)
		}
		if len(f.rejected) > 0 {
			attrs[RequestRejectedKey] = joinSources(f.rejected)
		}
		out = append(out, Span{TraceID: s.TraceID, SpanID: s.SpanID, ParentID: s.ParentID, Name: "serve.request", Start: s.Start, End: s.End, Attrs: attrs})
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("map requests: no %s request spans", engine)
	}
	return out, nil
}

// requestFields accumulates one request's mapped attributes and where each
// came from.
type requestFields struct {
	attrs    map[string]any
	sources  map[string]string
	rejected map[string]string
}

func newRequestFields() requestFields {
	return requestFields{attrs: map[string]any{}, sources: map[string]string{}, rejected: map[string]string{}}
}

func (f *requestFields) set(key string, v any, source string) {
	f.attrs[key] = v
	f.sources[key] = source
}

func (f *requestFields) reject(key, source string) {
	delete(f.attrs, key)
	delete(f.sources, key)
	f.rejected[key] = source
}

func (f *requestFields) derive() {
	ttft, ok1 := f.attrs[RequestTTFTKey].(float64)
	queue, ok2 := f.attrs[RequestQueueKey].(float64)
	prefill, ok3 := f.attrs[RequestPrefillKey].(float64)
	if ok1 && ok2 && ok3 {
		f.set(RequestTTFTOtherKey, ttft-queue-prefill, "ttft_ms-queue_ms-prefill_ms")
	}
}

func joinSources(m map[string]string) string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for i, k := range keys {
		keys[i] = k + "=" + m[k]
	}
	return strings.Join(keys, ";")
}

func spanMS(s Span) float64 { return float64(s.End-s.Start) / 1e6 }

// mapLlamaInferRequest maps a llama-infer request root. Its phase spans are
// host wall-clock intervals measured from the HTTP request's arrival.
func mapLlamaInferRequest(root Span, children map[string]Span) (requestFields, error) {
	f := newRequestFields()
	if id, ok := root.Attrs["request.id"].(string); ok && id != "" {
		f.set(RequestIDKey, id, "request.id")
	}
	for _, phase := range []struct{ key, name string }{
		{RequestQueueKey, "llama_infer.request.queue_wait"},
		{RequestPrefillKey, "llama_infer.request.prefill"},
		{RequestDecodeKey, "llama_infer.request.decode_loop"},
	} {
		if c, ok := children[root.TraceID+"/"+root.SpanID+"/"+phase.name]; ok {
			f.set(phase.key, spanMS(c), "span "+phase.name)
		}
	}
	tokens := 0
	for _, e := range root.Events {
		if e.Name != "llama_infer.token" && e.Name != "llama_infer.sse.token" {
			continue
		}
		tokens++
		if v, present := e.Attrs["ttft_ms"]; present {
			ms, ok := number(v)
			if !ok || ms < 0 {
				return f, fmt.Errorf("event %s: invalid ttft_ms %v", e.Name, v)
			}
			f.set(RequestTTFTKey, ms, "event "+e.Name+" ttft_ms")
		}
	}
	f.set(RequestOutputTokensKey, tokens, "count of llama_infer.token and llama_infer.sse.token events")
	for _, key := range []string{RequestInputTokensKey, RequestOutputTokensKey} {
		v, present := root.Attrs[key]
		if !present {
			continue
		}
		n, ok := unsignedInteger(v)
		if !ok {
			return f, fmt.Errorf("invalid %s %v", key, v)
		}
		f.set(key, n, "request span "+key)
	}
	f.set(RequestE2EKey, spanMS(root), "request span duration")
	return f, nil
}

// vLLM's llm_request attributes (vllm/tracing/utils.py SpanAttributes, set in
// vllm/v1/engine/output_processor.py do_tracing). Latencies are seconds;
// queue, prefill and decode are differences of engine-core timestamps that
// default to 0.0 when unset.
const (
	vllmRequestID        = "gen_ai.request.id"
	vllmPromptTokens     = "gen_ai.usage.prompt_tokens"
	vllmCompletionTokens = "gen_ai.usage.completion_tokens"
	vllmQueue            = "gen_ai.latency.time_in_queue"
	vllmPrefill          = "gen_ai.latency.time_in_model_prefill"
	vllmTTFT             = "gen_ai.latency.time_to_first_token"
	vllmDecode           = "gen_ai.latency.time_in_model_decode"
	vllmE2E              = "gen_ai.latency.e2e"
)

func mapVLLMRequest(root Span, _ map[string]Span) (requestFields, error) {
	f := newRequestFields()
	if id, ok := root.Attrs[vllmRequestID].(string); ok && id != "" {
		f.set(RequestIDKey, id, vllmRequestID)
	}
	count := func(key, src string) (uint64, bool, error) {
		v, present := root.Attrs[src]
		if !present {
			return 0, false, nil
		}
		n, ok := unsignedInteger(v)
		if !ok {
			return 0, false, fmt.Errorf("invalid %s %v", src, v)
		}
		f.set(key, n, src)
		return n, true, nil
	}
	if _, _, err := count(RequestInputTokensKey, vllmPromptTokens); err != nil {
		return f, err
	}
	generated, known, err := count(RequestOutputTokensKey, vllmCompletionTokens)
	if err != nil {
		return f, err
	}
	seconds := func(key, src string) error {
		v, present := root.Attrs[src]
		if !present {
			return nil
		}
		s, ok := number(v)
		if !ok {
			return fmt.Errorf("invalid %s %v", src, v)
		}
		if s < 0 {
			f.reject(key, src)
			return nil
		}
		f.set(key, s*1e3, src)
		return nil
	}
	for _, m := range []struct{ key, src string }{
		{RequestQueueKey, vllmQueue},
		{RequestPrefillKey, vllmPrefill},
		{RequestTTFTKey, vllmTTFT},
		{RequestDecodeKey, vllmDecode},
		{RequestE2EKey, vllmE2E},
	} {
		if err := seconds(m.key, m.src); err != nil {
			return f, err
		}
	}
	// Queue and prefill share scheduled_ts: if it was unset, the queue time
	// is negative and the prefill time is first_token_ts minus zero.
	if _, bad := f.rejected[RequestQueueKey]; bad {
		if _, ok := f.attrs[RequestPrefillKey]; ok {
			f.reject(RequestPrefillKey, vllmPrefill)
		}
	}
	// Without a generated token, first_token_ts and first_token_latency
	// keep their 0.0 defaults, so these fields are not measurements.
	if !known || generated == 0 {
		for _, m := range []struct{ key, src string }{{RequestPrefillKey, vllmPrefill}, {RequestTTFTKey, vllmTTFT}, {RequestDecodeKey, vllmDecode}} {
			if _, ok := f.attrs[m.key]; ok {
				f.reject(m.key, m.src)
			}
		}
	}
	return f, nil
}

// mapSGLangRequest maps a request span of the local SGLang adapter. Its
// token events may be sampled: TTFT needs token 0, and decode time and the
// output token count need every token at SampleRate 1.
func mapSGLangRequest(root Span, _ map[string]Span) (requestFields, error) {
	f := newRequestFields()
	if id, ok := root.Attrs["request_id"].(string); ok && id != "" {
		f.set(RequestIDKey, id, "request_id")
	}
	f.set(RequestE2EKey, spanMS(root), "request span duration")
	var times []uint64
	indexes := make(map[uint64]bool)
	complete := true
	for _, e := range root.Events {
		if e.Name != "token" {
			continue
		}
		index, ok := unsignedInteger(e.Attrs["token_index"])
		if !ok || indexes[index] {
			return f, errors.New("invalid or duplicate token_index")
		}
		if e.Time < root.Start {
			return f, errors.New("token before request start")
		}
		indexes[index] = true
		if rate, _ := unsignedInteger(e.Attrs["SampleRate"]); rate != 1 {
			complete = false
		}
		if index == 0 {
			f.set(RequestTTFTKey, float64(e.Time-root.Start)/1e6, "token event token_index=0 time minus request span start")
		}
		times = append(times, e.Time)
	}
	for i := range len(times) {
		if !indexes[uint64(i)] {
			complete = false
		}
	}
	if complete {
		f.set(RequestOutputTokensKey, len(times), "count of token events")
		if len(times) > 0 {
			first, last := times[0], times[0]
			for _, t := range times {
				first, last = min(first, t), max(last, t)
			}
			f.set(RequestDecodeKey, float64(last-first)/1e6, "last minus first token event time")
		}
	}
	return f, nil
}

// number returns a finite numeric attribute value of any sign.
func number(v any) (float64, bool) {
	var f float64
	switch n := v.(type) {
	case float64:
		f = n
	case int:
		f = float64(n)
	case int64:
		f = float64(n)
	case uint64:
		f = float64(n)
	case json.Number:
		var err error
		if f, err = n.Float64(); err != nil {
			return 0, false
		}
	default:
		return 0, false
	}
	return f, !math.IsNaN(f) && !math.IsInf(f, 0)
}
