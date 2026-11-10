package cudaotlp

import (
	"bytes"
	"fmt"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/spanschema"
)

func readVLLMFixture(t testing.TB) []Span {
	t.Helper()
	f, err := os.Open("testdata/vllm-llm_request.otlp.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	spans, err := ReadTracesJSON(f)
	if err != nil {
		t.Fatal(err)
	}
	return spans
}

// llamaInferFixture is the shape examples/llama-infer writes for one traced
// request: a root with token events and host phase children.
func llamaInferFixture() []Span {
	const trace, root = "00112233445566778899aabbccddeeff", "0011223344556677"
	ms := uint64(1e6)
	phase := func(name string, a, b uint64) Span {
		return Span{TraceID: trace, SpanID: DeterministicSpanID(trace, root, name), ParentID: root, Name: "llama_infer.request." + name, Start: a, End: b, Attrs: map[string]any{"span_kind": "host"}}
	}
	return []Span{
		{TraceID: trace, SpanID: root, Name: "http.post /v1/chat/completions", Start: 0, End: 100 * ms,
			Attrs: map[string]any{"span_kind": "request", "engine": "llama-infer", "request.id": "r1"},
			Events: []Event{
				{Time: 30 * ms, Name: "llama_infer.sse.token", Attrs: map[string]any{"token_id": 1, "ttft_ms": 30.0}},
				{Time: 60 * ms, Name: "llama_infer.sse.token", Attrs: map[string]any{"token_id": 2, "itl_ms": 30.0}},
				{Time: 90 * ms, Name: "llama_infer.sse.token", Attrs: map[string]any{"token_id": 3, "itl_ms": 30.0}},
			}},
		phase("tokenize", 1*ms, 2*ms),
		phase("queue_wait", 2*ms, 7*ms),
		phase("prefill", 7*ms, 30*ms),
		phase("decode_loop", 30*ms, 90*ms),
		{TraceID: trace, SpanID: "8899aabbccddeeff", ParentID: root, Name: "step", Start: 7 * ms, End: 29 * ms, Attrs: map[string]any{"span_kind": "step"}},
	}
}

func TestMapRequestSpans(t *testing.T) {
	type want map[string]any // absent keys must be absent
	for _, tt := range []struct {
		name   string
		engine string
		spans  func(testing.TB) []Span
		want   []want
	}{
		{"vllm", EngineVLLM, readVLLMFixture, []want{
			{RequestIDKey: "chatcmpl-a", RequestInputTokensKey: uint64(512), RequestOutputTokensKey: uint64(64),
				RequestQueueKey: 40.0, RequestPrefillKey: 120.0, RequestTTFTKey: 180.0, RequestDecodeKey: 1050.0, RequestE2EKey: 1250.0, RequestTTFTOtherKey: 20.0,
				RequestRejectedKey: nil},
			// No generated token: first-token fields are 0.0 defaults.
			{RequestIDKey: "chatcmpl-aborted", RequestOutputTokensKey: uint64(0), RequestQueueKey: 250.0, RequestE2EKey: 300.0,
				RequestPrefillKey: nil, RequestTTFTKey: nil, RequestDecodeKey: nil, RequestTTFTOtherKey: nil,
				RequestRejectedKey: "serve.request.decode_ms=gen_ai.latency.time_in_model_decode;serve.request.prefill_ms=gen_ai.latency.time_in_model_prefill;serve.request.ttft_ms=gen_ai.latency.time_to_first_token"},
			// scheduled_ts unset: queue negative, prefill measured from zero.
			{RequestIDKey: "chatcmpl-unscheduled", RequestTTFTKey: 300.0, RequestDecodeKey: 200.0,
				RequestQueueKey: nil, RequestPrefillKey: nil, RequestTTFTOtherKey: nil,
				RequestRejectedKey: "serve.request.prefill_ms=gen_ai.latency.time_in_model_prefill;serve.request.queue_ms=gen_ai.latency.time_in_queue"},
		}},
		{"llama-infer", EngineLlamaInfer, func(testing.TB) []Span { return llamaInferFixture() }, []want{
			{RequestIDKey: "r1", RequestOutputTokensKey: 3, RequestQueueKey: 5.0, RequestPrefillKey: 23.0, RequestTTFTKey: 30.0,
				RequestDecodeKey: 60.0, RequestE2EKey: 100.0, RequestTTFTOtherKey: 2.0, RequestInputTokensKey: nil},
		}},
		{"llama-infer no queue span", EngineLlamaInfer, func(testing.TB) []Span {
			s := llamaInferFixture()
			return append(s[:2], s[3:]...)
		}, []want{
			{RequestQueueKey: nil, RequestTTFTOtherKey: nil, RequestPrefillKey: 23.0},
		}},
		{"llama-infer phase-only", EngineLlamaInfer, func(testing.TB) []Span {
			s := llamaInferFixture()
			s[0].Events = s[0].Events[:1]
			s[0].Attrs[RequestInputTokensKey] = 12
			s[0].Attrs[RequestOutputTokensKey] = int64(3)
			return s
		}, []want{
			{RequestInputTokensKey: uint64(12), RequestOutputTokensKey: uint64(3), RequestTTFTKey: 30.0, RequestQueueKey: 5.0},
		}},
		{"sglang", EngineSGLang, func(testing.TB) []Span { return sglangFixture() }, []want{
			{RequestIDKey: "r1", RequestTTFTKey: 0.00045, RequestDecodeKey: 6.0, RequestOutputTokensKey: 2, RequestE2EKey: 7.00005,
				RequestQueueKey: nil, RequestPrefillKey: nil, RequestInputTokensKey: nil, "SampleRate": 1},
		}},
		{"sglang sampled tokens", EngineSGLang, func(testing.TB) []Span {
			s := sglangFixture()
			s[1].Events[1].Attrs["SampleRate"] = 10
			return s
		}, []want{
			{RequestTTFTKey: 0.00045, RequestDecodeKey: nil, RequestOutputTokensKey: nil},
		}},
		{"sglang first token unobserved", EngineSGLang, func(testing.TB) []Span {
			s := sglangFixture()
			s[1].Events = s[1].Events[1:]
			return s
		}, []want{
			{RequestTTFTKey: nil, RequestDecodeKey: nil, RequestOutputTokensKey: nil},
		}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			in := tt.spans(t)
			got, err := MapRequestSpans(tt.engine, in)
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != len(tt.want) {
				t.Fatalf("got %d requests, want %d", len(got), len(tt.want))
			}
			for i, w := range tt.want {
				g := got[i]
				if g.Name != "serve.request" || g.Attrs["engine"] != tt.engine || g.Attrs["span_kind"] != SpanKindRequest {
					t.Errorf("request %d identity %s %v", i, g.Name, g.Attrs)
				}
				for k, v := range w {
					have, present := g.Attrs[k]
					if v == nil {
						if present {
							t.Errorf("request %d %s = %v, want absent", i, k, have)
						}
						continue
					}
					if f, ok := v.(float64); ok {
						h, ok := have.(float64)
						if !ok || math.Abs(h-f) > 1e-9 {
							t.Errorf("request %d %s = %v, want %v", i, k, have, v)
						}
						continue
					}
					if have != v {
						t.Errorf("request %d %s = %#v, want %#v", i, k, have, v)
					}
				}
				// Every mapped attribute names its source.
				sources, _ := g.Attrs[RequestSourcesKey].(string)
				for k := range g.Attrs {
					if strings.HasPrefix(k, "serve.request.") && k != RequestSourcesKey && k != RequestRejectedKey || strings.HasPrefix(k, "gen_ai.") {
						if !strings.Contains(sources, k+"=") {
							t.Errorf("request %d %s has no source in %q", i, k, sources)
						}
					}
				}
			}
		})
	}
}

func TestMapRequestSpansKeepsIdentity(t *testing.T) {
	in := readVLLMFixture(t)
	got, err := MapRequestSpans(EngineVLLM, in)
	if err != nil {
		t.Fatal(err)
	}
	for i := range got {
		if got[i].TraceID != in[i].TraceID || got[i].SpanID != in[i].SpanID || got[i].Start != in[i].Start || got[i].End != in[i].End {
			t.Fatalf("request %d identity %+v, source %+v", i, got[i], in[i])
		}
	}
}

func TestMapRequestSpansInvalid(t *testing.T) {
	for _, tt := range []struct {
		name, engine, want string
		spans              []Span
	}{
		{"unknown engine", "tgi", "unknown engine", llamaInferFixture()},
		{"no requests", EngineVLLM, "no vllm request spans", llamaInferFixture()},
		{"vllm string latency", EngineVLLM, "invalid gen_ai.latency.e2e", []Span{{Name: "llm_request", Attrs: map[string]any{vllmE2E: "1s"}}}},
		{"vllm fractional tokens", EngineVLLM, "invalid gen_ai.usage.prompt_tokens", []Span{{Name: "llm_request", Attrs: map[string]any{vllmPromptTokens: 1.5}}}},
		{"llama-infer negative ttft", EngineLlamaInfer, "invalid ttft_ms", func() []Span {
			s := llamaInferFixture()
			s[0].Events[0].Attrs["ttft_ms"] = -1.0
			return s
		}()},
		{"sglang duplicate token", EngineSGLang, "duplicate token_index", func() []Span {
			s := sglangFixture()
			s[1].Events[1].Attrs["token_index"] = 0
			return s
		}()},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_, err := MapRequestSpans(tt.engine, tt.spans)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("err = %v, want %q", err, tt.want)
			}
		})
	}
}

func ExampleMapRequestSpans() {
	var b bytes.Buffer
	_ = WriteTracesJSON(&b, []Span{{TraceID: "00112233445566778899aabbccddeeff", SpanID: "0011223344556677", Name: "llm_request", Start: 1, End: 2,
		Attrs: map[string]any{"gen_ai.latency.time_in_queue": 0.02, "gen_ai.latency.time_to_first_token": 0.15, "gen_ai.usage.completion_tokens": 8}}}, nil)
	spans, _ := ReadTracesJSON(&b)
	reqs, err := MapRequestSpans(EngineVLLM, spans)
	if err != nil {
		fmt.Println(err)
		return
	}
	a := reqs[0].Attrs
	fmt.Println(a[RequestQueueKey], a[RequestTTFTKey], a[RequestPrefillKey])
	fmt.Println(a[RequestSourcesKey])
	// Output:
	// 20 150 <nil>
	// gen_ai.usage.output_tokens=gen_ai.usage.completion_tokens;serve.request.queue_ms=gen_ai.latency.time_in_queue;serve.request.ttft_ms=gen_ai.latency.time_to_first_token
}

// The mapped spans use only registered keys, and their durations encode as
// doubles even when whole.
func TestMapRequestSpansRegistered(t *testing.T) {
	for _, tt := range []struct {
		engine string
		spans  []Span
	}{
		{EngineVLLM, readVLLMFixture(t)},
		{EngineLlamaInfer, llamaInferFixture()},
		{EngineSGLang, sglangFixture()},
	} {
		got, err := MapRequestSpans(tt.engine, tt.spans)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := InspectExport(got); err != nil {
			t.Errorf("%s: %v", tt.engine, err)
		}
		for _, k := range []string{RequestQueueKey, RequestPrefillKey, RequestTTFTKey, RequestDecodeKey, RequestE2EKey, RequestTTFTOtherKey} {
			if !spanschema.IsFloat(k) {
				t.Errorf("%s is not a float key", k)
			}
		}
	}
}

func TestMapLlamaInferInvalidTokenCount(t *testing.T) {
	for _, v := range []any{-1, 1.5, "3"} {
		s := llamaInferFixture()
		s[0].Attrs[RequestOutputTokensKey] = v
		if _, err := MapRequestSpans(EngineLlamaInfer, s); err == nil {
			t.Errorf("output tokens %#v mapped without error", v)
		}
	}
}
