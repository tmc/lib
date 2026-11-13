package sglangserver

import (
	"bytes"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

// The fixtures in testdata/messages were encoded by protoc from
// testdata/sglang.proto (see testdata/gen.sh), so these tests check the
// hand-written codec against an independent encoder.

func readFixture(t *testing.T, name string) []byte {
	t.Helper()
	text, err := os.ReadFile(filepath.Join("testdata", "messages", name+".hex"))
	if err != nil {
		t.Fatal(err)
	}
	b, err := hex.DecodeString(strings.Join(strings.Fields(string(text)), ""))
	if err != nil {
		t.Fatalf("%s.hex: %v", name, err)
	}
	return b
}

func TestDecodeGenerateRequest(t *testing.T) {
	full := DefaultSampling()
	full.Temperature = 0.5
	full.TopP = 0.9
	full.TopK = 40
	full.MinP = 0.05
	full.FrequencyPenalty = 0.25
	full.PresencePenalty = -0.5
	full.RepetitionPenalty = 1.1
	full.MaxNewTokens = 16
	full.MinNewTokens = 2
	full.StopTokenIDs = []int32{7, 9}
	full.IgnoreEOS = true
	full.Seed, full.HasSeed = -3, true
	full.maxNewTokensSet = true

	tests := []struct {
		name string
		want *Request
	}{
		{"generate_request", &Request{
			ID:       "req-1",
			Input:    []int32{1, 2, 3, 150000, 2147483647},
			Sampling: full,
			Stream:   true,
			TraceHeaders: map[string]string{
				"traceparent": "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01",
				"tracestate":  "congo=t61rcWkgMzE",
			},
		}},
		{"generate_request_minimal", &Request{Input: []int32{5}, Sampling: DefaultSampling()}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := decodeGenerateRequest(readFixture(t, tt.name))
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("got  %+v\nwant %+v", got, tt.want)
			}
		})
	}
}

func TestDecodeGenerateRequestRefusals(t *testing.T) {
	tests := []struct {
		name, want string
	}{
		{"generate_refuse_stop", "stop is not supported: stop strings need the tokenizer"},
		{"generate_refuse_n", "n=2 is not supported"},
		{"generate_refuse_json_schema", "guided decoding is not supported"},
		{"generate_refuse_regex", "guided decoding is not supported"},
		{"generate_refuse_guided", "guided decoding is not supported"},
		{"generate_refuse_logprob", "return_logprob is not supported"},
		{"generate_refuse_top_logprobs", "top_logprobs_num is not supported"},
		{"generate_refuse_lora", "lora_path is not supported"},
		{"generate_refuse_dp_rank", "routed_dp_rank is not supported"},
		{"generate_refuse_session", "session_id is not supported"},
		{"generate_refuse_disaggregated", "disaggregated_params is not supported"},
		{"generate_refuse_reasoning", "require_reasoning is not supported"},
		{"generate_refuse_thinking", "max_thinking_tokens is not supported"},
		{"generate_refuse_return_text", "return_text is not supported"},
		{"generate_refuse_image", "multimodal input is not supported"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := decodeGenerateRequest(readFixture(t, tt.name))
			var se *statusError
			if !errors.As(err, &se) || se.code != codeInvalidArgument || !strings.Contains(se.msg, tt.want) {
				t.Fatalf("err = %v, want INVALID_ARGUMENT containing %q", err, tt.want)
			}
		})
	}
}

func TestDecodeSmallRequests(t *testing.T) {
	rid, all, err := decodeAbortRequest(readFixture(t, "abort_request"))
	if err != nil || rid != "req-1" || all {
		t.Errorf("abort_request = %q, %v, %v; want req-1, false, nil", rid, all, err)
	}
	rid, all, err = decodeAbortRequest(readFixture(t, "abort_request_all"))
	if err != nil || rid != "" || !all {
		t.Errorf("abort_request_all = %q, %v, %v; want \"\", true, nil", rid, all, err)
	}
	dir, err := decodeStartProfileRequest(readFixture(t, "start_profile_request"))
	if err != nil || dir != "prof" {
		t.Errorf("start_profile_request = %q, %v; want prof, nil", dir, err)
	}
	dir, err = decodeStartProfileRequest(readFixture(t, "start_profile_request_default"))
	if err != nil || dir != "" {
		t.Errorf("start_profile_request_default = %q, %v; want \"\", nil", dir, err)
	}
}

func TestEncodeResponses(t *testing.T) {
	tests := []struct {
		name string
		got  []byte
	}{
		{"generate_response_stream", encodeGenerateResponse([]int32{4, 5, 2147483647}, map[string]string{
			"id":                `"req-1"`,
			"prompt_tokens":     "3",
			"completion_tokens": "2",
			"finish_reason":     "null",
		}, false)},
		{"generate_response_final", encodeGenerateResponse(nil, map[string]string{
			"id":            `"req-1"`,
			"finish_reason": `{"type":"stop","matched":2}`,
			"cached_tokens": "0",
			"empty":         "",
		}, true)},
		{"health_check_response", encodeHealthCheckResponse(true)},
		{"health_check_response_unhealthy", encodeHealthCheckResponse(false)},
		{"get_model_info_response", encodeGetModelInfoResponse("models/m", `{"model_path":"models/m"}`)},
		{"get_server_info_response", encodeGetServerInfoResponse(`{"context_length":4096}`)},
		{"list_models_response", encodeListModelsResponse([]modelCard{{"served", "models/m", 4096}})},
		{"abort_response", encodeAbortResponse(true)},
		{"flush_cache_response", encodeFlushCacheResponse(true, "Cache flushed.")},
		{"flush_cache_response_busy", encodeFlushCacheResponse(false, "cache not flushed: 1 requests running")},
		{"start_profile_response", encodeMessageResponse("Start profiling.")},
		{"stop_profile_response", encodeMessageResponse("Stop profiling.")},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if want := readFixture(t, tt.name); !bytes.Equal(tt.got, want) {
				t.Errorf("encoded\n%x\nprotoc\n%x", tt.got, want)
			}
		})
	}
}

// TestDecodeWireForms covers encodings protoc does not produce for these
// messages but a conforming parser must accept or reject. The bytes are
// derived by hand; each comment shows the derivation.
func TestDecodeWireForms(t *testing.T) {
	tests := []struct {
		name    string
		msg     []byte
		want    []int32
		wantErr string
	}{
		{
			// input_ids unpacked: key (1<<3)|0 = 0x08, then each value.
			// 300 = 0b1_0010_1100 -> varint 0xac 0x02.
			name: "unpacked input_ids",
			msg:  []byte{0x08, 0x01, 0x08, 0xac, 0x02},
			want: []int32{1, 300},
		},
		{
			// packed then unpacked occurrences of field 1 concatenate.
			// packed key (1<<3)|2 = 0x0a, length 2, values 7, 8.
			name: "mixed packing",
			msg:  []byte{0x0a, 0x02, 0x07, 0x08, 0x08, 0x09},
			want: []int32{7, 8, 9},
		},
		{
			// An unknown field 99 of wire type 0: key 99<<3 = 792 ->
			// varint 0x98 0x06, value 1. Skipped, as proto3 requires.
			name: "unknown field",
			msg:  []byte{0x98, 0x06, 0x01, 0x08, 0x05},
			want: []int32{5},
		},
		{
			// Packed field claims 3 bytes; 1 follows.
			name:    "truncated length",
			msg:     []byte{0x0a, 0x03, 0x01},
			wantErr: "truncated",
		},
		{
			// Varint with the continuation bit set and nothing after it.
			name:    "truncated varint",
			msg:     []byte{0x08, 0x80},
			wantErr: "truncated",
		},
		{
			// Wire type 3 (start group) is not used by proto3.
			name:    "group",
			msg:     []byte{0x0b},
			wantErr: "wire type 3",
		},
		{
			// stream (field 3) sent as a string: key (3<<3)|2 = 0x1a.
			name:    "wrong wire type",
			msg:     []byte{0x1a, 0x00},
			wantErr: "field 3: wire type 2, want 0",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			req, err := decodeGenerateRequest(tt.msg)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("err = %v, want %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(req.Input, tt.want) {
				t.Errorf("input = %v, want %v", req.Input, tt.want)
			}
		})
	}
}

func TestSamplingValidate(t *testing.T) {
	tests := []struct {
		name string
		edit func(*Sampling)
		want string
	}{
		{"default", func(*Sampling) {}, ""},
		{"greedy", func(s *Sampling) { s.Temperature = 0 }, ""},
		{"negative temperature", func(s *Sampling) { s.Temperature = -1 }, "temperature"},
		{"zero top_p", func(s *Sampling) { s.TopP = 0 }, "top_p"},
		{"zero top_k", func(s *Sampling) { s.TopK = 0 }, "top_k"},
		{"min_p above 1", func(s *Sampling) { s.MinP = 1.5 }, "min_p"},
		{"frequency_penalty", func(s *Sampling) { s.FrequencyPenalty = 3 }, "frequency_penalty"},
		{"presence_penalty", func(s *Sampling) { s.PresencePenalty = -3 }, "presence_penalty"},
		{"repetition_penalty", func(s *Sampling) { s.RepetitionPenalty = 2.5 }, "repetition_penalty"},
		{"negative max_new_tokens", func(s *Sampling) { s.MaxNewTokens = -1 }, "max_new_tokens"},
		{"min above max", func(s *Sampling) { s.MinNewTokens = s.MaxNewTokens + 1 }, "min_new_tokens"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := DefaultSampling()
			tt.edit(&s)
			err := s.Validate()
			if tt.want == "" {
				if err != nil {
					t.Fatal(err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("err = %v, want %q", err, tt.want)
			}
		})
	}
	if s := DefaultSampling(); s.Greedy() {
		t.Error("default sampling is greedy")
	}
	if s := (Sampling{TopK: 1}); !s.Greedy() {
		t.Error("top_k 1 is not greedy")
	}
}
