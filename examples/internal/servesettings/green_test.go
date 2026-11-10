package servesettings

import (
	"strings"
	"testing"
)

func TestParseGreenSplit(t *testing.T) {
	tests := []struct {
		in   string
		want GreenSplit
		bad  bool
	}{
		{in: "", want: GreenSplit{}},
		{in: "off", want: GreenSplit{}},
		{in: "8", want: GreenSplit{SMs: 8}},
		{in: " 12 ", want: GreenSplit{SMs: 12}},
		{in: "256", want: GreenSplit{SMs: 256}},
		{in: "25%", want: GreenSplit{Percent: 25}},
		{in: "12.5%", want: GreenSplit{Percent: 12.5}},
		{in: "0", bad: true},
		{in: "257", bad: true},
		{in: "-8", bad: true},
		{in: "0%", bad: true},
		{in: "100%", bad: true},
		{in: "NaN%", bad: true},
		{in: "eight", bad: true},
		{in: "8 SMs", bad: true},
	}
	for _, tt := range tests {
		got, err := ParseGreenSplit(tt.in)
		if tt.bad {
			if err == nil {
				t.Errorf("ParseGreenSplit(%q) = %+v, want error", tt.in, got)
			}
			continue
		}
		if err != nil || got != tt.want {
			t.Errorf("ParseGreenSplit(%q) = %+v, %v; want %+v", tt.in, got, err, tt.want)
		}
		if got.Off() != (tt.want == GreenSplit{}) {
			t.Errorf("ParseGreenSplit(%q).Off() = %v", tt.in, got.Off())
		}
	}
}

func TestGreenSplitSettings(t *testing.T) {
	tests := []struct {
		name    string
		values  map[string]any
		wantErr string
	}{
		{"default off", nil, ""},
		{"sms", map[string]any{"serve.green_decode_sms": "8"}, ""},
		{"percent ignoring coscheduling", map[string]any{"serve.green_decode_sms": "25%", "serve.green_ignore_coscheduling": true}, ""},
		{"bad value", map[string]any{"serve.green_decode_sms": "all"}, "serve.green_decode_sms"},
		{"coscheduling without split", map[string]any{"serve.green_ignore_coscheduling": true}, "requires serve.green_decode_sms"},
		{"tensor parallel", map[string]any{"serve.green_decode_sms": "8", "serve.tensor_parallel": 2}, "serve.tensor_parallel"},
		{"fp8", map[string]any{"serve.green_decode_sms": "8", "serve.weight_dtype": "fp8"}, "serve.weight_dtype"},
		{"speculation", map[string]any{"serve.green_decode_sms": "8", "serve.spec_ngram": 2}, "serve.spec_ngram"},
		{"descriptors", map[string]any{"serve.green_decode_sms": "8", "serve.descriptors": true}, "serve.descriptors"},
		{"prefix cache", map[string]any{"serve.green_decode_sms": "8", "serve.prefix_cache": true}, "serve.prefix_cache"},
		{"prefix cache without split", map[string]any{"serve.prefix_cache": true}, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := New(Options{Bootstrap: tt.values, Transition: ImmediateTransition})
			switch {
			case tt.wantErr == "" && err != nil:
				t.Fatalf("New: %v", err)
			case tt.wantErr != "" && (err == nil || !strings.Contains(err.Error(), tt.wantErr)):
				t.Fatalf("New = %v, want error containing %q", err, tt.wantErr)
			}
		})
	}
}

// TestGreenSplitRefusesLivePrefixCache checks that a live update cannot turn
// on the prefix cache, which the prefill lane does not share, under a split.
func TestGreenSplitRefusesLivePrefixCache(t *testing.T) {
	m := newManager(t, Options{Bootstrap: map[string]any{"serve.green_decode_sms": "8"}})
	r := m.Apply(t.Context(), Update{Layer: "admin", Version: "a1", Values: map[string]any{"serve.prefix_cache": true}})
	if r.ACK || !strings.Contains(r.Error, "serve.prefix_cache") {
		t.Fatalf("Apply(prefix_cache) = %+v, want refusal", r)
	}
	if m.Snapshot().Prefill.PrefixCache {
		t.Fatal("refused update took effect")
	}
}
