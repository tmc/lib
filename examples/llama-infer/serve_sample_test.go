//go:build !tpu

package main

import (
	"encoding/json"
	"reflect"
	"testing"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	cudasample "github.com/tmc/lib/nvidia/x/nn/sample"
)

func TestStepSamplers(t *testing.T) {
	sampled := SamplerConfig{Method: "sample", Temperature: 0.7, TopK: 40, TopP: 0.9, MinP: 0.05, Seed: 11}
	st := func(sampler any, generated int) *continuousbatch.State {
		return &continuousbatch.State{Sampler: sampler, Generated: generated}
	}
	tests := []struct {
		name             string
		decode, finished []*continuousbatch.State
		want             []cudasample.SampleRowParams
	}{
		{name: "empty"},
		{name: "greedy", decode: []*continuousbatch.State{st(nil, 3), st(SamplerConfig{Method: "argmax"}, 1)}, finished: []*continuousbatch.State{st(SamplerConfig{}, 0)}},
		{
			name:     "mixed",
			decode:   []*continuousbatch.State{st(nil, 3), st(sampled, 5)},
			finished: []*continuousbatch.State{st(nil, 0), st(sampled, 0)},
			want: []cudasample.SampleRowParams{
				{},
				{Seed: 11, Step: 5, Temperature: 0.7, TopP: 0.9, MinP: 0.05, TopK: 40},
				{},
				{Seed: 11, Step: 0, Temperature: 0.7, TopP: 0.9, MinP: 0.05, TopK: 40},
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := stepSamplers(tt.decode, tt.finished)
			if !reflect.DeepEqual(got, tt.want) {
				t.Fatalf("got %+v, want %+v", got, tt.want)
			}
		})
	}
}

func TestLayoutSample(t *testing.T) {
	dst := make([]cudasample.SampleRowParams, 4)
	for i := range dst {
		dst[i] = cudasample.SampleRowParams{Temperature: 9} // stale
	}
	if layoutSample(dst, []cudasample.SampleRowParams{{}, {}}) {
		t.Fatal("greedy rows reported sampled")
	}
	if want := make([]cudasample.SampleRowParams, 4); !reflect.DeepEqual(dst, want) {
		t.Fatalf("padding rows kept stale parameters: %+v", dst)
	}
	if !layoutSample(dst, []cudasample.SampleRowParams{{}, {Temperature: 1}}) {
		t.Fatal("sampled row not reported")
	}
}

func TestValidateServeSampler(t *testing.T) {
	tests := []struct {
		name    string
		sampler any
		wantErr bool
	}{
		{name: "nil"},
		{name: "argmax", sampler: SamplerConfig{Method: "argmax"}},
		{name: "sample", sampler: SamplerConfig{Method: "sample", Temperature: 0.7, TopK: 3, TopP: 0.9, MinP: 0.1}},
		{name: "argmax temperature", sampler: SamplerConfig{Method: "argmax", Temperature: 1}, wantErr: true},
		{name: "sample zero temperature", sampler: SamplerConfig{Method: "sample"}, wantErr: true},
		{name: "sample bad top_p", sampler: SamplerConfig{Method: "sample", Temperature: 1, TopP: 2}, wantErr: true},
		{name: "unknown", sampler: SamplerConfig{Method: "beam"}, wantErr: true},
		{name: "type", sampler: 3, wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if err := validateServeSampler(tt.sampler); (err != nil) != tt.wantErr {
				t.Fatalf("validateServeSampler(%#v) = %v, wantErr %v", tt.sampler, err, tt.wantErr)
			}
		})
	}
}

func TestServeRowSamplerClampsTopK(t *testing.T) {
	tests := []struct {
		name string
		topK int
		want int32
	}{
		{"off", 0, 0},
		{"small", 40, 40},
		{"max int32", 1<<31 - 1, 1<<31 - 1},
		{"above int32", 1 << 31, 1<<31 - 1},
		// Truncated to int32 this would be 5: a near-greedy filter in
		// place of no filter at all.
		{"wraps", 1<<32 + 5, 1<<31 - 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := serveRowSampler(SamplerConfig{Method: "sample", Temperature: 1, TopK: tt.topK}, 0).TopK
			if got != tt.want {
				t.Fatalf("serveRowSampler(TopK %d).TopK = %d, want %d", tt.topK, got, tt.want)
			}
		})
	}
}

// TestRequestTopKReachesTheStep follows a top_k too large for int32 from the
// request body to the device parameters.
func TestRequestTopKReachesTheStep(t *testing.T) {
	var req ChatCompletionRequest
	if err := json.Unmarshal([]byte(`{"temperature": 1, "top_k": 4294967301, "seed": 3}`), &req); err != nil {
		t.Fatal(err)
	}
	sampler, err := req.sampler()
	if err != nil {
		t.Fatal(err)
	}
	c, ok := sampler.(SamplerConfig)
	if !ok {
		t.Fatalf("sampler() = %#v, want a SamplerConfig", sampler)
	}
	if got := serveRowSampler(c, 0).TopK; got != 1<<31-1 {
		t.Fatalf("top_k 4294967301 reached the step as %d, want %d", got, 1<<31-1)
	}
}

func TestCheckSampledStep(t *testing.T) {
	sampled := []cudasample.SampleRowParams{{}, {Temperature: 1}}
	tests := []struct {
		name        string
		sample      []cudasample.SampleRowParams
		descriptors bool
		logprobs    string
		wantErr     bool
	}{
		{name: "greedy"},
		{name: "greedy descriptors", descriptors: true},
		{name: "sampled", sample: sampled},
		{name: "sampled descriptors", sample: sampled, descriptors: true, wantErr: true},
		{name: "logprobs", logprobs: "raw"},
		{name: "logprobs descriptors", descriptors: true, logprobs: "raw", wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			old := *serveLogprobMode
			defer func() { *serveLogprobMode = old }()
			*serveLogprobMode = tt.logprobs
			if err := checkSampledStep(tt.sample, tt.descriptors); (err != nil) != tt.wantErr {
				t.Fatalf("checkSampledStep = %v, wantErr %v", err, tt.wantErr)
			}
		})
	}
}
