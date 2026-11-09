//go:build !tpu

package main

import (
	"reflect"
	"testing"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/nvidia/x/cudasample"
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
