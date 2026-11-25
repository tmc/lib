package main

import (
	"strings"
	"testing"
)

func TestGPUSamplingErr(t *testing.T) {
	tests := []struct {
		name       string
		temp       float64
		jsonSchema string
		wantErr    string
	}{
		{name: "greedy"},
		{name: "negative temperature is greedy", temp: -1},
		{name: "temperature", temp: 0.7, wantErr: "-temp 0.7"},
		{name: "json schema", jsonSchema: `{"type":"string"}`, wantErr: "-json-schema"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := gpuSamplingErr(tt.temp, tt.jsonSchema)
			if tt.wantErr == "" {
				if err != nil {
					t.Fatal(err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("err = %v, want %q", err, tt.wantErr)
			}
		})
	}
}
