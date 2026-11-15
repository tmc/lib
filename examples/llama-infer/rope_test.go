package main

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/ropecheck"
)

func TestRopeInvFreq(t *testing.T) {
	// transformers' rotary_emb.inv_freq for Llama-3.2-1B-Instruct, whose
	// config declares llama3 rope scaling.
	want := []float64{
		1.0, 0.663601279258728, 0.44036662578582764, 0.2922278344631195,
		0.193922758102417, 0.12868738174438477, 0.08539710193872452, 0.05666961893439293,
		0.03760603070259094, 0.02495540864765644, 0.016560440883040428, 0.010989529080688953,
		0.00729266507551074, 0.00483942124992609, 0.0032114461064338684, 0.0012905480107292533,
		0.000429556705057621, 9.708286233944818e-05, 1.9461638657958247e-05, 1.291476746700937e-05,
		8.570255886297673e-06, 5.687232260243036e-06, 3.7740544485131977e-06, 2.504467147446121e-06,
		1.6619674170215148e-06, 1.1028836297555245e-06, 7.318749339901842e-07, 4.856731266045244e-07,
		3.2229328894572973e-07, 2.1387423032592778e-07, 1.4192720243499934e-07, 9.418306490260875e-08,
	}
	cfg := ModelConfig{
		HiddenSize: 2048, NumAttentionHeads: 32, ExplicitHeadDim: 64, RopeTheta: 500000,
		RopeScaling: &RopeScaling{RopeType: "llama3", Factor: 32, LowFreqFactor: 1, HighFreqFactor: 4, OriginalMaxPositionEmbeddings: 8192},
	}
	got, err := cfg.RopeInvFreq()
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(want) {
		t.Fatalf("got %d frequencies, want %d", len(got), len(want))
	}
	for i := range want {
		if math.Abs(float64(got[i])-want[i]) > 1e-6*want[i] {
			t.Errorf("inv_freq[%d] = %g, want %g", i, got[i], want[i])
		}
	}

	cfg.RopeScaling = nil
	plain, err := cfg.RopeInvFreq()
	if err != nil {
		t.Fatal(err)
	}
	if plain[0] != got[0] || plain[len(plain)-1] != 32*got[len(got)-1] {
		t.Errorf("unscaled frequencies %g..%g, want %g..%g", plain[0], plain[len(plain)-1], got[0], 32*got[len(got)-1])
	}

	for _, rs := range []RopeScaling{{RopeType: "yarn"}, {Type: "linear", Factor: 2}} {
		cfg.RopeScaling = &rs
		if _, err := cfg.RopeInvFreq(); err == nil {
			t.Errorf("rope scaling %+v: want error", rs)
		}
	}
}

func TestRoPEAngle(t *testing.T) {
	tests := []struct {
		file    string
		kernels []string
	}{
		{"serve.cu", []string{"ServeRoPEStore"}},
		{"forward.cu", []string{"ApplyRoPE"}},
	}
	for _, tt := range tests {
		t.Run(tt.file, func(t *testing.T) {
			src, err := os.ReadFile(tt.file)
			if err != nil {
				t.Fatal(err)
			}
			ropecheck.Check(t, string(src), tt.kernels...)
		})
	}
}

// LoadModelConfig refuses a rope_scaling that RopeInvFreq cannot compute,
// since every forward path rotates by RopeInvFreq.
func TestLoadModelConfigRefusesUnsupportedRopeScaling(t *testing.T) {
	src, err := os.ReadFile(filepath.Join(modelirFixture, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name    string
		scaling string // replaces rope_scaling; empty keeps the fixture's llama3
		want    string // error substring; empty for success
	}{
		{"llama3", "", ""},
		{"none", `null`, ""},
		{"default", `{"rope_type": "default"}`, ""},
		{"yarn", `{"rope_type": "yarn", "factor": 4, "original_max_position_embeddings": 8192}`, `rope_type "yarn" is unsupported`},
		{"linear", `{"type": "linear", "factor": 2}`, `rope_type "linear" is unsupported`},
		{"llama3 without factor", `{"rope_type": "llama3", "low_freq_factor": 1, "high_freq_factor": 4, "original_max_position_embeddings": 8192}`, "invalid llama3 rope_scaling"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var raw map[string]json.RawMessage
			if err := json.Unmarshal(src, &raw); err != nil {
				t.Fatal(err)
			}
			if tt.scaling != "" {
				raw["rope_scaling"] = json.RawMessage(tt.scaling)
			}
			data, err := json.Marshal(raw)
			if err != nil {
				t.Fatal(err)
			}
			dir := t.TempDir()
			if err := os.WriteFile(filepath.Join(dir, "config.json"), data, 0o644); err != nil {
				t.Fatal(err)
			}
			cfg, err := LoadModelConfig(dir)
			if tt.want == "" {
				if err != nil {
					t.Fatalf("LoadModelConfig: %v", err)
				}
				if _, err := cfg.RopeInvFreq(); err != nil {
					t.Fatalf("loaded config: %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("LoadModelConfig error = %v, want one containing %q", err, tt.want)
			}
		})
	}
}
