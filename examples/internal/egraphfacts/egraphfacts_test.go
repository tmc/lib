package egraphfacts

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/frontend"
	"github.com/tmc/lib/nvidia/x/egraph/model"
	"github.com/tmc/lib/nvidia/x/egraph/modelfacts"
)

// testdata is the egraph frontend's reference corpus: pinned configs and
// the facts derived for them by hand from transformers 5.2.0.
const testdata = "../../../nvidia/x/egraph/frontend/testdata"

func readConfig(t *testing.T, name string) map[string]any {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(testdata, "layerref", name+".config.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(data, &cfg); err != nil {
		t.Fatal(err)
	}
	return cfg
}

func readFacts(t *testing.T, name string) *modelfacts.Model {
	t.Helper()
	f, err := os.Open(filepath.Join(testdata, "facts", name+".json"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	m, err := modelfacts.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func fromConfig(t *testing.T, cfg map[string]any) (*modelfacts.Model, error) {
	t.Helper()
	data, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	return FromConfig(data)
}

// TestFromConfigCorpus runs every config in the reference corpus through
// the adapter. Llama-3.2-1B is accepted (TestFromConfigLlama checks its
// record); each other config needs a fact modelir v0.2.16 does not
// resolve, and the refusal must name it.
func TestFromConfigCorpus(t *testing.T) {
	tests := []struct {
		config string
		want   string // "" means accepted
	}{
		{"Llama-3.2-1B-Instruct", ""},
		{"Qwen3-0.6B", "QK-norm"},
		{"Qwen2.5-0.5B", "biases"},
		{"gemma-3-1b-it", "(1 + w) norms"},
		{"granite-synthetic", "multipliers"},
	}
	files, err := filepath.Glob(filepath.Join(testdata, "layerref", "*.config.json"))
	if err != nil {
		t.Fatal(err)
	}
	if len(files) != len(tests) {
		t.Fatalf("corpus has %d configs, test covers %d", len(files), len(tests))
	}
	for _, tt := range tests {
		m, err := fromConfig(t, readConfig(t, tt.config))
		if tt.want == "" {
			if err != nil {
				t.Errorf("%s: FromConfig: %v", tt.config, err)
			}
			continue
		}
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: FromConfig = %v, %v; want a refusal naming %q", tt.config, m != nil, err, tt.want)
		}
	}
}

// TestFromConfigLlama checks the record for the pinned Llama-3.2-1B config
// equals the facts derived for it by hand from transformers, including
// the llama3 RoPE scaling the adapter reads from the raw config. The
// record also lowers and fills an ArchConfig.
func TestFromConfigLlama(t *testing.T) {
	got, err := fromConfig(t, readConfig(t, "Llama-3.2-1B-Instruct"))
	if err != nil {
		t.Fatal(err)
	}
	want := readFacts(t, "Llama-3.2-1B-Instruct")
	if !reflect.DeepEqual(got, want) {
		var g, w bytes.Buffer
		modelfacts.Encode(&g, got)
		modelfacts.Encode(&w, want)
		t.Fatalf("FromConfig record differs from the derived facts:\n got %s\nwant %s", g.String(), w.String())
	}
	for i := range got.Layers {
		if _, err := frontend.ImportLayer(got, i, 1); err != nil {
			t.Fatalf("ImportLayer(%d): %v", i, err)
		}
	}
	if _, err := model.ArchConfigFromFacts(got); err != nil {
		t.Fatal(err)
	}
}

func TestFromConfigRoPEScaling(t *testing.T) {
	tests := []struct {
		name    string
		scaling any
		want    *modelfacts.RoPEScaling
		err     string
	}{
		{"null", nil, nil, ""},
		{"linear", map[string]any{"rope_type": "linear", "factor": 4.0}, &modelfacts.RoPEScaling{Type: "linear", Factor: 4}, ""},
		{"legacy type key", map[string]any{"type": "linear", "factor": 2.0}, &modelfacts.RoPEScaling{Type: "linear", Factor: 2}, ""},
		{"llama3", map[string]any{"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192},
			&modelfacts.RoPEScaling{Type: "llama3", Factor: 8, LowFreqFactor: 1, HighFreqFactor: 4, OriginalMaxPos: 8192}, ""},
		{"yarn", map[string]any{"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}, nil, `type "yarn" is not mapped`},
		{"dynamic", map[string]any{"type": "dynamic", "factor": 2.0}, nil, `type "dynamic" is not mapped`},
		{"no type", map[string]any{"factor": 2.0}, nil, `type "" is not mapped`},
		{"extra key", map[string]any{"rope_type": "linear", "factor": 2.0, "attention_factor": 0.5}, nil, "attention_factor"},
		{"missing key", map[string]any{"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0}, nil, "missing original_max_position_embeddings"},
		{"types differ", map[string]any{"rope_type": "llama3", "type": "linear", "factor": 2.0}, nil, "differ"},
		{"fractional position", map[string]any{"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192.5}, nil, "not a position count"},
		{"not an object", "llama3", nil, "rope_scaling"},
	}
	for _, tt := range tests {
		cfg := readConfig(t, "Llama-3.2-1B-Instruct")
		cfg["rope_scaling"] = tt.scaling
		m, err := fromConfig(t, cfg)
		if tt.err != "" {
			if err == nil || !strings.Contains(err.Error(), tt.err) {
				t.Errorf("%s: FromConfig = %v, want an error containing %q", tt.name, err, tt.err)
			}
			continue
		}
		if err != nil {
			t.Errorf("%s: %v", tt.name, err)
			continue
		}
		for i, l := range m.Layers {
			if !reflect.DeepEqual(l.RoPE.Scaling, tt.want) {
				t.Errorf("%s: layer %d scaling %+v, want %+v", tt.name, i, l.RoPE.Scaling, tt.want)
				break
			}
		}
	}
}

func TestFromConfigRefuses(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(map[string]any)
		want   string
	}{
		{"unknown key", func(c map[string]any) { c["logit_softcap"] = 30.0 }, "logit_softcap"},
		{"attention bias", func(c map[string]any) { c["attention_bias"] = true }, "attention_bias=true"},
		{"mlp bias", func(c map[string]any) { c["mlp_bias"] = true }, "mlp_bias=true"},
		{"activation", func(c map[string]any) { c["hidden_act"] = "gelu" }, "activation"},
		// modelir defaults a missing hidden_act to silu; Gemma 3 spells
		// the key hidden_activation.
		{"no activation", func(c map[string]any) { delete(c, "hidden_act") }, "activation"},
		{"dtype", func(c map[string]any) { c["torch_dtype"] = "float16" }, "float16"},
		{"no dtype", func(c map[string]any) { delete(c, "torch_dtype") }, "dtype"},
		{"model type", func(c map[string]any) { c["model_type"] = "olmo2" }, "no facts mapping"},
		{"no model type", func(c map[string]any) { delete(c, "model_type") }, "model_type"},
		{"mla", func(c map[string]any) { c["model_type"] = "deepseek_v3" }, "latent attention"},
		{"hybrid", func(c map[string]any) { c["model_type"] = "nemotron_h" }, "Mamba"},
	}
	for _, tt := range tests {
		cfg := readConfig(t, "Llama-3.2-1B-Instruct")
		tt.mutate(cfg)
		if _, err := fromConfig(t, cfg); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: FromConfig = %v, want an error containing %q", tt.name, err, tt.want)
		}
	}
	if _, err := FromConfig([]byte("{")); err == nil {
		t.Error("FromConfig accepted malformed JSON")
	}
}
