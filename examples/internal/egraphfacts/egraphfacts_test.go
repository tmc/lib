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
// the adapter. None is accepted as it stands: each needs a fact modelir
// v0.3.0 does not resolve, and the refusal must name it.
func TestFromConfigCorpus(t *testing.T) {
	tests := []struct {
		config string
		want   string
	}{
		{"Llama-3.2-1B-Instruct", `rope_scaling={`},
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
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: FromConfig = %v, %v; want a refusal naming %q", tt.config, m != nil, err, tt.want)
		}
	}
}

// TestFromConfigLlama checks the record for the Llama-3.2-1B config with
// rope_scaling removed equals the hand-derived Llama-3.2-1B facts with
// their RoPE scaling removed: every other fact must come through modelir
// unchanged. The record also lowers and compiles.
func TestFromConfigLlama(t *testing.T) {
	cfg := readConfig(t, "Llama-3.2-1B-Instruct")
	delete(cfg, "rope_scaling")
	got, err := fromConfig(t, cfg)
	if err != nil {
		t.Fatal(err)
	}
	want := readFacts(t, "Llama-3.2-1B-Instruct")
	for i := range want.Layers {
		want.Layers[i].RoPE.Scaling = nil
	}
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
		delete(cfg, "rope_scaling")
		tt.mutate(cfg)
		if _, err := fromConfig(t, cfg); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: FromConfig = %v, want an error containing %q", tt.name, err, tt.want)
		}
	}
	if _, err := FromConfig([]byte("{")); err == nil {
		t.Error("FromConfig accepted malformed JSON")
	}
}
