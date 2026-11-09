package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/modelfacts"
)

func TestRun(t *testing.T) {
	dir := t.TempDir()
	llama := filepath.Join(dir, "llama.json")
	qwen3 := filepath.Join(dir, "qwen3.json")
	write := func(path, data string) {
		if err := os.WriteFile(path, []byte(data), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write(llama, `{"model_type": "llama", "hidden_act": "silu", "torch_dtype": "bfloat16",
		"hidden_size": 256, "intermediate_size": 512, "num_hidden_layers": 2,
		"num_attention_heads": 4, "num_key_value_heads": 2, "rms_norm_eps": 1e-5,
		"rope_theta": 10000, "vocab_size": 512}`)
	write(qwen3, `{"model_type": "qwen3"}`)

	var out, errBuf bytes.Buffer
	if code := run([]string{llama}, &out, &errBuf); code != 0 {
		t.Fatalf("run(llama) = %d: %s", code, errBuf.String())
	}
	m, err := modelfacts.Decode(&out)
	if err != nil {
		t.Fatalf("output is not a facts record: %v", err)
	}
	if len(m.Layers) != 2 || m.Layers[0].HeadDim != 64 {
		t.Errorf("record has %d layers of head dim %d, want 2 of 64", len(m.Layers), m.Layers[0].HeadDim)
	}

	for _, args := range [][]string{{}, {qwen3}, {filepath.Join(dir, "missing.json")}} {
		out.Reset()
		errBuf.Reset()
		if code := run(args, &out, &errBuf); code == 0 || out.Len() != 0 {
			t.Errorf("run(%q) = %d with %d bytes of output, want a failure and none", args, code, out.Len())
		}
	}
	run([]string{qwen3}, &out, &errBuf)
	if !strings.Contains(errBuf.String(), "QK-norm") {
		t.Errorf("qwen3 refusal %q does not name QK-norm", errBuf.String())
	}
}
