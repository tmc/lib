package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	modelfacts "github.com/tmc/lib/nvidia/x/ir/graph"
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

// TestLlamaFactsInEgcompileCorpus checks that the facts egraph-facts writes
// for the pinned Llama-3.2-1B config are the ones in egcompile's digest
// corpus, so egcompile's TestOutputDigests pins the output of this route.
func TestLlamaFactsInEgcompileCorpus(t *testing.T) {
	var facts, errBuf bytes.Buffer
	config := filepath.Join("..", "..", "nvidia", "x", "ir", "lower", "testdata", "layerref", "Llama-3.2-1B-Instruct.config.json")
	if code := run([]string{config}, &facts, &errBuf); code != 0 {
		t.Fatalf("egraph-facts %s = %d: %s", config, code, errBuf.String())
	}
	corpus := filepath.Join("..", "..", "nvidia", "x", "cmd", "eg", "internal", "egcompilecmd", "testdata", "llama-3.2-1b-instruct.facts.json")
	want, err := os.ReadFile(corpus)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(facts.Bytes(), want) {
		t.Errorf("egraph-facts %s differs from %s; copy it there and run egcompile's TestOutputDigests with -update", config, corpus)
	}
}

// TestLlamaThroughEgcompile runs the pinned Llama-3.2-1B config through
// egraph-facts and the facts into egcompile, the route that replaced
// egcompile -config. On 2026-11-09 the CUDA and TVM-FFI output of this
// route was byte-identical to egcompile -config on main 9972bb5e6; since
// then egcompile's TestOutputDigests pins it.
func TestLlamaThroughEgcompile(t *testing.T) {
	if testing.Short() {
		t.Skip("builds egcompile")
	}
	gocmd, err := exec.LookPath("go")
	if err != nil {
		t.Fatalf("go command: %v", err)
	}
	dir := t.TempDir()
	eg := filepath.Join(dir, "eg")
	repoRoot, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	if resolved, err := filepath.EvalSymlinks(repoRoot); err == nil {
		repoRoot = resolved
	}
	cmdDir := filepath.Join(repoRoot, "nvidia", "x", "cmd")
	workFile := filepath.Join(dir, "go.work")
	var work strings.Builder
	work.WriteString("go 1.27.0\n\nuse (\n")
	for _, mod := range []string{"ebpfhost", "egraphcore", "gguf", "nvidia", filepath.Join("nvidia", "x", "cmd")} {
		fmt.Fprintf(&work, "\t%q\n", filepath.Join(repoRoot, mod))
	}
	work.WriteString(")\n\nreplace (\n")
	for _, mod := range []string{"ebpfhost", "egraphcore", "gguf", "nvidia"} {
		fmt.Fprintf(&work, "\tgithub.com/tmc/lib/%s v0.1.0 => %q\n", mod, filepath.Join(repoRoot, mod))
	}
	work.WriteString(")\n")
	if err := os.WriteFile(workFile, []byte(work.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	buildCmd := exec.Command(gocmd, "build", "-C", cmdDir, "-o", eg, "./eg")
	buildCmd.Env = append(os.Environ(), "GOWORK="+workFile)
	if out, err := buildCmd.CombinedOutput(); err != nil {
		t.Fatalf("go build eg: %v\n%s", err, out)
	}

	var facts, errBuf bytes.Buffer
	config := filepath.Join("..", "..", "nvidia", "x", "ir", "lower", "testdata", "layerref", "Llama-3.2-1B-Instruct.config.json")
	if code := run([]string{config}, &facts, &errBuf); code != 0 {
		t.Fatalf("egraph-facts %s = %d: %s", config, code, errBuf.String())
	}
	factsPath := filepath.Join(dir, "facts.json")
	if err := os.WriteFile(factsPath, facts.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}

	out, err := exec.Command(eg, "compile", "-facts", factsPath, "-device", "NVIDIA H200", "-format", "json", "-m", "1,16").Output()
	if err != nil {
		t.Fatalf("egcompile -facts: %v", err)
	}
	var plan struct {
		Config struct {
			Hidden  int `json:"hidden_size"`
			Inter   int `json:"intermediate_size"`
			Layers  int `json:"num_hidden_layers"`
			Heads   int `json:"num_attention_heads"`
			KVHeads int `json:"num_key_value_heads"`
			HeadDim int `json:"head_dim"`
		} `json:"config"`
		Buckets    []int                      `json:"buckets"`
		Layers     map[string]json.RawMessage `json:"layers"`
		CUDASource string                     `json:"cuda_source"`
	}
	if err := json.Unmarshal(out, &plan); err != nil {
		t.Fatalf("egcompile output: %v", err)
	}
	c := plan.Config
	if c.Hidden != 2048 || c.Inter != 8192 || c.Layers != 16 || c.Heads != 32 || c.KVHeads != 8 || c.HeadDim != 64 {
		t.Errorf("egcompile config %+v, want Llama-3.2-1B's", c)
	}
	if len(plan.Layers) != 2 || plan.Layers["1"] == nil || plan.Layers["16"] == nil {
		t.Errorf("egcompile planned buckets %v, want 1 and 16", plan.Buckets)
	}
	if !strings.Contains(plan.CUDASource, "__global__") {
		t.Errorf("egcompile emitted no CUDA kernels")
	}
}
