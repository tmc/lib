package main

import (
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func mustCheckpointTopology(t *testing.T, dir string) *Topology {
	t.Helper()
	topo, err := LoadCheckpointTopology(dir, "")
	if err != nil {
		t.Fatal(err)
	}
	return topo
}

// denseTopology returns a small dense decoder topology the device
// serving step accepts.
func denseTopology() *Topology {
	t := &Topology{
		HiddenSize:        64,
		IntermediateSize:  128,
		NumLayers:         2,
		NumAttentionHeads: 4,
		NumKeyValueHeads:  2,
		HeadDim:           16,
		VocabSize:         256,
		MaxSeqLen:         128,
		RopeTheta:         500000,
		NormEps:           1e-5,
		DType:             DTypeBF16,
		Activation:        ActSiLU,
	}
	t.PopulateLayers()
	return t
}

func writeTopology(t *testing.T, path string, topo *Topology) {
	t.Helper()
	b, err := json.Marshal(topo)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestLoadCheckpointTopology(t *testing.T) {
	dir := t.TempDir()
	inDir := denseTopology()
	writeTopology(t, filepath.Join(dir, "config.json"), inDir)
	external := denseTopology()
	external.NumLayers = 3
	external.Layers = nil
	external.PopulateLayers()
	extPath := filepath.Join(t.TempDir(), "topology.json")
	writeTopology(t, extPath, external)

	got, err := LoadCheckpointTopology(dir, extPath)
	if err != nil {
		t.Fatal(err)
	}
	if got.NumLayers != 3 {
		t.Errorf("with config path: num_layers = %d, want 3 (the external topology)", got.NumLayers)
	}
	got, err = LoadCheckpointTopology(dir, "")
	if err != nil {
		t.Fatal(err)
	}
	if got.NumLayers != 2 {
		t.Errorf("without config path: num_layers = %d, want 2 (dir/config.json)", got.NumLayers)
	}

	// With an external topology, a broken config.json in the checkpoint is never read.
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte("{broken"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadCheckpointTopology(dir, extPath); err != nil {
		t.Errorf("external topology read the checkpoint's config.json: %v", err)
	}
	if _, err := LoadCheckpointTopology(dir, ""); err == nil {
		t.Error("broken config.json loaded without error")
	}
	if _, err := LoadCheckpointTopology("", ""); err == nil {
		t.Error("no directory and no config path loaded without error")
	}
}

func TestCheckServeStepTopology(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(*Topology)
		field  string // empty means accepted
	}{
		{"dense", func(*Topology) {}, ""},
		{"mxfp8", func(t *Topology) {
			t.DType = DTypeMXFP8
			t.Quant = &QuantSpec{Method: "mxfp8", BlockSize: 32, DataFormat: "e4m3", ScaleFormat: "ue8m0"}
		}, ""},
		{"draft ignored", func(t *Topology) { t.Draft = &DraftSpec{NumDraftTokens: 3} }, ""},
		{"moe", func(t *Topology) { t.MoE = &MoESpec{NumExperts: 4, TopK: 2} }, "moe"},
		{"sliding window", func(t *Topology) { t.SlidingWindow = 64 }, "sliding_window"},
		{"global every n", func(t *Topology) { t.GlobalAttnEveryN = 4 }, "global_attn_every_n"},
		{"sliding layer", func(t *Topology) { t.Layers[1].Attn = AttnSliding }, "layers[1].attn"},
		{"moe layer", func(t *Topology) { t.Layers[0].FFN = FFNMoE }, "layers[0].ffn"},
		{"gelu", func(t *Topology) { t.Activation = ActGELUTanh }, "activation"},
		{"f32", func(t *Topology) { t.DType = DTypeF32 }, "dtype"},
		{"fp8 kv", func(t *Topology) { t.KVDType = DTypeFP8E4M3 }, "kv_dtype"},
		{"bf16 kv under f32 compute", func(t *Topology) { t.ComputeDType, t.KVDType = DTypeF32, DTypeBF16 }, "kv_dtype"},
		{"fp8 dtype", func(t *Topology) { t.DType = DTypeFP8E4M3 }, "dtype"},
		{"fp8 quant", func(t *Topology) { t.Quant = &QuantSpec{Method: "fp8"} }, "quant.method"},
		{"head dim", func(t *Topology) { t.HeadDim = 256 }, "head_dim"},
		{"query group", func(t *Topology) { t.NumAttentionHeads, t.NumKeyValueHeads = 32, 2 }, "num_attention_heads"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			topo := denseTopology()
			tt.mutate(topo)
			err := checkServeStepTopology(topo)
			switch {
			case tt.field == "" && err != nil:
				t.Fatalf("refused: %v", err)
			case tt.field != "" && err == nil:
				t.Fatalf("accepted, want refusal naming %s", tt.field)
			case tt.field != "" && !strings.HasPrefix(err.Error(), tt.field):
				t.Fatalf("error %q does not name %s", err, tt.field)
			}
		})
	}
}

func TestInferCmdUsesExternalTopology(t *testing.T) {
	dir := t.TempDir()
	topo := denseTopology()
	if err := WriteSyntheticCheckpointDir(dir, topo, 2); err != nil {
		t.Fatal(err)
	}
	extPath := filepath.Join(t.TempDir(), "topology.json")
	writeTopology(t, extPath, topo)
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte("{broken"), 0o644); err != nil {
		t.Fatal(err)
	}
	args := []string{"-model", dir, "-spec-k", "0", "-max-tokens", "2", "-json"}
	if err := runInferCmd(args, io.Discard, io.Discard); err == nil {
		t.Fatal("infer without -config read past a broken config.json")
	}
	if err := runInferCmd(append(args, "-config", extPath), io.Discard, io.Discard); err != nil {
		t.Fatalf("infer -config: %v", err)
	}
}

func TestNewCheckpointServeStepRefusesTopology(t *testing.T) {
	topo := denseTopology()
	topo.MoE = &MoESpec{NumExperts: 4, TopK: 2, ExpertInterSize: 64, Score: ScoreSoftmax}
	topo.PopulateLayers()
	_, err := NewCheckpointServeStep(t.TempDir(), topo, 1, 64)
	if err == nil || !strings.Contains(err.Error(), "unsupported topology: moe") {
		t.Fatalf("err = %v, want refusal naming moe", err)
	}
	if _, err := NewCheckpointServeStep(t.TempDir(), nil, 1, 64); err == nil {
		t.Fatal("nil topology accepted")
	}
}

func TestParityVerifiedOnlyAfterCheck(t *testing.T) {
	e := &BatchEngine{serveStep: &CheckpointServeStep{}}
	qual := func() string {
		_, q := e.effectiveModeAndQual()
		return q
	}
	if q := qual(); q == QualNativeVerified {
		t.Fatalf("bound step without a check stamps %s", q)
	}
	e.recordParity(true)
	if q := qual(); q != QualNativeVerified {
		t.Fatalf("after a passed check: qualification %s, want %s", q, QualNativeVerified)
	}
	e.recordParity(false)
	if q := qual(); q == QualNativeVerified {
		t.Fatalf("after a failed check: qualification %s", q)
	}

	host := &BatchEngine{}
	host.recordParity(true)
	if host.parityVerified {
		t.Fatal("recordParity without a device step set parityVerified")
	}
}

func TestDiscoverSafetensorsFilesUsesIndex(t *testing.T) {
	dir := t.TempDir()
	if err := WriteSyntheticCheckpointDir(dir, denseTopology(), 2); err != nil {
		t.Fatal(err)
	}
	// A fused copy beside the shards, as some hub snapshots carry, must
	// never be read when the index exists.
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), []byte("not safetensors"), 0o644); err != nil {
		t.Fatal(err)
	}
	files, err := discoverSafetensorsFiles(dir)
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, f := range files {
		names = append(names, filepath.Base(f))
	}
	want := []string{"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"}
	if !slices.Equal(names, want) {
		t.Fatalf("files = %v, want %v", names, want)
	}
	if _, err := checkpointRawHeaders(dir); err != nil {
		t.Fatalf("headers read past the index: %v", err)
	}

	if err := os.Remove(filepath.Join(dir, "model-00002-of-00002.safetensors")); err != nil {
		t.Fatal(err)
	}
	if _, err := discoverSafetensorsFiles(dir); err == nil {
		t.Fatal("index naming a missing shard: no error")
	}
	if err := os.Remove(filepath.Join(dir, "model.safetensors.index.json")); err != nil {
		t.Fatal(err)
	}
	files, err = discoverSafetensorsFiles(dir)
	if err != nil || len(files) != 2 {
		t.Fatalf("without index: files = %v, %v; want the 2 .safetensors files", files, err)
	}
}
