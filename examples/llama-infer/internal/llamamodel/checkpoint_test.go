package llamamodel

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// writeSafetensors writes a safetensors file whose header names tensors and
// whose payload is empty; CheckpointQKNorm reads only the header.
func writeSafetensors(t *testing.T, path string, tensors []string) {
	t.Helper()
	header := map[string]any{"__metadata__": map[string]string{"format": "pt"}}
	for _, name := range tensors {
		header[name] = map[string]any{"dtype": "BF16", "shape": []int{0}, "data_offsets": []int{0, 0}}
	}
	data, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	buf := binary.LittleEndian.AppendUint64(nil, uint64(len(data)))
	if err := os.WriteFile(path, append(buf, data...), 0o644); err != nil {
		t.Fatal(err)
	}
}

func layerTensors(layers int, suffixes ...string) []string {
	names := []string{"model.embed_tokens.weight", "model.norm.weight"}
	for i := 0; i < layers; i++ {
		for _, s := range suffixes {
			names = append(names, fmt.Sprintf("model.layers.%d.%s", i, s))
		}
	}
	return names
}

func TestCheckpointQKNorm(t *testing.T) {
	const q, k = "self_attn.q_norm.weight", "self_attn.k_norm.weight"
	tests := []struct {
		name    string
		tensors []string // nil writes no checkpoint
		want    bool
		wantErr string
	}{
		{name: "no checkpoint"},
		{name: "llama", tensors: layerTensors(2, "self_attn.q_proj.weight")},
		{name: "every layer", tensors: layerTensors(2, q, k), want: true},
		{name: "one layer short", tensors: append(layerTensors(1, q, k), "model.layers.1."+q), wantErr: "q_norm in 2 and k_norm in 1 of 2 layers"},
		{name: "extra layer", tensors: layerTensors(3, q, k), wantErr: "of 2 layers"},
		{name: "bias", tensors: append(layerTensors(2, q, k), "model.layers.0.self_attn.k_norm.bias"), wantErr: "with a bias"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			if tt.tensors != nil {
				writeSafetensors(t, filepath.Join(dir, "model.safetensors"), tt.tensors)
			}
			got, err := CheckpointQKNorm(dir, 2)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("CheckpointQKNorm = %v, %v; want error containing %q", got, err, tt.wantErr)
				}
				return
			}
			if err != nil || got != tt.want {
				t.Fatalf("CheckpointQKNorm = %v, %v; want %v", got, err, tt.want)
			}
		})
	}
}

// The index, when present, is the tensor list: a shard it names need not be
// on disk, and a .safetensors file it does not name is not read.
func TestCheckpointQKNormIndex(t *testing.T) {
	dir := t.TempDir()
	weights := map[string]string{}
	for _, name := range layerTensors(2, "self_attn.q_norm.weight", "self_attn.k_norm.weight") {
		weights[name] = "model-00001-of-00002.safetensors"
	}
	data, err := json.Marshal(map[string]any{"weight_map": weights})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), data, 0o644); err != nil {
		t.Fatal(err)
	}
	writeSafetensors(t, filepath.Join(dir, "stray.safetensors"), []string{"model.layers.0.self_attn.q_norm.bias"})
	got, err := CheckpointQKNorm(dir, 2)
	if err != nil || !got {
		t.Fatalf("CheckpointQKNorm = %v, %v; want true", got, err)
	}
}
