package ckpt

import (
	"slices"
	"strings"
	"testing"
)

func TestSelectShards(t *testing.T) {
	roleRule := func(name, role string) bool {
		isDraft := strings.HasPrefix(name, "mtp.")
		if role == "draft" {
			return isDraft
		}
		return !isDraft
	}

	avail := []string{
		"/ckpt/model-00001-of-00003.safetensors",
		"/ckpt/model-00002-of-00003.safetensors",
		"/ckpt/model-00003-of-00003.safetensors",
	}

	tests := []struct {
		name      string
		indexJSON string
		available []string
		role      string
		want      []string
	}{
		{
			name: "main role keeps pure main and mixed shards",
			indexJSON: `{"weight_map":{
				"model.layers.0.weight":"model-00001-of-00003.safetensors",
				"model.layers.1.weight":"model-00002-of-00003.safetensors",
				"mtp.layers.0.weight":"model-00002-of-00003.safetensors",
				"mtp.layers.1.weight":"model-00003-of-00003.safetensors"
			}}`,
			available: avail,
			role:      "main",
			want: []string{
				"/ckpt/model-00001-of-00003.safetensors",
				"/ckpt/model-00002-of-00003.safetensors",
			},
		},
		{
			name: "draft role keeps mixed and pure draft shards",
			indexJSON: `{"weight_map":{
				"model.layers.0.weight":"model-00001-of-00003.safetensors",
				"model.layers.1.weight":"model-00002-of-00003.safetensors",
				"mtp.layers.0.weight":"model-00002-of-00003.safetensors",
				"mtp.layers.1.weight":"model-00003-of-00003.safetensors"
			}}`,
			available: avail,
			role:      "draft",
			want: []string{
				"/ckpt/model-00002-of-00003.safetensors",
				"/ckpt/model-00003-of-00003.safetensors",
			},
		},
		{
			name:      "malformed json falls back to nil",
			indexJSON: `{not valid json`,
			available: avail,
			role:      "main",
			want:      nil,
		},
		{
			name:      "empty weight_map falls back to nil",
			indexJSON: `{"weight_map":{}}`,
			available: avail,
			role:      "main",
			want:      nil,
		},
		{
			name:      "path traversal shard falls back to nil",
			indexJSON: `{"weight_map":{"model.w":"../model-00001-of-00003.safetensors"}}`,
			available: avail[:1],
			role:      "main",
			want:      nil,
		},
		{
			name:      "subdirectory shard falls back to nil",
			indexJSON: `{"weight_map":{"model.w":"sub/model-00001-of-00003.safetensors"}}`,
			available: avail[:1],
			role:      "main",
			want:      nil,
		},
		{
			name:      "duplicate basenames in available falls back to nil",
			indexJSON: `{"weight_map":{"model.w":"a.safetensors"}}`,
			available: []string{"/d1/a.safetensors", "/d2/a.safetensors"},
			role:      "main",
			want:      nil,
		},
		{
			name:      "unindexed available shard falls back to nil",
			indexJSON: `{"weight_map":{"model.w":"model-00001-of-00003.safetensors"}}`,
			available: avail,
			role:      "main",
			want:      nil,
		},
		{
			name:      "zero selected shards falls back to nil",
			indexJSON: `{"weight_map":{"model.w":"model-00001-of-00003.safetensors"}}`,
			available: avail[:1],
			role:      "draft",
			want:      nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := SelectShards(strings.NewReader(tt.indexJSON), tt.available, tt.role, roleRule)
			if err != nil {
				t.Fatalf("SelectShards returned unexpected error: %v", err)
			}
			if tt.want == nil {
				if got != nil {
					t.Fatalf("SelectShards = %v (non-nil), want nil fallback", got)
				}
				return
			}
			if !slices.Equal(got, tt.want) {
				t.Fatalf("SelectShards = %v, want %v", got, tt.want)
			}
		})
	}

	t.Run("nil rule returns error", func(t *testing.T) {
		if _, err := SelectShards(strings.NewReader(`{}`), avail, "main", nil); err == nil {
			t.Fatal("expected error for nil WeightRule")
		}
	})

	t.Run("rule panic is not swallowed", func(t *testing.T) {
		defer func() {
			if r := recover(); r == nil {
				t.Fatal("expected panic from WeightRule to propagate")
			}
		}()
		_, _ = SelectShards(
			strings.NewReader(`{"weight_map":{"w":"model-00001-of-00003.safetensors"}}`),
			avail[:1],
			"main",
			func(string, string) bool { panic("rule bug") },
		)
	})
}
