package cudaoptim

import (
	"reflect"
	"testing"
)

func TestSplitChunks(t *testing.T) {
	tests := []struct {
		name string
		ns   []int64
		size int64
		want []chunkEntry
	}{
		{"none", nil, 4, nil},
		{"exact", []int64{8}, 4, []chunkEntry{{tensor: 0, start: 0}, {tensor: 0, start: 4}}},
		{"ragged", []int64{5, 1, 4}, 4, []chunkEntry{
			{tensor: 0, start: 0}, {tensor: 0, start: 4}, {tensor: 1, start: 0}, {tensor: 2, start: 0},
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var entries []tensorEntry
			for _, n := range tt.ns {
				entries = append(entries, tensorEntry{n: n})
			}
			got, err := splitChunks(entries, tt.size)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("splitChunks = %v, want %v", got, tt.want)
			}
		})
	}
}
