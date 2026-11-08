package cudabatch

import (
	"fmt"
	"slices"
	"testing"
)

// mapTokenizer encodes only the texts it holds, so a test states exactly
// where the combined tokenization diverges from the stored one.
type mapTokenizer map[string][]int32

func (m mapTokenizer) Encode(text string) ([]int32, error) {
	toks, ok := m[text]
	if !ok {
		return nil, fmt.Errorf("no tokens for %q", text)
	}
	return toks, nil
}

func (m mapTokenizer) Decode([]int32) (string, error) { return "", nil }

func TestSpliceContinuationRollback(t *testing.T) {
	existing := []int32{1, 2, 3, 4}
	tests := []struct {
		name        string
		combined    []int32
		maxRollback int
		wantReused  []int32
		wantDelta   []int32
	}{
		{
			name:        "no divergence",
			combined:    []int32{1, 2, 3, 4, 5, 6},
			maxRollback: 0,
			wantReused:  []int32{1, 2, 3, 4},
			wantDelta:   []int32{5, 6},
		},
		{
			name:        "divergence equals maxRollback",
			combined:    []int32{1, 2, 3, 9, 6},
			maxRollback: 1,
			wantReused:  []int32{1, 2, 3},
			wantDelta:   []int32{9, 6},
		},
		{
			name:        "divergence of two equals maxRollback",
			combined:    []int32{1, 2, 8, 6},
			maxRollback: 2,
			wantReused:  []int32{1, 2},
			wantDelta:   []int32{8, 6},
		},
		{
			name:        "divergence exceeds maxRollback",
			combined:    []int32{1, 2, 8, 6},
			maxRollback: 1,
			wantReused:  nil,
			wantDelta:   []int32{1, 2, 8, 6},
		},
		{
			name:        "divergence exceeds zero maxRollback",
			combined:    []int32{1, 2, 3, 9, 6},
			maxRollback: 0,
			wantReused:  nil,
			wantDelta:   []int32{1, 2, 3, 9, 6},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tok := mapTokenizer{"oldnew": tt.combined}
			reused, delta, err := SpliceContinuation(tok, existing, "old", "new", tt.maxRollback)
			if err != nil {
				t.Fatalf("SpliceContinuation: %v", err)
			}
			if !slices.Equal(reused, tt.wantReused) || !slices.Equal(delta, tt.wantDelta) {
				t.Errorf("SpliceContinuation(maxRollback=%d) = reused %v, delta %v; want reused %v, delta %v",
					tt.maxRollback, reused, delta, tt.wantReused, tt.wantDelta)
			}
			if got := slices.Concat(reused, delta); !slices.Equal(got, tt.combined) {
				t.Errorf("reused+delta = %v, want combined tokens %v", got, tt.combined)
			}
		})
	}
}

func TestSpliceContinuationNegativeRollback(t *testing.T) {
	tok := mapTokenizer{"oldnew": {1, 2, 3, 4, 5}}
	if _, _, err := SpliceContinuation(tok, []int32{1, 2, 3, 4}, "old", "new", -1); err == nil {
		t.Fatal("SpliceContinuation(maxRollback=-1) succeeded, want error")
	}
}
