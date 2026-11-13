package cudaoccupancy

import "testing"

func TestWaves(t *testing.T) {
	tests := []struct {
		name          string
		blocks, slots int
		ratio         float64
		rounds        int
	}{
		{"partial", 1, 4, 0.25, 1},
		{"exact", 8, 4, 2, 2},
		{"tail", 9, 4, 2.25, 3},
		{"one", 132, 132, 1, 1},
		{"no blocks", 0, 4, 0, 0},
		{"no slots", 4, 0, 0, 0},
		{"negative", -1, 4, 0, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ratio, rounds := Waves(tt.blocks, tt.slots)
			if ratio != tt.ratio || rounds != tt.rounds {
				t.Errorf("Waves(%d, %d) = %v, %d; want %v, %d", tt.blocks, tt.slots, ratio, rounds, tt.ratio, tt.rounds)
			}
		})
	}
}
