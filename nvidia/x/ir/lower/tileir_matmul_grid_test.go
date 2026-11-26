package lower

import (
	"errors"
	"testing"
)

func TestTileIRProjectionGridLimit(t *testing.T) {
	// The BF16 projection default uses a 64-column output tile at M=1.
	const maxY = 65535
	g := SkinnyGEMM{Name: "proj", N: 64 * maxY, K: 64, MaxM: 1, Weight: WeightBF16, Out: F32}
	k := PlanKernel{GEMM: &g, M: 1}
	grid, err := k.TileIRGrid()
	if err != nil || grid != [3]int{1, maxY, 1} {
		t.Fatalf("limit grid = %v, %v", grid, err)
	}
	if _, err := LowerTileIR(k); err != nil {
		t.Fatalf("valid limit failed lowering: %v", err)
	}
	g.N += 64
	_, gridErr := k.TileIRGrid()
	_, lowerErr := LowerTileIR(k)
	for _, err := range []error{gridErr, lowerErr} {
		var ue *UnsupportedError
		if !errors.As(err, &ue) || ue.Field != "Matmul.Grid" {
			t.Fatalf("oversized projection grid needs Matmul.Grid refusal, got %v", err)
		}
	}
}

func TestTileIRPersistentGridWorkLimit(t *testing.T) {
	m := Matmul{Name: "persistent", M: 65536, N: 32768, K: 1, BM: 1, BN: 1, BK: 1, PersistentCTA: true}
	_, err := m.Grid()
	var ue *UnsupportedError
	if !errors.As(err, &ue) || ue.Field != "Matmul.Grid" {
		t.Fatalf("overflowing work count needs Matmul.Grid refusal, got %v", err)
	}
}
