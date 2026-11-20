package main

import (
	"github.com/tmc/fuzztape"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz"
)

// K3 shape parameters shared by the Route C libFuzzer harness and Go replay
// tests. K3MaxCols=96 covers all ragged boundary cases in DecodeShape for
// tile=32 (1, 31, 32, 33, 61, 65) without clamping.
const (
	K3Tile    = 32
	K3MaxRows = 4
	K3MaxCols = 96
)

var k3Scales = []float32{1.5, -0.5, 2.0, 0.25}

// K1DefaultConfig matches kernelfuzz.EvalK1's default launch geometry so crash
// tapes found by Route C replay identically in Go's kernelfuzz.EvalK1.
var K1DefaultConfig = kernelfuzz.K1Config{
	GridX:    8,
	BlockX:   1,
	PerBlock: 4,
	Eps:      1e-6,
}

// K3Input is the decoded problem instance for k3_ragged_tile.
type K3Input struct {
	Shape kernelfuzz.Shape
	X     []float32
	Scale float32
}

// DecodeK3Tape decodes a raw fuzz input using the same fuzztape + kernelfuzz
// decoders as Route E. An empty or zero tape decodes to Rows=1, Cols=32
// (exact multiple of K3Tile), so the fuzzer must mutate the tape to hit a
// ragged shape.
func DecodeK3Tape(raw []byte) K3Input {
	t := fuzztape.New(raw)
	sh := kernelfuzz.DecodeShape(t, K3MaxRows, K3MaxCols, K3Tile)
	n := sh.Rows * sh.Cols
	x, _ := kernelfuzz.DecodeFloat32s(t, n, sh.Cols, true)
	scale := fuzztape.Pick(t, k3Scales)
	return K3Input{
		Shape: sh,
		X:     x,
		Scale: scale,
	}
}

// CheckK3Output compares float32 output from k3_ragged_tile against the FP64
// reference oracle.
func CheckK3Output(in K3Input, got []float32) error {
	want := kernelfuzz.RefTiledScaleFP64(in.X, float64(in.Scale))
	return kernelfuzz.CompareFP64(got, want, kernelfuzz.Tolerance{Atol: 1e-4, Rtol: 1e-4})
}

// ReplayK3FixedGo runs the fixed k3_ragged_tile semantics in pure Go and checks
// the output against CheckK3Output.
func ReplayK3FixedGo(raw []byte) (K3Input, error) {
	in := DecodeK3Tape(raw)
	n := len(in.X)
	got := make([]float32, n)
	gridX := (n + K3Tile - 1) / K3Tile
	for b := range gridX {
		for th := range K3Tile {
			idx := b*K3Tile + th
			if idx < n {
				got[idx] = in.X[idx] * in.Scale
			}
		}
	}
	return in, CheckK3Output(in, got)
}

// K1InputVector returns the deterministic finite input vector used by both
// kernelfuzz.EvalK1 and Route C's K1 target.
func K1InputVector(cfg kernelfuzz.K1Config) []float32 {
	totalN := cfg.GridX * cfg.PerBlock
	x := make([]float32, totalN)
	for i := range x {
		x[i] = float32((i%7)+1) * 0.5
	}
	return x
}

// CheckK1Output compares float32 output from k1_grid_reset against the FP64
// RMS-norm reference oracle.
func CheckK1Output(cfg kernelfuzz.K1Config, x, got []float32) error {
	want := kernelfuzz.RefRMSNormGridFP64(x, float64(cfg.Eps))
	return kernelfuzz.CompareFP64(got, want, kernelfuzz.Tolerance{Atol: 1e-4, Rtol: 1e-4})
}
