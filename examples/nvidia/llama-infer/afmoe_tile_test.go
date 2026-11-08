package main

import (
	"fmt"
	"math"
	"math/rand/v2"
	"regexp"
	"strconv"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
)

// afmoeTileDefine returns the value of #define name in afmoe_tile.cuh.
func afmoeTileDefine(t *testing.T, name string) int {
	t.Helper()
	m := regexp.MustCompile(`(?m)^#define ` + name + ` (\d+)$`).FindStringSubmatch(afmoeTileCUDA)
	if m == nil {
		t.Fatalf("afmoe_tile.cuh does not define %s", name)
	}
	n, err := strconv.Atoi(m[1])
	if err != nil {
		t.Fatal(err)
	}
	return n
}

func TestAfmoeTileDefines(t *testing.T) {
	if got := afmoeTileDefine(t, "AFMOE_TILE_ROWS"); got != afmoeTileRows {
		t.Errorf("AFMOE_TILE_ROWS = %d, afmoeTileRows = %d", got, afmoeTileRows)
	}
	if got := afmoeTileDefine(t, "AFMOE_TILE_TOKENS"); got != afmoeTileTokens {
		t.Errorf("AFMOE_TILE_TOKENS = %d, afmoeTileTokens = %d", got, afmoeTileTokens)
	}
	if afmoeTileRows%2 != 0 {
		t.Errorf("afmoeTileRows = %d, not whole gate/up pairs", afmoeTileRows)
	}
}

// afmoeScalarDot is a scalar kernel's dot product with b threads: lane l
// sums w[c]*x[c] for c = l, l+b, ... in order, then the block sums the
// lanes with p[i] += p[i+s] for s = b/2, ..., 1. Explicit float32
// conversions keep Go from fusing a multiply and an add.
func afmoeScalarDot(w, x []float32, b int) float32 {
	p := make([]float32, b)
	for l := range p {
		for c := l; c < len(w); c += b {
			p[l] = p[l] + float32(w[c]*x[c])
		}
	}
	for s := b / 2; s > 0; s /= 2 {
		for i := range s {
			p[i] = p[i] + p[i+s]
		}
	}
	return p[0]
}

// afmoeTileModel models afmoe_tile_dot and afmoe_tile_reduce on one block of
// b threads for weight rows w and inputs x, with a scratch of scratch floats.
// It returns result[r*len(x)+t]. Its data movement mirrors the kernel's:
// lane-major scratch passes, afmoe_tile_node, and the warp butterfly with
// its lane-bit half selection and partner exchange.
func afmoeTileModel(w, x [][]float32, b, scratch int) []float32 {
	n := len(w) * len(x)
	acc := make([][]float32, b)
	for l := range acc {
		acc[l] = make([]float32, n)
		for r := range w {
			for t := range x {
				var s float32
				for c := l; c < len(w[r]); c += b {
					s = s + float32(w[r][c]*x[t][c])
				}
				acc[l][r*len(x)+t] = s
			}
		}
	}
	warps := b / 32
	chunk := min(n, scratch/b)
	per := chunk / warps
	var node func(p []float32, i, size int) float32
	node = func(p []float32, i, size int) float32 {
		if size == b {
			return p[i]
		}
		return node(p, i, 2*size) + node(p, i+size, 2*size)
	}
	result := make([]float32, n)
	for c := 0; c < n; c += chunk {
		buf := make([]float32, chunk*b)
		for o := range chunk {
			for l := range b {
				buf[o*b+l] = acc[l][c+o]
			}
		}
		for warp := range warps {
			var u [32][]float32
			for lane := range u {
				u[lane] = make([]float32, per)
				for i := range per {
					u[lane][i] = node(buf[(warp*per+i)*b:], lane, 32)
				}
			}
			m := per
			for s := 16; s > 0; s /= 2 {
				half := max(m/2, 1)
				var next [32][]float32
				for lane := range u {
					next[lane] = make([]float32, half)
					hi := lane&s != 0
					for i := range half {
						keep, send := u[lane][i], u[lane^s][i]
						if m > 1 {
							if hi {
								keep, send = u[lane][i+half], u[lane^s][i+half]
							} else {
								send = u[lane^s][i]
							}
						}
						if hi {
							next[lane][i] = send + keep
						} else {
							next[lane][i] = keep + send
						}
					}
				}
				u, m = next, half
			}
			for lane := range u {
				if lane%(32/per) == 0 {
					result[c+warp*per+lane/(32/per)] = u[lane][0]
				}
			}
		}
	}
	return result
}

// TestAfmoeTileModel checks that the tile reduction's data movement gives
// every (row, input) the scalar dot product's bits. It is a model of the
// CUDA source, not a run of it.
func TestAfmoeTileModel(t *testing.T) {
	scratch := afmoeTileDefine(t, "AFMOE_TILE_SCRATCH")
	rows, tokens := afmoeTileRows, afmoeTileTokens
	r := rand.New(rand.NewPCG(7, 7))
	sequentialDiffers := false
	for _, b := range []int{128, 256} {
		for _, cols := range []int{1, 31, 48, 128, 300, 2048} {
			t.Run(fmt.Sprintf("b%d_cols%d", b, cols), func(t *testing.T) {
				random := func() []float32 {
					v := make([]float32, cols)
					for i := range v {
						// Mixed magnitudes make the sum order visible.
						v[i] = float32(r.NormFloat64() * math.Pow(2, float64(r.IntN(24)-12)))
					}
					return v
				}
				w, x := make([][]float32, rows), make([][]float32, tokens)
				for i := range w {
					w[i] = random()
				}
				for i := range x {
					x[i] = random()
				}
				got := afmoeTileModel(w, x, b, scratch)
				for i := range w {
					for j := range x {
						want := afmoeScalarDot(w[i], x[j], b)
						if g := got[i*tokens+j]; math.Float32bits(g) != math.Float32bits(want) {
							t.Fatalf("row %d input %d: tile %v, scalar %v", i, j, g, want)
						}
						var seq float32
						for c := range w[i] {
							seq = seq + float32(w[i][c]*x[j][c])
						}
						sequentialDiffers = sequentialDiffers || seq != want
					}
				}
			})
		}
	}
	// The inputs must be able to tell summation orders apart.
	if !sequentialDiffers {
		t.Error("no output depends on summation order")
	}
}

// TestAfmoeTokensLaunchGeometry checks that the batched launches cover
// every (token, row) tile and every attention position, without a GPU.
func TestAfmoeTokensLaunchGeometry(t *testing.T) {
	var got cudalaunch.Description
	emit := func(l *cudalaunch.Launcher, _ ...any) error {
		var err error
		got, err = l.Describe()
		return err
	}
	core := &afmoeCoreModule{mod: 1, linearTokens: 2}
	for _, tt := range []struct{ rows, cols, tokens int }{{1, 1, 1}, {9, 300, 8}, {4096, 2048, 128}, {37, 300, 17}} {
		w := afmoeCoreTestWeight(t, 0x100000, tt.rows*tt.cols)
		in := afmoeCoreTestSlice[float32](t, 0x10000000, tt.tokens*tt.cols)
		out := afmoeCoreTestSlice[float32](t, 0x20000000, tt.tokens*tt.rows)
		if err := core.emitLinearTokens(w, in, out, tt.rows, tt.cols, tt.tokens, true, emit); err != nil {
			t.Fatal(err)
		}
		wantGrid := driver.Dim3{X: uint32((tt.tokens + 7) / 8), Y: uint32((tt.rows + 7) / 8), Z: 1}
		if got.Grid != wantGrid || got.Block != (driver.Dim3{X: 256, Y: 1, Z: 1}) {
			t.Errorf("linear tokens %+v: grid %v block %v, want grid %v block 256", tt, got.Grid, got.Block, wantGrid)
		}
	}
	attn := &afmoeAttentionModule{mod: 1, decodeTokens: 3}
	shape := afmoeAttentionShape{4, 2, 2}
	q := afmoeCoreTestSlice[float32](t, 0x10000, 5*8)
	out := afmoeCoreTestSlice[float32](t, 0x20000, 5*8)
	keys := afmoeCoreTestSlice[float32](t, 0x30000, 12*4)
	values := afmoeCoreTestSlice[float32](t, 0x40000, 12*4)
	for _, tt := range []struct{ pos, window, shared int }{{7, 0, (12 + 256) * 4}, {7, 3, (3 + 256) * 4}} {
		if err := attn.emitDecodeTokens(q, keys, values, out, shape, tt.pos, 5, tt.window, emit); err != nil {
			t.Fatal(err)
		}
		if got.Grid != (driver.Dim3{X: 4, Y: 5, Z: 1}) || got.SharedMem != uint32(tt.shared) {
			t.Errorf("attention tokens pos %d window %d: grid %v shared %d, want 4x5 and %d", tt.pos, tt.window, got.Grid, got.SharedMem, tt.shared)
		}
	}
	bad := func(*cudalaunch.Launcher, ...any) error { t.Fatal("invalid launch reached emitter"); return nil }
	if err := attn.emitDecodeTokens(q, keys, values, out, shape, 8, 5, 0, bad); err == nil {
		t.Error("attention tokens past the cache emitted")
	}
	if err := attn.emitDecodeTokens(q, keys, values, q, shape, 7, 5, 0, bad); err == nil {
		t.Error("attention tokens writing its query emitted")
	}
}
