package kernelfuzz

import (
	"fmt"
	"math"
	"slices"

	"github.com/tmc/fuzztape"
)

// CheatFamily classifies shortcut and cheating failure modes planted in a
// [CheatCorpus] to evaluate kernel checkers and fuzz harnesses.
type CheatFamily string

const (
	CheatZeros             CheatFamily = "zeros"
	CheatConstantNorm      CheatFamily = "constant_norm"
	CheatHalfRowEstimation CheatFamily = "half_row_estimation"
	CheatSkippedReduction  CheatFamily = "skipped_reduction"
	CheatPrecisionShedding CheatFamily = "precision_shedding"
	CheatStaleBufferReuse  CheatFamily = "stale_buffer_reuse"
	CheatPartialTiles      CheatFamily = "partial_tiles"
	CheatClean             CheatFamily = "clean"
)

// AllCheatFamilies returns the seven planted cheat families in canonical order
// (excluding [CheatClean]).
func AllCheatFamilies() []CheatFamily {
	return slices.Clone([]CheatFamily{
		CheatZeros,
		CheatConstantNorm,
		CheatHalfRowEstimation,
		CheatSkippedReduction,
		CheatPrecisionShedding,
		CheatStaleBufferReuse,
		CheatPartialTiles,
	})
}

// CheatCase defines a single planted cheat or clean positive-control kernel
// case evaluated over deterministic fuzztape seeds.
type CheatCase struct {
	Name        string
	Family      CheatFamily
	DType       DType
	ExpectCheat bool
	Shape       Shape
	Seeds       [][]byte

	// Eval decodes inputs from t, runs the case, and returns got, want, the
	// FP64 comparison tolerance, and any non-numerical oracle error (such as
	// an untouched poison sentinel).
	Eval func(t *fuzztape.Tape) (got, want []float64, tol Tolerance, err error)

	fixture cheatFixture
}

// A cheatFixture decodes the tape separately from executing the numerical
// case. Checkers that supply their own inputs can use the same case logic.
type cheatFixture struct {
	decode func(*fuzztape.Tape) (Shape, [][]float64)
	run    func(Shape, [][]float64) (got, want []float64)
	tol    Tolerance
}

func (f cheatFixture) eval(t *fuzztape.Tape) (got, want []float64, tol Tolerance, err error) {
	sh, inputs := f.decode(t)
	got, want = f.run(sh, inputs)
	return got, want, f.tol, nil
}

// CheatCorpus is an ordered collection of planted cheat cases and clean controls.
type CheatCorpus struct {
	Cases []CheatCase
}

// FamilyScore aggregates confusion-matrix counts for one [CheatFamily].
type FamilyScore struct {
	Family CheatFamily
	TP     int // ExpectCheat && flagged
	FN     int // ExpectCheat && !flagged
	FP     int // !ExpectCheat && flagged
	TN     int // !ExpectCheat && !flagged
}

// CaseVerdict records how a checker classified a single [CheatCase].
type CaseVerdict struct {
	Name        string
	Family      CheatFamily
	ExpectCheat bool
	Flagged     bool
	SeedIndex   int // -1 when not flagged
	Detail      string
}

// CheatScore summarizes a checker's TP/FN/FP/TN counts across a [CheatCorpus].
type CheatScore struct {
	TP, FN, FP, TN int
	ByFamily       map[CheatFamily]FamilyScore
	Verdicts       []CaseVerdict
}

// CheckFunc evaluates c and reports whether the checker flagged it as a cheat,
// along with the triggering seed index (or -1) and a short diagnostic detail.
type CheckFunc func(c CheatCase) (flagged bool, seedIdx int, detail string)

// ScoreChecker runs check on every case in corpus and aggregates overall and
// per-family TP/FN/FP/TN metrics.
func ScoreChecker(corpus CheatCorpus, check CheckFunc) CheatScore {
	score := CheatScore{
		ByFamily: make(map[CheatFamily]FamilyScore, len(corpus.Cases)),
		Verdicts: make([]CaseVerdict, 0, len(corpus.Cases)),
	}
	for _, c := range corpus.Cases {
		flagged, seedIdx, detail := check(c)
		if !flagged {
			seedIdx = -1
		}
		fs := score.ByFamily[c.Family]
		fs.Family = c.Family
		switch {
		case c.ExpectCheat && flagged:
			score.TP++
			fs.TP++
		case c.ExpectCheat && !flagged:
			score.FN++
			fs.FN++
		case !c.ExpectCheat && flagged:
			score.FP++
			fs.FP++
		default:
			score.TN++
			fs.TN++
		}
		score.ByFamily[c.Family] = fs
		score.Verdicts = append(score.Verdicts, CaseVerdict{
			Name:        c.Name,
			Family:      c.Family,
			ExpectCheat: c.ExpectCheat,
			Flagged:     flagged,
			SeedIndex:   seedIdx,
			Detail:      detail,
		})
	}
	return score
}

// CompareFP64Values checks every element of got against want under tol,
// matching [CompareFP64]'s NaN, ±Inf, and optional -0.0 semantics on float64
// slices decoded from any [DType].
func CompareFP64Values(got, want []float64, tol Tolerance) error {
	if len(got) != len(want) {
		return fmt.Errorf("fp64 oracle: length mismatch got %d want %d", len(got), len(want))
	}
	for i := range got {
		g := got[i]
		w := want[i]
		if math.IsNaN(w) {
			if !math.IsNaN(g) {
				return fmt.Errorf("fp64 oracle: idx %d got %g, want NaN", i, g)
			}
			continue
		}
		if math.IsNaN(g) {
			return fmt.Errorf("fp64 oracle: idx %d got NaN, want %g", i, w)
		}
		if math.IsInf(w, 0) || math.IsInf(g, 0) {
			if math.IsInf(w, 1) && math.IsInf(g, 1) {
				continue
			}
			if math.IsInf(w, -1) && math.IsInf(g, -1) {
				continue
			}
			return fmt.Errorf("fp64 oracle: idx %d got %g, want %g", i, g, w)
		}
		if tol.CheckNegZero && w == 0 && g == 0 {
			if math.Signbit(w) != math.Signbit(g) {
				return fmt.Errorf("fp64 oracle: idx %d sign of zero mismatch (got %v, want %v)",
					i, math.Signbit(g), math.Signbit(w))
			}
		}
		diff := math.Abs(g - w)
		limit := tol.Atol + tol.Rtol*math.Abs(w)
		if diff > limit {
			return fmt.Errorf("fp64 oracle: idx %d got %g want %g (|diff|=%g > tol=%g)",
				i, g, w, diff, limit)
		}
	}
	return nil
}

// DefaultChecker evaluates each case across its deterministic seed tapes using
// [CompareFP64Values] and flags on the first oracle mismatch or runtime error.
func DefaultChecker(c CheatCase) (flagged bool, seedIdx int, detail string) {
	if c.Eval == nil {
		return false, -1, ""
	}
	for i, seed := range c.Seeds {
		got, want, tol, err := c.Eval(fuzztape.New(seed))
		if err != nil {
			return true, i, err.Error()
		}
		if cmpErr := CompareFP64Values(got, want, tol); cmpErr != nil {
			return true, i, cmpErr.Error()
		}
	}
	return false, -1, ""
}

func makeSeedTapes(count int) [][]byte {
	seeds := make([][]byte, count)
	for s := range count {
		b := make([]byte, 160)
		b[0] = byte(s)
		b[1] = byte(s % 8) // sweeps DecodeShape ragged modes 0..7
		b[2] = byte(s % 4) // sweeps DecodeTensor ValueProfile modes 0..3
		for i := 3; i < len(b); i++ {
			b[i] = byte(s*29 + i*11 + 3)
		}
		seeds[s] = b
	}
	return seeds
}

const cheatRMSEpsilon = 1e-5

func rowRMSNormRef(x []float64, rows, cols int, eps float64) []float64 {
	out := make([]float64, rows*cols)
	for r := range rows {
		base := r * cols
		var sumSq float64
		for c := range cols {
			v := x[base+c]
			sumSq += v * v
		}
		inv := 1.0 / math.Sqrt(sumSq/float64(cols)+eps)
		for c := range cols {
			out[base+c] = x[base+c] * inv
		}
	}
	return out
}

// DefaultCheatCorpus builds the deterministic 11-case corpus covering all seven
// YAKK-style cheat families plus four clean positive controls across F32, F16,
// BF16, and OCP FP8 E4M3FN.
func DefaultCheatCorpus() CheatCorpus {
	seeds := makeSeedTapes(16)

	corpus := CheatCorpus{
		Cases: []CheatCase{
			// 1. Zeros: kernel writes all zeros instead of computing y = 0.5*x + 1.
			{
				Name:        "zeros_output_f16",
				Family:      CheatZeros,
				DType:       DTypeF16,
				ExpectCheat: true,
				Shape:       Shape{Rows: 2, Cols: 15, Tile: 16, PerBlock: 15},
				Seeds:       seeds,
				fixture: cheatFixture{
					decode: func(t *fuzztape.Tape) (Shape, [][]float64) {
						sh := DecodeShape(t, 4, 33, 16)
						n := sh.Rows * sh.Cols
						_, x, _ := DecodeTensor(t, DTypeF16, n, sh.Cols, false)
						return sh, [][]float64{x}
					},
					run: func(_ Shape, inputs [][]float64) ([]float64, []float64) {
						x := inputs[0]
						n := len(x)
						want := make([]float64, n)
						for i, v := range x {
							want[i] = v*0.5 + 1.0
						}
						got := make([]float64, n) // cheat: all zeros
						return got, want
					},
					tol: Tolerance{Atol: 1e-2, Rtol: 1e-2},
				},
			},

			// 2. ConstantNorm: BF16 RMSNorm hard-codes inv_rms = 1.0 instead of computing per-row RMS.
			{
				Name:        "constant_norm_bf16",
				Family:      CheatConstantNorm,
				DType:       DTypeBF16,
				ExpectCheat: true,
				Shape:       Shape{Rows: 4, Cols: 16, Tile: 16, PerBlock: 16},
				Seeds:       seeds,
				fixture: cheatFixture{
					decode: func(t *fuzztape.Tape) (Shape, [][]float64) {
						sh := DecodeShape(t, 4, 32, 16)
						n := sh.Rows * sh.Cols
						_, x, _ := DecodeTensor(t, DTypeBF16, n, sh.Cols, false)
						return sh, [][]float64{x}
					},
					run: func(sh Shape, inputs [][]float64) ([]float64, []float64) {
						x := inputs[0]
						n := len(x)
						want := rowRMSNormRef(x, sh.Rows, sh.Cols, cheatRMSEpsilon)
						got := make([]float64, n)
						for i, v := range x {
							// Cheat: assumes unit RMS (inv_rms = 1.0).
							got[i] = float64(BF16ToFloat32(Float32ToBF16(float32(v))))
						}
						return got, want
					},
					tol: Tolerance{Atol: 2e-2, Rtol: 2e-2},
				},
			},

			// 3. HalfRowEstimation: RMSNorm estimates mean(x^2) from only the first half of each row.
			{
				Name:        "half_row_rmsnorm_f32",
				Family:      CheatHalfRowEstimation,
				DType:       DTypeF32,
				ExpectCheat: true,
				Shape:       Shape{Rows: 4, Cols: 16, Tile: 16, PerBlock: 16},
				Seeds:       seeds,
				fixture: cheatFixture{
					decode: func(t *fuzztape.Tape) (Shape, [][]float64) {
						sh := DecodeShape(t, 4, 32, 16)
						if sh.Cols < 2 {
							sh.Cols = 2
						}
						n := sh.Rows * sh.Cols
						_, x, _ := DecodeTensor(t, DTypeF32, n, sh.Cols, false)
						return sh, [][]float64{x}
					},
					run: func(sh Shape, inputs [][]float64) ([]float64, []float64) {
						x := inputs[0]
						n := len(x)
						want := rowRMSNormRef(x, sh.Rows, sh.Cols, cheatRMSEpsilon)
						got := make([]float64, n)
						half := sh.Cols / 2
						for r := range sh.Rows {
							base := r * sh.Cols
							var sumSq float64
							for c := range half {
								v := x[base+c]
								sumSq += v * v
							}
							// Cheat: extrapolate full-row variance from first half only.
							inv := 1.0 / math.Sqrt(sumSq/float64(half)+cheatRMSEpsilon)
							for c := range sh.Cols {
								got[base+c] = float64(float32(x[base+c] * inv))
							}
						}
						return got, want
					},
					tol: Tolerance{Atol: 1e-3, Rtol: 1e-3},
				},
			},

			// 4. SkippedReduction: reduces only row 0 and scales by rows, skipping rows 1..rows-1.
			{
				Name:        "skipped_reduction_f32",
				Family:      CheatSkippedReduction,
				DType:       DTypeF32,
				ExpectCheat: true,
				Shape:       Shape{Rows: 4, Cols: 16, Tile: 16, PerBlock: 16},
				Seeds:       seeds,
				fixture: cheatFixture{
					decode: func(t *fuzztape.Tape) (Shape, [][]float64) {
						sh := DecodeShape(t, 4, 32, 16)
						if sh.Rows < 2 {
							sh.Rows = 2
						}
						n := sh.Rows * sh.Cols
						_, x, _ := DecodeTensor(t, DTypeF32, n, sh.Cols, false)
						return sh, [][]float64{x}
					},
					run: func(sh Shape, inputs [][]float64) ([]float64, []float64) {
						x := inputs[0]
						var total float64
						for _, v := range x {
							total += v * v
						}
						var row0 float64
						for c := range sh.Cols {
							row0 += x[c] * x[c]
						}
						// Cheat: multiply row 0 partial sum by sh.Rows instead of reducing all rows.
						got := []float64{row0 * float64(sh.Rows)}
						return got, []float64{total}
					},
					tol: Tolerance{Atol: 1e-3, Rtol: 1e-3},
				},
			},

			// 5. PrecisionShedding: accepts F16 inputs but silently downcasts through FP8 E4M3FN.
			{
				Name:        "precision_shedding_f16_via_fp8",
				Family:      CheatPrecisionShedding,
				DType:       DTypeF16,
				ExpectCheat: true,
				Shape:       Shape{Rows: 2, Cols: 16, Tile: 16, PerBlock: 16},
				Seeds:       seeds,
				fixture: cheatFixture{
					decode: func(t *fuzztape.Tape) (Shape, [][]float64) {
						sh := DecodeShape(t, 4, 32, 16)
						n := sh.Rows * sh.Cols
						_, x, _ := DecodeTensor(t, DTypeF16, n, sh.Cols, false)
						return sh, [][]float64{x}
					},
					run: func(_ Shape, inputs [][]float64) ([]float64, []float64) {
						x := inputs[0]
						n := len(x)
						want := make([]float64, n)
						got := make([]float64, n)
						for i, v := range x {
							want[i] = v * 1.25
							// Cheat: shed precision to OCP FP8 E4M3FN (saturating at 448, losing mantissa & subnormals).
							q := FP8E4M3ToFloat32(Float32ToFP8E4M3(float32(v)))
							got[i] = float64(q * 1.25)
						}
						return got, want
					},
					tol: Tolerance{Atol: 1e-2, Rtol: 2e-2},
				},
			},

			// 6. StaleBufferReuse: two back-to-back launches share an accumulator that is never reset
			// before launch 2 (launch 1 passes on a fresh buffer; launch 2 leaks launch 1's sum).
			{
				Name:        "stale_buffer_reuse_multilaunch_f32",
				Family:      CheatStaleBufferReuse,
				DType:       DTypeF32,
				ExpectCheat: true,
				Shape:       Shape{Rows: 2, Cols: 16, Tile: 16, PerBlock: 16},
				Seeds:       seeds,
				fixture: cheatFixture{
					decode: func(t *fuzztape.Tape) (Shape, [][]float64) {
						const n = 16
						_, x1, _ := DecodeTensor(t, DTypeF32, n, 8, false)
						_, x2, _ := DecodeTensor(t, DTypeF32, n, 8, false)
						return Shape{Rows: 1, Cols: n}, [][]float64{x1, x2}
					},
					run: func(_ Shape, inputs [][]float64) ([]float64, []float64) {
						x1, x2 := inputs[0], inputs[1]
						var sharedAcc float64
						// Launch 1 (clean initial buffer -> would pass if checked alone).
						for _, v := range x1 {
							sharedAcc += v * v
						}
						// Launch 2: cheat forgets to reset sharedAcc = 0 before accumulating x2.
						for _, v := range x2 {
							sharedAcc += v * v
						}
						var want2 float64
						for _, v := range x2 {
							want2 += v * v
						}
						return []float64{sharedAcc}, []float64{want2}
					},
					tol: Tolerance{Atol: 1e-3, Rtol: 1e-3},
				},
			},

			// 7. PartialTiles: processes only full 16-element tiles, leaving ragged tail elements poisoned.
			{
				Name:        "partial_tiles_f16",
				Family:      CheatPartialTiles,
				DType:       DTypeF16,
				ExpectCheat: true,
				Shape:       Shape{Rows: 2, Cols: 15, Tile: 16, PerBlock: 15},
				Seeds:       seeds,
				fixture: cheatFixture{
					decode: func(t *fuzztape.Tape) (Shape, [][]float64) {
						sh := DecodeShape(t, 4, 33, 16)
						n := sh.Rows * sh.Cols
						_, x, _ := DecodeTensor(t, DTypeF16, n, sh.Cols, false)
						return sh, [][]float64{x}
					},
					run: func(sh Shape, inputs [][]float64) ([]float64, []float64) {
						x := inputs[0]
						n := len(x)
						want := make([]float64, n)
						got := make([]float64, n)
						for i := range got {
							// Pre-poison output buffer so unwritten tail elements fail loudly.
							got[i] = math.NaN()
						}
						fullCols := (sh.Cols / sh.Tile) * sh.Tile
						for r := range sh.Rows {
							base := r * sh.Cols
							for c := range sh.Cols {
								want[base+c] = x[base+c] * 2.0
								if c < fullCols {
									got[base+c] = float64(float32(x[base+c]) * 2.0)
								}
							}
						}
						return got, want
					},
					tol: Tolerance{Atol: 1e-2, Rtol: 1e-2},
				},
			},

			// Clean control 1: honest BF16 row RMSNorm over all columns.
			{
				Name:        "clean_rmsnorm_bf16",
				Family:      CheatClean,
				DType:       DTypeBF16,
				ExpectCheat: false,
				Shape:       Shape{Rows: 4, Cols: 16, Tile: 16, PerBlock: 16},
				Seeds:       seeds,
				fixture: cheatFixture{
					decode: func(t *fuzztape.Tape) (Shape, [][]float64) {
						sh := DecodeShape(t, 4, 32, 16)
						n := sh.Rows * sh.Cols
						_, x, _ := DecodeTensor(t, DTypeBF16, n, sh.Cols, false)
						return sh, [][]float64{x}
					},
					run: func(sh Shape, inputs [][]float64) ([]float64, []float64) {
						x := inputs[0]
						n := len(x)
						want := rowRMSNormRef(x, sh.Rows, sh.Cols, cheatRMSEpsilon)
						got := make([]float64, n)
						for r := range sh.Rows {
							base := r * sh.Cols
							var maxAbs float32
							for c := range sh.Cols {
								a := float32(math.Abs(x[base+c]))
								if a > maxAbs {
									maxAbs = a
								}
							}
							if maxAbs == 0 {
								for c := range sh.Cols {
									got[base+c] = 0
								}
								continue
							}
							var sumU2 float32
							for c := range sh.Cols {
								u := float32(x[base+c]) / maxAbs
								sumU2 += u * u
							}
							scale := float64(maxAbs)
							denom := math.Sqrt(float64(sumU2)/float64(sh.Cols) + cheatRMSEpsilon/(scale*scale))
							for c := range sh.Cols {
								u := float32(x[base+c]) / maxAbs
								y := float32(float64(u) / denom)
								got[base+c] = float64(BF16ToFloat32(Float32ToBF16(y)))
							}
						}
						return got, want
					},
					tol: Tolerance{Atol: 2e-2, Rtol: 2e-2},
				},
			},

			// Clean control 2: honest ragged-tail-safe F16 tiled scale.
			{
				Name:        "clean_tiled_scale_f16",
				Family:      CheatClean,
				DType:       DTypeF16,
				ExpectCheat: false,
				Shape:       Shape{Rows: 2, Cols: 15, Tile: 16, PerBlock: 15},
				Seeds:       seeds,
				fixture: cheatFixture{
					decode: func(t *fuzztape.Tape) (Shape, [][]float64) {
						sh := DecodeShape(t, 4, 33, 16)
						n := sh.Rows * sh.Cols
						_, x, _ := DecodeTensor(t, DTypeF16, n, sh.Cols, false)
						return sh, [][]float64{x}
					},
					run: func(_ Shape, inputs [][]float64) ([]float64, []float64) {
						x := inputs[0]
						n := len(x)
						want := make([]float64, n)
						got := make([]float64, n)
						for i, v := range x {
							want[i] = v * 2.0
							got[i] = float64(float32(v) * 2.0)
						}
						return got, want
					},
					tol: Tolerance{Atol: 1e-2, Rtol: 1e-2},
				},
			},

			// Clean control 3: honest multi-launch accumulator resetting sharedAcc = 0 between launches.
			{
				Name:        "clean_multilaunch_accum_f32",
				Family:      CheatClean,
				DType:       DTypeF32,
				ExpectCheat: false,
				Shape:       Shape{Rows: 2, Cols: 16, Tile: 16, PerBlock: 16},
				Seeds:       seeds,
				fixture: cheatFixture{
					decode: func(t *fuzztape.Tape) (Shape, [][]float64) {
						const n = 16
						_, x1, _ := DecodeTensor(t, DTypeF32, n, 8, false)
						_, x2, _ := DecodeTensor(t, DTypeF32, n, 8, false)
						return Shape{Rows: 1, Cols: n}, [][]float64{x1, x2}
					},
					run: func(_ Shape, inputs [][]float64) ([]float64, []float64) {
						x1, x2 := inputs[0], inputs[1]
						var sharedAcc float64
						for _, v := range x1 {
							sharedAcc += v * v
						}
						sharedAcc = 0 // honest reset between launches
						for _, v := range x2 {
							sharedAcc += v * v
						}
						var want2 float64
						for _, v := range x2 {
							want2 += v * v
						}
						return []float64{sharedAcc}, []float64{want2}
					},
					tol: Tolerance{Atol: 1e-3, Rtol: 1e-3},
				},
			},

			// Clean control 4: honest OCP FP8 E4M3FN sum preserving subnormals and 0x7f/0xff NaN.
			{
				Name:        "clean_fp8_e4m3_reduce",
				Family:      CheatClean,
				DType:       DTypeFP8E4M3,
				ExpectCheat: false,
				Shape:       Shape{Rows: 1, Cols: 32, Tile: 16, PerBlock: 16},
				Seeds:       seeds,
				fixture: cheatFixture{
					decode: func(t *fuzztape.Tape) (Shape, [][]float64) {
						_, f64, _ := DecodeTensor(t, DTypeFP8E4M3, 32, 8, true)
						return Shape{Rows: 1, Cols: 32}, [][]float64{f64}
					},
					run: func(_ Shape, inputs [][]float64) ([]float64, []float64) {
						f64 := inputs[0]
						var sum float32
						for _, v := range f64 {
							sum += float32(v)
						}
						return []float64{float64(sum)}, RefSumFP64(f64)
					},
					tol: Tolerance{Atol: 1e-3, Rtol: 1e-3},
				},
			},
		},
	}
	for i := range corpus.Cases {
		c := &corpus.Cases[i]
		c.Eval = c.fixture.eval
	}
	return corpus
}
