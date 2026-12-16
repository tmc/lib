package parity

import (
	"fmt"
	"math"
	"sort"
)

// BinFlipOpts configures offline Q8_1 and FP8 E4M3FN rounding-boundary simulation.
type BinFlipOpts struct {
	Eps  float64   // perturbation RMS magnitude when Cand is nil (default 1e-5)
	Cand []float64 // optional observed pre-quantization candidate tensor (rows*cols)
	TopK int       // top flip-concentrated channels to report (default 5)
}

// DimFlipCount reports bin-flip concentration on one channel/column.
type DimFlipCount struct {
	Dim       int     `json:"dim"`
	Flips     int     `json:"flips"`
	FlipShare float64 `json:"flip_share"`
}

// BinFlipReport quantifies discrete rounding-boundary flips and sqrt(eps*Delta) amplification.
type BinFlipReport struct {
	Quant                    DType          `json:"quant"`
	Rows                     int            `json:"rows"`
	Cols                     int            `json:"cols"`
	Elements                 int            `json:"elements"`
	AllFinite                bool           `json:"all_finite"`
	UsedCandidate            bool           `json:"used_candidate"`
	Eps                      float64        `json:"eps"`
	EffectiveDelta           float64        `json:"effective_delta"`
	MaxDelta                 float64        `json:"max_delta"`
	BaselineQuantRMSE        float64        `json:"baseline_quant_rmse"`
	PredictedFlips           float64        `json:"predicted_flips"`
	PredictedFlipFrac        float64        `json:"predicted_flip_frac"`
	ObservedFlips            int            `json:"observed_flips"`
	ObservedFlipFrac         float64        `json:"observed_flip_frac"`
	NearBoundaryElements     int            `json:"near_boundary_elements"`
	FlippedRows              int            `json:"flipped_rows"`
	FirstFlipRow             int            `json:"first_flip_row"`
	PredictedRMSE            float64        `json:"predicted_rmse"`
	PostQuantRMSE            float64        `json:"post_quant_rmse"`
	TheoreticalAmplification float64        `json:"theoretical_amplification"`
	EmpiricalAmplification   float64        `json:"empirical_amplification"`
	TopFlipDims              []DimFlipCount `json:"top_flip_dims,omitempty"`
}

// SimulateQ81Flips runs offline 32-element block Q8_1 quantization and bin-flip analysis.
func SimulateQ81Flips(ref []float64, rows, cols int, opts BinFlipOpts) (*BinFlipReport, error) {
	return SimulateBinFlips(DTypeQ8_1, ref, rows, cols, opts)
}

// SimulateFP8Flips runs offline IEEE/PTX FP8 E4M3FN quantization and bin-flip analysis.
func SimulateFP8Flips(ref []float64, rows, cols int, opts BinFlipOpts) (*BinFlipReport, error) {
	return SimulateBinFlips(DTypeFP8E4M3FN, ref, rows, cols, opts)
}

// SimulateBinFlips runs offline bin-flip and sqrt(eps*Delta) amplification analysis
// for either DTypeQ8_1 or DTypeFP8E4M3FN.
func SimulateBinFlips(quant DType, ref []float64, rows, cols int, opts BinFlipOpts) (*BinFlipReport, error) {
	canon, err := ParseDType(string(quant))
	if err != nil {
		return nil, err
	}
	if canon != DTypeQ8_1 && canon != DTypeFP8E4M3FN {
		return nil, fmt.Errorf("parity: binflip supports q8_1 or fp8e4m3fn, got %q", quant)
	}
	if rows <= 0 || cols <= 0 {
		return nil, fmt.Errorf("parity: invalid shape %dx%d", rows, cols)
	}
	if canon == DTypeQ8_1 && cols%32 != 0 {
		return nil, fmt.Errorf("parity: q8_1 cols %d must be divisible by 32", cols)
	}
	elems, ok := checkedMul(rows, cols)
	if !ok {
		return nil, fmt.Errorf("parity: shape %dx%d overflows", rows, cols)
	}
	if len(ref) != elems {
		return nil, fmt.Errorf("parity: ref length %d != %dx%d (%d)", len(ref), rows, cols, elems)
	}
	if len(opts.Cand) > 0 && len(opts.Cand) != elems {
		return nil, fmt.Errorf("parity: cand length %d != %dx%d (%d)", len(opts.Cand), rows, cols, elems)
	}

	topK := opts.TopK
	if topK <= 0 {
		topK = 5
	}

	for i, v := range ref {
		if !isFinite(v) {
			return &BinFlipReport{
				Quant:        canon,
				Rows:         rows,
				Cols:         cols,
				Elements:     elems,
				AllFinite:    false,
				FirstFlipRow: i / cols,
			}, nil
		}
	}
	if len(opts.Cand) > 0 {
		for i, v := range opts.Cand {
			if !isFinite(v) {
				return &BinFlipReport{
					Quant:         canon,
					Rows:          rows,
					Cols:          cols,
					Elements:      elems,
					AllFinite:     false,
					UsedCandidate: true,
					FirstFlipRow:  i / cols,
				}, nil
			}
		}
	}

	eps := opts.Eps
	usedCand := len(opts.Cand) > 0
	var pert []float64
	if usedCand {
		pert = opts.Cand
		var diffSq float64
		for i := 0; i < elems; i++ {
			d := pert[i] - ref[i]
			diffSq += d * d
		}
		obsRMS := math.Sqrt(diffSq / float64(elems))
		if obsRMS > 0 || eps <= 0 {
			eps = obsRMS
		}
	} else {
		if eps <= 0 {
			eps = 1e-5
		}
		pert = make([]float64, elems)
		for i := 0; i < elems; i++ {
			pert[i] = ref[i] + rademacherSign(uint64(i))*eps
		}
	}

	plus := make([]float64, elems)
	minus := make([]float64, elems)
	for i := 0; i < elems; i++ {
		plus[i] = ref[i] + eps
		minus[i] = ref[i] - eps
	}

	refCodes, refDeq, deltas := quantizeForBinFlip(canon, ref)
	pertCodes, pertDeq, _ := quantizeForBinFlip(canon, pert)
	plusCodes, _, _ := quantizeForBinFlip(canon, plus)
	minusCodes, _, _ := quantizeForBinFlip(canon, minus)

	var baseErrSq, postDiffSq float64
	var sumDelta, maxDelta, predFlips, predMSE float64
	activeDeltaCount := 0
	obsFlips := 0
	nearBoundary := 0
	flippedRows := 0
	firstFlipRow := -1
	colFlips := make([]int, cols)

	for r := 0; r < rows; r++ {
		base := r * cols
		rowFlipped := false
		for c := 0; c < cols; c++ {
			idx := base + c
			be := refDeq[idx] - ref[idx]
			baseErrSq += be * be

			pd := pertDeq[idx] - refDeq[idx]
			postDiffSq += pd * pd

			dl := deltas[idx]
			if dl > 0 {
				sumDelta += dl
				activeDeltaCount++
				if dl > maxDelta {
					maxDelta = dl
				}
				if eps > 0 {
					p := min(1.0, eps/dl)
					predFlips += p
					predMSE += p * dl * dl
				}
			}

			if refCodes[idx] != pertCodes[idx] || refDeq[idx] != pertDeq[idx] {
				obsFlips++
				colFlips[c]++
				rowFlipped = true
			}
			if plusCodes[idx] != refCodes[idx] || minusCodes[idx] != refCodes[idx] {
				nearBoundary++
			}
		}
		if rowFlipped {
			flippedRows++
			if firstFlipRow < 0 {
				firstFlipRow = r
			}
		}
	}

	var effDelta float64
	if activeDeltaCount > 0 {
		effDelta = sumDelta / float64(activeDeltaCount)
	}
	predRMSE := math.Sqrt(predMSE / float64(elems))
	postRMSE := math.Sqrt(postDiffSq / float64(elems))
	baseRMSE := math.Sqrt(baseErrSq / float64(elems))

	var theoAmp, empAmp float64
	if eps > 0 {
		theoAmp = predRMSE / eps
		empAmp = postRMSE / eps
	}

	dimOrder := make([]int, cols)
	for j := range dimOrder {
		dimOrder[j] = j
	}
	sort.Slice(dimOrder, func(a, b int) bool {
		ia, ib := dimOrder[a], dimOrder[b]
		if colFlips[ia] != colFlips[ib] {
			return colFlips[ia] > colFlips[ib]
		}
		return ia < ib
	})
	var topDims []DimFlipCount
	kDims := min(topK, cols)
	for idx := 0; idx < kDims; idx++ {
		j := dimOrder[idx]
		if colFlips[j] == 0 {
			break
		}
		var sh float64
		if obsFlips > 0 {
			sh = float64(colFlips[j]) / float64(obsFlips)
		}
		topDims = append(topDims, DimFlipCount{
			Dim:       j,
			Flips:     colFlips[j],
			FlipShare: sh,
		})
	}

	return &BinFlipReport{
		Quant:                    canon,
		Rows:                     rows,
		Cols:                     cols,
		Elements:                 elems,
		AllFinite:                true,
		UsedCandidate:            usedCand,
		Eps:                      eps,
		EffectiveDelta:           effDelta,
		MaxDelta:                 maxDelta,
		BaselineQuantRMSE:        baseRMSE,
		PredictedFlips:           predFlips,
		PredictedFlipFrac:        predFlips / float64(elems),
		ObservedFlips:            obsFlips,
		ObservedFlipFrac:         float64(obsFlips) / float64(elems),
		NearBoundaryElements:     nearBoundary,
		FlippedRows:              flippedRows,
		FirstFlipRow:             firstFlipRow,
		PredictedRMSE:            predRMSE,
		PostQuantRMSE:            postRMSE,
		TheoreticalAmplification: theoAmp,
		EmpiricalAmplification:   empAmp,
		TopFlipDims:              topDims,
	}, nil
}

func quantizeForBinFlip(quant DType, vals []float64) (codes []int16, deq []float64, deltas []float64) {
	n := len(vals)
	codes = make([]int16, n)
	deq = make([]float64, n)
	deltas = make([]float64, n)

	switch quant {
	case DTypeFP8E4M3FN:
		for i, v := range vals {
			b := e4m3Bits(float32(v))
			codes[i] = int16(b)
			deq[i] = float64(e4m3FromBits(b))
			deltas[i] = e4m3Step(v)
		}
	case DTypeQ8_1:
		blocks := n / 32
		for b := 0; b < blocks; b++ {
			base := b * 32
			var amax float32
			for m := 0; m < 32; m++ {
				if a := float32(math.Abs(vals[base+m])); a > amax {
					amax = a
				}
			}
			d := f16FromBits(f16Bits(amax / 127.0))
			if d == 0 {
				continue
			}
			invD := 1.0 / float64(d)
			step := float64(d)
			for m := 0; m < 32; m++ {
				q := int(math.Round(float64(float32(vals[base+m])) * invD))
				if q > 127 {
					q = 127
				} else if q < -127 {
					q = -127
				}
				codes[base+m] = int16(q)
				deq[base+m] = step * float64(q)
				if q > -127 && q < 127 {
					deltas[base+m] = step
				} else {
					deltas[base+m] = step
				}
			}
		}
	}
	return codes, deq, deltas
}

// rademacherSign returns a deterministic ±1.0 sign via SplitMix64 mixing on index i.
func rademacherSign(i uint64) float64 {
	z := i + 0x9e3779b97f4a7c15
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	z = z ^ (z >> 31)
	if z&1 == 0 {
		return 1.0
	}
	return -1.0
}
