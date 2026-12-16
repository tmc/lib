package parity

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
)

// TensorOpts controls tensor, logit, and error-attribution comparison.
type TensorOpts struct {
	Atol          float64 // elementwise absolute tolerance for outside_frac
	Rtol          float64 // elementwise relative tolerance for outside_frac
	RelTol        float64 // optional aggregate/non-BOS rel-RMSE pass gate (>0)
	CosineMin     float64 // optional minimum per-row cosine pass gate (>0)
	MaxAbsMax     float64 // optional max_abs_diff pass gate (>0)
	MaxKL         float64 // optional max KL(ref || cand) pass gate (>0, logits mode)
	BOSWarnShare  float64 // Frobenius energy share threshold for outlier warning (default 0.80)
	SVDTopK       int     // top dims/rows to report in per-dim and rank-1 SVD (default 5)
	Logits        bool    // compute top-k, margin, rank, and FP64 KL(ref || cand)
	TopK          int     // top-k tokens in logit mode (default 5)
	ExcludeIDs    []int   // token IDs to mask out in logit mode (e.g. EOS)
	RoPETailStart int     // optional complex RoPE slice start (inclusive)
	RoPETailEnd   int     // optional complex RoPE slice end (exclusive, > RoPETailStart)
}

// DefaultTensorOpts returns standard CLI comparison defaults.
func DefaultTensorOpts() TensorOpts {
	return TensorOpts{
		Atol:         1e-3,
		Rtol:         1e-3,
		BOSWarnShare: 0.80,
		SVDTopK:      5,
		TopK:         5,
	}
}

// RowSummary summarizes per-row relative RMSE and cosine statistics over a row subset.
type RowSummary struct {
	RowCount         int     `json:"row_count"`
	AggregateRelRMSE float64 `json:"aggregate_rel_rmse"`
	MedianRelRMSE    float64 `json:"median_rel_rmse"`
	P99RelRMSE       float64 `json:"p99_rel_rmse"`
	MaxRelRMSE       float64 `json:"max_rel_rmse"`
	MaxRelRMSERow    int     `json:"max_rel_rmse_row"`
	MinCosine        float64 `json:"min_cosine"`
	MinCosineRow     int     `json:"min_cosine_row"`
	MedianCosine     float64 `json:"median_cosine"`
}

// DimLoading reports error attribution for one feature/channel dimension.
type DimLoading struct {
	Dim         int     `json:"dim"`
	EnergyShare float64 `json:"energy_share"`
	RMSE        float64 `json:"rmse,omitempty"`
	Loading     float64 `json:"loading,omitempty"`
}

// RowLoading reports rank-1 SVD loading and error share for one row/position.
type RowLoading struct {
	Row         int     `json:"row"`
	EnergyShare float64 `json:"energy_share"`
	Loading     float64 `json:"loading"`
}

// TokenLogit pairs a token ID with its logit value.
type TokenLogit struct {
	ID    int     `json:"id"`
	Logit float64 `json:"logit"`
}

// RowLogitDetail captures top-k, margin, cross-rank, and KL diagnostics for one row.
type RowLogitDetail struct {
	Row               int          `json:"row"`
	RefTopK           []TokenLogit `json:"ref_topk"`
	CandTopK          []TokenLogit `json:"cand_topk"`
	RefMargin12       float64      `json:"ref_margin_1_2"`
	CandMargin12      float64      `json:"cand_margin_1_2"`
	CandRankOfRefTop1 int          `json:"cand_rank_of_ref_top1"`
	RefRankOfCandTop1 int          `json:"ref_rank_of_cand_top1"`
	KL                float64      `json:"kl_nats"`
}

// LogitSummary holds vocabulary-distribution comparison metrics across rows.
type LogitSummary struct {
	TopK               int             `json:"topk"`
	ExcludedIDs        []int           `json:"excluded_ids,omitempty"`
	TokenAgree         int             `json:"token_agree"`
	TokenTotal         int             `json:"token_total"`
	FirstMismatchRow   int             `json:"first_mismatch_row"`
	MismatchRows       []int           `json:"mismatch_rows,omitempty"`
	TopKExactOrderRows int             `json:"topk_exact_order_rows"`
	TopKExactSetRows   int             `json:"topk_exact_set_rows"`
	TopKMeanOverlap    float64         `json:"topk_mean_overlap"`
	MeanKL             float64         `json:"mean_kl_nats"`
	MaxKL              float64         `json:"max_kl_nats"`
	MaxKLRow           int             `json:"max_kl_row"`
	LastRowKL          float64         `json:"last_row_kl_nats"`
	WorstRow           *RowLogitDetail `json:"worst_row,omitempty"`
	LastRow            *RowLogitDetail `json:"last_row,omitempty"`
}

// RoPEPhaseSummary reports complex pair phase error over a tail channel slice.
type RoPEPhaseSummary struct {
	StartCol       int     `json:"start_col"`
	EndCol         int     `json:"end_col"`
	Pairs          int     `json:"pairs"`
	MedianPhaseRad float64 `json:"median_phase_rad"`
	MaxPhaseRad    float64 `json:"max_phase_rad"`
	MaxPhasePair   int     `json:"max_phase_pair"`
}

// TensorReport holds comprehensive tensor/logit parity and attribution metrics.
type TensorReport struct {
	Passed                 bool              `json:"passed"`
	Rows                   int               `json:"rows"`
	Cols                   int               `json:"cols"`
	AllFinite              bool              `json:"all_finite"`
	NonFiniteCount         int               `json:"non_finite_count,omitempty"`
	ZeroNormRows           []int             `json:"zero_norm_rows,omitempty"`
	MaxAbsDiff             float64           `json:"max_abs_diff"`
	RMSE                   float64           `json:"rmse"`
	AggregateRelRMSE       float64           `json:"aggregate_rel_rmse"`
	AggregateCosine        float64           `json:"aggregate_cosine"`
	OutsideFrac            float64           `json:"outside_frac"`
	OutsideCount           int               `json:"outside_count"`
	FirstDiffPos           int               `json:"first_diff_pos"`
	Row0RefEnergyShare     float64           `json:"row0_ref_energy_share"`
	Row0ErrEnergyShare     float64           `json:"row0_err_energy_share"`
	DominantRefRow         int               `json:"dominant_ref_row"`
	DominantRefEnergyShare float64           `json:"dominant_ref_energy_share"`
	DominantErrRow         int               `json:"dominant_err_row"`
	DominantErrEnergyShare float64           `json:"dominant_err_energy_share"`
	OutlierDominated       bool              `json:"outlier_dominated"`
	Warnings               []string          `json:"warnings,omitempty"`
	AllRows                RowSummary        `json:"all_rows"`
	NonBOS                 *RowSummary       `json:"non_bos,omitempty"`
	TopDims                []DimLoading      `json:"top_dims,omitempty"`
	TopDimsCumulativeShare float64           `json:"top_dims_cumulative_share"`
	Sigma1                 float64           `json:"sigma1"`
	Sigma1EnergyFrac       float64           `json:"sigma1_energy_frac"`
	SVDTopRowLoadings      []RowLoading      `json:"svd_top_row_loadings,omitempty"`
	SVDTopDimLoadings      []DimLoading      `json:"svd_top_dim_loadings,omitempty"`
	Logits                 *LogitSummary     `json:"logits,omitempty"`
	RoPEPhase              *RoPEPhaseSummary `json:"rope_phase,omitempty"`
}

// CompareTensors compares ref and cand of shape rows x cols in float64.
func CompareTensors(ref, cand []float64, rows, cols int, opts TensorOpts) (*TensorReport, error) {
	if rows <= 0 || cols <= 0 {
		return nil, fmt.Errorf("parity: invalid shape %dx%d", rows, cols)
	}
	elems, ok := checkedMul(rows, cols)
	if !ok {
		return nil, fmt.Errorf("parity: shape %dx%d overflows", rows, cols)
	}
	if len(ref) != elems || len(cand) != elems {
		return nil, fmt.Errorf("parity: length mismatch ref=%d cand=%d want=%d (%dx%d)", len(ref), len(cand), elems, rows, cols)
	}
	if opts.RoPETailEnd > 0 || opts.RoPETailStart > 0 {
		if opts.RoPETailStart < 0 || opts.RoPETailEnd <= opts.RoPETailStart || opts.RoPETailEnd > cols || (opts.RoPETailEnd-opts.RoPETailStart)%2 != 0 {
			return nil, fmt.Errorf("parity: invalid rope tail [%d:%d) for cols=%d", opts.RoPETailStart, opts.RoPETailEnd, cols)
		}
	}

	bosWarn := opts.BOSWarnShare
	if bosWarn <= 0 {
		bosWarn = 0.80
	}
	svdTop := opts.SVDTopK
	if svdTop <= 0 {
		svdTop = 5
	}
	topK := opts.TopK
	if topK <= 0 {
		topK = 5
	}

	rep := &TensorReport{
		Rows:         rows,
		Cols:         cols,
		AllFinite:    true,
		FirstDiffPos: -1,
	}

	firstNonFiniteRow := -1
	for i := 0; i < elems; i++ {
		if !isFinite(ref[i]) || !isFinite(cand[i]) {
			rep.AllFinite = false
			rep.NonFiniteCount++
			if firstNonFiniteRow < 0 {
				firstNonFiniteRow = i / cols
			}
		}
	}
	if !rep.AllFinite {
		rep.Passed = false
		rep.FirstDiffPos = firstNonFiniteRow
		rep.Warnings = append(rep.Warnings, fmt.Sprintf("NON_FINITE: %d non-finite elements (first in row %d)", rep.NonFiniteCount, firstNonFiniteRow))
		return rep, nil
	}

	refRowSq := make([]float64, rows)
	candRowSq := make([]float64, rows)
	diffRowSq := make([]float64, rows)
	rowCos := make([]float64, rows)
	rowRel := make([]float64, rows)
	colErrSq := make([]float64, cols)
	deltas := make([]float64, elems)

	var totalRefSq, totalCandSq, totalDiffSq, totalDot float64
	zeroNormMismatch := false

	for r := 0; r < rows; r++ {
		base := r * cols
		var rSq, cSq, dSq, dot float64
		rowOut := false
		for c := 0; c < cols; c++ {
			rv := ref[base+c]
			cv := cand[base+c]
			d := cv - rv
			deltas[base+c] = d
			ad := math.Abs(d)
			if ad > rep.MaxAbsDiff {
				rep.MaxAbsDiff = ad
			}
			if ad > opts.Atol+opts.Rtol*math.Abs(rv) {
				rep.OutsideCount++
				rowOut = true
			}
			rSq += rv * rv
			cSq += cv * cv
			dSq += d * d
			dot += rv * cv
			colErrSq[c] += d * d
		}
		if rowOut && rep.FirstDiffPos < 0 {
			rep.FirstDiffPos = r
		}
		refRowSq[r] = rSq
		candRowSq[r] = cSq
		diffRowSq[r] = dSq
		totalRefSq += rSq
		totalCandSq += cSq
		totalDiffSq += dSq
		totalDot += dot

		if rSq == 0 || cSq == 0 {
			rep.ZeroNormRows = append(rep.ZeroNormRows, r)
			if rSq == 0 && cSq == 0 {
				rowCos[r] = 1.0
				rowRel[r] = 0.0
			} else {
				zeroNormMismatch = true
				rowCos[r] = 0.0
				if rSq == 0 {
					rowRel[r] = math.Inf(1)
				} else {
					rowRel[r] = math.Sqrt(dSq / rSq)
				}
				if rep.FirstDiffPos < 0 {
					rep.FirstDiffPos = r
				}
			}
		} else {
			rowCos[r] = dot / (math.Sqrt(rSq) * math.Sqrt(cSq))
			rowRel[r] = math.Sqrt(dSq / rSq)
		}
	}

	rep.RMSE = math.Sqrt(totalDiffSq / float64(elems))
	rep.OutsideFrac = float64(rep.OutsideCount) / float64(elems)
	if totalRefSq > 0 {
		rep.AggregateRelRMSE = math.Sqrt(totalDiffSq / totalRefSq)
	} else if totalDiffSq > 0 {
		rep.AggregateRelRMSE = math.Inf(1)
	}
	if totalRefSq > 0 && totalCandSq > 0 {
		rep.AggregateCosine = totalDot / (math.Sqrt(totalRefSq) * math.Sqrt(totalCandSq))
	} else if totalRefSq == 0 && totalCandSq == 0 {
		rep.AggregateCosine = 1.0
	}

	// Frobenius row dominance & BOS outlier warning.
	if totalRefSq > 0 {
		rep.Row0RefEnergyShare = refRowSq[0] / totalRefSq
		bestR, bestShare := 0, 0.0
		for r := 0; r < rows; r++ {
			sh := refRowSq[r] / totalRefSq
			if sh > bestShare {
				bestShare = sh
				bestR = r
			}
			if rows > 1 && sh > bosWarn {
				rep.OutlierDominated = true
				rep.Warnings = append(rep.Warnings, fmt.Sprintf("OUTLIER_DOMINATED: row %d carries %.1f%% of ref Frobenius energy", r, sh*100.0))
			}
		}
		rep.DominantRefRow = bestR
		rep.DominantRefEnergyShare = bestShare
	}
	if totalDiffSq > 0 {
		rep.Row0ErrEnergyShare = diffRowSq[0] / totalDiffSq
		bestR, bestShare := 0, 0.0
		for r := 0; r < rows; r++ {
			sh := diffRowSq[r] / totalDiffSq
			if sh > bestShare {
				bestShare = sh
				bestR = r
			}
		}
		rep.DominantErrRow = bestR
		rep.DominantErrEnergyShare = bestShare
	}

	rep.AllRows = summarizeRows(rowRel, rowCos, refRowSq, diffRowSq, 0)
	if rows > 1 {
		nb := summarizeRows(rowRel[1:], rowCos[1:], refRowSq[1:], diffRowSq[1:], 1)
		rep.NonBOS = &nb
	}

	// Per-dim column attribution.
	kDims := min(svdTop, cols)
	dimOrder := make([]int, cols)
	for j := range dimOrder {
		dimOrder[j] = j
	}
	sort.Slice(dimOrder, func(a, b int) bool {
		ia, ib := dimOrder[a], dimOrder[b]
		if colErrSq[ia] != colErrSq[ib] {
			return colErrSq[ia] > colErrSq[ib]
		}
		return ia < ib
	})
	rep.TopDims = make([]DimLoading, 0, kDims)
	var cumShare float64
	for idx := 0; idx < kDims; idx++ {
		j := dimOrder[idx]
		var sh float64
		if totalDiffSq > 0 {
			sh = colErrSq[j] / totalDiffSq
		}
		cumShare += sh
		rep.TopDims = append(rep.TopDims, DimLoading{
			Dim:         j,
			EnergyShare: sh,
			RMSE:        math.Sqrt(colErrSq[j] / float64(rows)),
		})
	}
	rep.TopDimsCumulativeShare = min(1.0, cumShare)

	// Deterministic rank-1 SVD via power iteration on Δ.
	if totalDiffSq > 0 {
		sigma1, uVec, vVec := rank1SVD(deltas, rows, cols, rep.DominantErrRow)
		rep.Sigma1 = sigma1
		rep.Sigma1EnergyFrac = min(1.0, (sigma1*sigma1)/totalDiffSq)

		kRows := min(svdTop, rows)
		rowOrder := make([]int, rows)
		for i := range rowOrder {
			rowOrder[i] = i
		}
		sort.Slice(rowOrder, func(a, b int) bool {
			ia, ib := rowOrder[a], rowOrder[b]
			ua, ub := math.Abs(uVec[ia]), math.Abs(uVec[ib])
			if ua != ub {
				return ua > ub
			}
			return ia < ib
		})
		for idx := 0; idx < kRows; idx++ {
			r := rowOrder[idx]
			rep.SVDTopRowLoadings = append(rep.SVDTopRowLoadings, RowLoading{
				Row:         r,
				EnergyShare: diffRowSq[r] / totalDiffSq,
				Loading:     uVec[r],
			})
		}

		vOrder := make([]int, cols)
		for j := range vOrder {
			vOrder[j] = j
		}
		sort.Slice(vOrder, func(a, b int) bool {
			ia, ib := vOrder[a], vOrder[b]
			va, vb := math.Abs(vVec[ia]), math.Abs(vVec[ib])
			if va != vb {
				return va > vb
			}
			return ia < ib
		})
		for idx := 0; idx < kDims; idx++ {
			j := vOrder[idx]
			rep.SVDTopDimLoadings = append(rep.SVDTopDimLoadings, DimLoading{
				Dim:         j,
				EnergyShare: colErrSq[j] / totalDiffSq,
				Loading:     vVec[j],
			})
		}
	}

	if opts.RoPETailEnd > opts.RoPETailStart {
		rp, err := computeRoPEPhase(ref, cand, rows, cols, opts.RoPETailStart, opts.RoPETailEnd)
		if err != nil {
			return nil, err
		}
		rep.RoPEPhase = rp
	}

	if opts.Logits {
		ls, err := computeLogitSummary(ref, cand, rows, cols, topK, opts.ExcludeIDs)
		if err != nil {
			return nil, err
		}
		rep.Logits = ls
		rep.FirstDiffPos = ls.FirstMismatchRow
	}

	// Pass evaluation.
	pass := !zeroNormMismatch
	hasCustomGate := opts.RelTol > 0 || opts.CosineMin > 0 || opts.MaxAbsMax > 0 || opts.MaxKL > 0
	if opts.RelTol > 0 {
		if rep.AggregateRelRMSE > opts.RelTol {
			pass = false
		}
		if rep.NonBOS != nil && rep.NonBOS.MaxRelRMSE > opts.RelTol {
			pass = false
		}
	}
	if opts.CosineMin > 0 && rep.AllRows.MinCosine < opts.CosineMin {
		pass = false
	}
	if opts.MaxAbsMax > 0 && rep.MaxAbsDiff > opts.MaxAbsMax {
		pass = false
	}
	if opts.Logits {
		if rep.Logits.TokenAgree != rep.Logits.TokenTotal {
			pass = false
		}
		if opts.MaxKL > 0 && rep.Logits.MaxKL > opts.MaxKL {
			pass = false
		}
	} else if !hasCustomGate {
		if rep.OutsideCount > 0 {
			pass = false
		}
	}
	rep.Passed = pass
	return rep, nil
}

func summarizeRows(rel, cos, refSq, diffSq []float64, rowOffset int) RowSummary {
	n := len(rel)
	var sumRef, sumDiff float64
	maxRel := -1.0
	maxRelRow := rowOffset
	minCos := 2.0
	minCosRow := rowOffset
	for i := 0; i < n; i++ {
		sumRef += refSq[i]
		sumDiff += diffSq[i]
		if rel[i] > maxRel {
			maxRel = rel[i]
			maxRelRow = i + rowOffset
		}
		if cos[i] < minCos {
			minCos = cos[i]
			minCosRow = i + rowOffset
		}
	}
	var aggRel float64
	if sumRef > 0 {
		aggRel = math.Sqrt(sumDiff / sumRef)
	} else if sumDiff > 0 {
		aggRel = math.Inf(1)
	}
	return RowSummary{
		RowCount:         n,
		AggregateRelRMSE: aggRel,
		MedianRelRMSE:    medianFloat64(rel),
		P99RelRMSE:       quantileFloat64(rel, 0.99),
		MaxRelRMSE:       maxRel,
		MaxRelRMSERow:    maxRelRow,
		MinCosine:        minCos,
		MinCosineRow:     minCosRow,
		MedianCosine:     medianFloat64(cos),
	}
}

func medianFloat64(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	cp := slices.Clone(xs)
	slices.Sort(cp)
	mid := len(cp) / 2
	if len(cp)%2 == 1 {
		return cp[mid]
	}
	return 0.5 * (cp[mid-1] + cp[mid])
}

func quantileFloat64(xs []float64, q float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	cp := slices.Clone(xs)
	slices.Sort(cp)
	if len(cp) == 1 || q <= 0 {
		return cp[0]
	}
	if q >= 1 {
		return cp[len(cp)-1]
	}
	pos := q * float64(len(cp)-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	if lo == hi {
		return cp[lo]
	}
	frac := pos - float64(lo)
	return cp[lo]*(1-frac) + cp[hi]*frac
}

func rank1SVD(deltas []float64, rows, cols, initRow int) (float64, []float64, []float64) {
	v := make([]float64, cols)
	u := make([]float64, rows)
	vNext := make([]float64, cols)

	base := initRow * cols
	var vNormSq float64
	for j := 0; j < cols; j++ {
		val := deltas[base+j]
		v[j] = val
		vNormSq += val * val
	}
	if vNormSq == 0 {
		return 0, u, v
	}
	invV := 1.0 / math.Sqrt(vNormSq)
	for j := range v {
		v[j] *= invV
	}

	var sigma float64
	for iter := 0; iter < 64; iter++ {
		var uNormSq float64
		for i := 0; i < rows; i++ {
			rBase := i * cols
			var sum float64
			for j := 0; j < cols; j++ {
				sum += deltas[rBase+j] * v[j]
			}
			u[i] = sum
			uNormSq += sum * sum
		}
		if uNormSq == 0 {
			break
		}
		invU := 1.0 / math.Sqrt(uNormSq)
		for i := range u {
			u[i] *= invU
		}

		for j := range vNext {
			vNext[j] = 0
		}
		for i := 0; i < rows; i++ {
			rBase := i * cols
			ui := u[i]
			for j := 0; j < cols; j++ {
				vNext[j] += ui * deltas[rBase+j]
			}
		}
		var vnSq float64
		for _, x := range vNext {
			vnSq += x * x
		}
		sigma = math.Sqrt(vnSq)
		if sigma == 0 {
			break
		}
		invS := 1.0 / sigma
		var diffSq, sumSq float64
		for j := range vNext {
			vNext[j] *= invS
			d1 := vNext[j] - v[j]
			d2 := vNext[j] + v[j]
			diffSq += d1 * d1
			sumSq += d2 * d2
			v[j] = vNext[j]
		}
		if min(diffSq, sumSq) < 1e-26 {
			break
		}
	}

	// Recompute u aligned with final v and canonicalize sign.
	var uNormSq float64
	for i := 0; i < rows; i++ {
		rBase := i * cols
		var sum float64
		for j := 0; j < cols; j++ {
			sum += deltas[rBase+j] * v[j]
		}
		u[i] = sum
		uNormSq += sum * sum
	}
	if uNormSq > 0 {
		sigma = math.Sqrt(uNormSq)
		invU := 1.0 / sigma
		for i := range u {
			u[i] *= invU
		}
	}
	maxJ := 0
	maxAbs := -1.0
	for j, x := range v {
		if ax := math.Abs(x); ax > maxAbs {
			maxAbs = ax
			maxJ = j
		}
	}
	if v[maxJ] < 0 {
		for j := range v {
			v[j] = -v[j]
		}
		for i := range u {
			u[i] = -u[i]
		}
	}
	return sigma, u, v
}

func logitBetter(va float64, ia int, vb float64, ib int) bool {
	if va == vb {
		return ia < ib
	}
	return va > vb
}

func topKRow(row []float64, k int, excluded map[int]bool) []TokenLogit {
	best := make([]TokenLogit, 0, k)
	for id, val := range row {
		if excluded[id] {
			continue
		}
		if len(best) < k {
			best = append(best, TokenLogit{ID: id, Logit: val})
			if len(best) == k {
				sortTokenLogits(best)
			}
			continue
		}
		last := best[k-1]
		if logitBetter(val, id, last.Logit, last.ID) {
			best[k-1] = TokenLogit{ID: id, Logit: val}
			for m := k - 1; m > 0 && logitBetter(best[m].Logit, best[m].ID, best[m-1].Logit, best[m-1].ID); m-- {
				best[m], best[m-1] = best[m-1], best[m]
			}
		}
	}
	if len(best) < k {
		sortTokenLogits(best)
	}
	return best
}

func sortTokenLogits(xs []TokenLogit) {
	sort.Slice(xs, func(i, j int) bool {
		return logitBetter(xs[i].Logit, xs[i].ID, xs[j].Logit, xs[j].ID)
	})
}

func canonicalRank1Based(row []float64, targetID int, excluded map[int]bool) int {
	tv := row[targetID]
	better := 0
	for id, v := range row {
		if id == targetID || excluded[id] {
			continue
		}
		if logitBetter(v, id, tv, targetID) {
			better++
		}
	}
	return better + 1
}

func rowKL(refRow, candRow []float64, excluded map[int]bool) float64 {
	maxRef := math.Inf(-1)
	maxCand := math.Inf(-1)
	for id := range refRow {
		if excluded[id] {
			continue
		}
		if refRow[id] > maxRef {
			maxRef = refRow[id]
		}
		if candRow[id] > maxCand {
			maxCand = candRow[id]
		}
	}
	var sumExpRef, sumExpCand float64
	for id := range refRow {
		if excluded[id] {
			continue
		}
		sumExpRef += math.Exp(refRow[id] - maxRef)
		sumExpCand += math.Exp(candRow[id] - maxCand)
	}
	logZRef := maxRef + math.Log(sumExpRef)
	logZCand := maxCand + math.Log(sumExpCand)

	var kl float64
	for id := range refRow {
		if excluded[id] {
			continue
		}
		lpRef := refRow[id] - logZRef
		lpCand := candRow[id] - logZCand
		p := math.Exp(lpRef)
		if p > 0 {
			kl += p * (lpRef - lpCand)
		}
	}
	if kl < 0 && kl > -1e-14 {
		kl = 0
	}
	return kl
}

func computeLogitSummary(ref, cand []float64, rows, cols, topK int, excludeList []int) (*LogitSummary, error) {
	excluded := make(map[int]bool, len(excludeList))
	var cleanExcluded []int
	for _, id := range excludeList {
		if id >= 0 && id < cols && !excluded[id] {
			excluded[id] = true
			cleanExcluded = append(cleanExcluded, id)
		}
	}
	slices.Sort(cleanExcluded)
	activeCols := cols - len(excluded)
	if activeCols <= 0 {
		return nil, fmt.Errorf("parity: all %d vocabulary tokens excluded", cols)
	}
	effK := min(topK, activeCols)

	ls := &LogitSummary{
		TopK:             effK,
		ExcludedIDs:      cleanExcluded,
		TokenTotal:       rows,
		FirstMismatchRow: -1,
	}

	var sumKL, sumOverlap float64
	maxKL := -1.0
	maxKLRow := 0
	details := make([]RowLogitDetail, rows)

	for r := 0; r < rows; r++ {
		rRow := ref[r*cols : (r+1)*cols]
		cRow := cand[r*cols : (r+1)*cols]
		rTop := topKRow(rRow, max(effK, 2), excluded)
		cTop := topKRow(cRow, max(effK, 2), excluded)

		if rTop[0].ID == cTop[0].ID {
			ls.TokenAgree++
		} else {
			ls.MismatchRows = append(ls.MismatchRows, r)
			if ls.FirstMismatchRow < 0 {
				ls.FirstMismatchRow = r
			}
		}

		rK := rTop[:effK]
		cK := cTop[:effK]
		sameOrder := true
		rSet := make(map[int]bool, effK)
		for idx := 0; idx < effK; idx++ {
			if rK[idx].ID != cK[idx].ID {
				sameOrder = false
			}
			rSet[rK[idx].ID] = true
		}
		overlap := 0
		for idx := 0; idx < effK; idx++ {
			if rSet[cK[idx].ID] {
				overlap++
			}
		}
		if sameOrder {
			ls.TopKExactOrderRows++
		}
		if overlap == effK {
			ls.TopKExactSetRows++
		}
		sumOverlap += float64(overlap) / float64(effK)

		var refMargin, candMargin float64
		if len(rTop) >= 2 {
			refMargin = rTop[0].Logit - rTop[1].Logit
		}
		if len(cTop) >= 2 {
			candMargin = cTop[0].Logit - cTop[1].Logit
		}
		kl := rowKL(rRow, cRow, excluded)
		sumKL += kl
		if kl > maxKL {
			maxKL = kl
			maxKLRow = r
		}

		details[r] = RowLogitDetail{
			Row:               r,
			RefTopK:           slices.Clone(rK),
			CandTopK:          slices.Clone(cK),
			RefMargin12:       refMargin,
			CandMargin12:      candMargin,
			CandRankOfRefTop1: canonicalRank1Based(cRow, rTop[0].ID, excluded),
			RefRankOfCandTop1: canonicalRank1Based(rRow, cTop[0].ID, excluded),
			KL:                kl,
		}
	}

	ls.TopKMeanOverlap = sumOverlap / float64(rows)
	ls.MeanKL = sumKL / float64(rows)
	ls.MaxKL = maxKL
	ls.MaxKLRow = maxKLRow
	ls.LastRowKL = details[rows-1].KL
	worst := details[maxKLRow]
	last := details[rows-1]
	ls.WorstRow = &worst
	ls.LastRow = &last
	return ls, nil
}

func computeRoPEPhase(ref, cand []float64, rows, cols, start, end int) (*RoPEPhaseSummary, error) {
	pairs := (end - start) / 2
	angles := make([]float64, pairs)
	maxRad := -1.0
	maxPair := 0
	for m := 0; m < pairs; m++ {
		c0 := start + 2*m
		c1 := c0 + 1
		var reSum, imSum float64
		for r := 0; r < rows; r++ {
			base := r * cols
			xr, xi := ref[base+c0], ref[base+c1]
			yr, yi := cand[base+c0], cand[base+c1]
			// conj(x) * y = (xr - i*xi)*(yr + i*yi) = (xr*yr + xi*yi) + i*(xr*yi - xi*yr)
			reSum += xr*yr + xi*yi
			imSum += xr*yi - xi*yr
		}
		if reSum == 0 && imSum == 0 {
			return nil, fmt.Errorf("parity: zero complex correlation on RoPE pair %d (cols %d,%d)", m, c0, c1)
		}
		ang := math.Abs(math.Atan2(imSum, reSum))
		angles[m] = ang
		if ang > maxRad {
			maxRad = ang
			maxPair = m
		}
	}
	return &RoPEPhaseSummary{
		StartCol:       start,
		EndCol:         end,
		Pairs:          pairs,
		MedianPhaseRad: medianFloat64(angles),
		MaxPhaseRad:    maxRad,
		MaxPhasePair:   maxPair,
	}, nil
}

// TapBisectOpts configures directory-level P<pos>.L<layer>.<tap>.<dtype> chain bisection.
type TapBisectOpts struct {
	Cols          int     // optional column width (0 = 1D vector per tap dump)
	RelTol        float64 // relative RMSE threshold for pinpointing first diverging tap
	RoPETailStart int
	RoPETailEnd   int
}

// TapBisectEntry summarizes comparison metrics for one (layer, tap) across all dumped positions.
type TapBisectEntry struct {
	Layer            int      `json:"layer"`
	Tap              string   `json:"tap"`
	Positions        []int    `json:"positions"`
	AggregateRelRMSE float64  `json:"aggregate_rel_rmse"`
	MedianRelRMSE    float64  `json:"median_rel_rmse"`
	MaxRelRMSE       float64  `json:"max_rel_rmse"`
	MaxRelRMSEPos    int      `json:"max_rel_rmse_pos"`
	MinCosine        float64  `json:"min_cosine"`
	MaxAbsDiff       float64  `json:"max_abs_diff"`
	ForcedRelRMSE    *float64 `json:"forced_rel_rmse,omitempty"`
	ExceedsTol       bool     `json:"exceeds_tol"`
}

// TapBisectReport holds layer/tap chain bisection results across two tap directories.
type TapBisectReport struct {
	Passed          bool             `json:"passed"`
	RelTol          float64          `json:"rel_tol"`
	ChainVerified   bool             `json:"chain_verified"`
	FirstBadLayer   int              `json:"first_bad_layer"`
	FirstBadTap     string           `json:"first_bad_tap,omitempty"`
	Entries         []TapBisectEntry `json:"entries"`
	RoPEMaxPhaseRad *float64         `json:"rope_max_phase_rad,omitempty"`
}

var canonicalTapOrder = map[string]int{
	"in": 0, "hc_attn_pre": 1, "attn_norm": 2, "Qraw": 3, "KVraw": 4,
	"KVnorm": 5, "Qcur": 6, "KVrope": 7, "KVcur": 8, "heads": 9,
	"heads_post": 10, "attn_low": 11, "attn_out": 12, "after_attn": 13,
	"ffn_norm": 14, "out": 15,
}

type tapDumpKey struct {
	pos    int
	layer  int
	tap    string
	forced bool
}

type tapDumpFile struct {
	path  string
	dtype DType
}

// CompareTapDirs walks P<pos>.L<layer>.<tap>[.forced].<dtype> files in refDir and candDir,
// verifies in[L] == out[L-1] continuity, and pinpoints the first (layer, tap) exceeding opts.RelTol.
func CompareTapDirs(refDir, candDir string, opts TapBisectOpts) (*TapBisectReport, error) {
	refFiles, err := scanTapDir(refDir)
	if err != nil {
		return nil, err
	}
	candFiles, err := scanTapDir(candDir)
	if err != nil {
		return nil, err
	}
	if len(refFiles) == 0 || len(candFiles) == 0 {
		return nil, fmt.Errorf("parity: tap dirs must contain P<pos>.L<layer>.<tap>.<dtype> files (ref=%d, cand=%d)", len(refFiles), len(candFiles))
	}

	if err := verifyTapChain(refDir, refFiles); err != nil {
		return nil, err
	}
	if err := verifyTapChain(candDir, candFiles); err != nil {
		return nil, err
	}

	type ltKey struct {
		layer int
		tap   string
	}
	positionsByLT := make(map[ltKey][]int)
	for k := range refFiles {
		if k.forced {
			continue
		}
		if _, ok := candFiles[k]; ok {
			lk := ltKey{k.layer, k.tap}
			positionsByLT[lk] = append(positionsByLT[lk], k.pos)
		}
	}
	if len(positionsByLT) == 0 {
		return nil, fmt.Errorf("parity: no matching P<pos>.L<layer>.<tap> dumps between %s and %s", refDir, candDir)
	}

	keys := make([]ltKey, 0, len(positionsByLT))
	for k := range positionsByLT {
		slices.Sort(positionsByLT[k])
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		if keys[i].layer != keys[j].layer {
			return keys[i].layer < keys[j].layer
		}
		oi, oki := canonicalTapOrder[keys[i].tap]
		oj, okj := canonicalTapOrder[keys[j].tap]
		if oki && okj {
			return oi < oj
		}
		if oki != okj {
			return oki
		}
		return keys[i].tap < keys[j].tap
	})

	rep := &TapBisectReport{
		Passed:        true,
		RelTol:        opts.RelTol,
		ChainVerified: true,
		FirstBadLayer: -1,
	}

	var maxRoPE float64
	hasRoPE := false

	for _, lk := range keys {
		posList := positionsByLT[lk]
		rels := make([]float64, 0, len(posList))
		var sumRefSq, sumDiffSq, maxAbs float64
		minCos := 2.0
		maxRel := -1.0
		maxPos := posList[0]
		var forcedRefSq, forcedDiffSq float64
		hasForced := false

		for _, p := range posList {
			rk := tapDumpKey{pos: p, layer: lk.layer, tap: lk.tap}
			rv, err := loadTapVector(refFiles[rk])
			if err != nil {
				return nil, err
			}
			cv, err := loadTapVector(candFiles[rk])
			if err != nil {
				return nil, err
			}
			if len(rv) != len(cv) {
				return nil, fmt.Errorf("parity: tap P%04d.L%02d.%s length mismatch (%d vs %d)", p, lk.layer, lk.tap, len(rv), len(cv))
			}
			cols := len(rv)
			rows := 1
			if opts.Cols > 0 && len(rv)%opts.Cols == 0 {
				cols = opts.Cols
				rows = len(rv) / opts.Cols
			}
			tr, err := CompareTensors(rv, cv, rows, cols, TensorOpts{
				RoPETailStart: opts.RoPETailStart,
				RoPETailEnd:   opts.RoPETailEnd,
			})
			if err != nil {
				return nil, err
			}
			if !tr.AllFinite {
				return nil, fmt.Errorf("parity: non-finite values in tap P%04d.L%02d.%s", p, lk.layer, lk.tap)
			}
			rels = append(rels, tr.AggregateRelRMSE)
			if tr.AggregateRelRMSE > maxRel {
				maxRel = tr.AggregateRelRMSE
				maxPos = p
			}
			if tr.AggregateCosine < minCos {
				minCos = tr.AggregateCosine
			}
			if tr.MaxAbsDiff > maxAbs {
				maxAbs = tr.MaxAbsDiff
			}
			for idx := range rv {
				d := cv[idx] - rv[idx]
				sumRefSq += rv[idx] * rv[idx]
				sumDiffSq += d * d
			}
			if tr.RoPEPhase != nil {
				hasRoPE = true
				if tr.RoPEPhase.MaxPhaseRad > maxRoPE {
					maxRoPE = tr.RoPEPhase.MaxPhaseRad
				}
			}

			fk := tapDumpKey{pos: p, layer: lk.layer, tap: lk.tap, forced: true}
			if cf, ok := candFiles[fk]; ok {
				fv, err := loadTapVector(cf)
				if err != nil {
					return nil, err
				}
				if len(fv) == len(rv) {
					hasForced = true
					for idx := range rv {
						d := fv[idx] - rv[idx]
						forcedRefSq += rv[idx] * rv[idx]
						forcedDiffSq += d * d
					}
				}
			}
		}

		var aggRel float64
		if sumRefSq > 0 {
			aggRel = math.Sqrt(sumDiffSq / sumRefSq)
		} else if sumDiffSq > 0 {
			aggRel = math.Inf(1)
		}
		exceeds := false
		if opts.RelTol > 0 {
			exceeds = maxRel > opts.RelTol || aggRel > opts.RelTol
		} else {
			exceeds = maxAbs > 0
		}
		if exceeds {
			rep.Passed = false
			if rep.FirstBadLayer < 0 {
				rep.FirstBadLayer = lk.layer
				rep.FirstBadTap = lk.tap
			}
		}
		var forcedPtr *float64
		if hasForced && forcedRefSq > 0 {
			fr := math.Sqrt(forcedDiffSq / forcedRefSq)
			forcedPtr = &fr
		}
		rep.Entries = append(rep.Entries, TapBisectEntry{
			Layer:            lk.layer,
			Tap:              lk.tap,
			Positions:        posList,
			AggregateRelRMSE: aggRel,
			MedianRelRMSE:    medianFloat64(rels),
			MaxRelRMSE:       maxRel,
			MaxRelRMSEPos:    maxPos,
			MinCosine:        minCos,
			MaxAbsDiff:       maxAbs,
			ForcedRelRMSE:    forcedPtr,
			ExceedsTol:       exceeds,
		})
	}
	if hasRoPE {
		rep.RoPEMaxPhaseRad = &maxRoPE
	}
	return rep, nil
}

func scanTapDir(dir string) (map[tapDumpKey]tapDumpFile, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	out := make(map[tapDumpKey]tapDumpFile)
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		parts := strings.Split(e.Name(), ".")
		if len(parts) != 4 && len(parts) != 5 {
			continue
		}
		if !strings.HasPrefix(parts[0], "P") || !strings.HasPrefix(parts[1], "L") {
			continue
		}
		pos, err1 := strconv.Atoi(parts[0][1:])
		layer, err2 := strconv.Atoi(parts[1][1:])
		if err1 != nil || err2 != nil {
			continue
		}
		forced := false
		ext := parts[3]
		if len(parts) == 5 {
			if parts[3] != "forced" {
				continue
			}
			forced = true
			ext = parts[4]
		}
		dt, err := ParseDType(ext)
		if err != nil {
			continue
		}
		out[tapDumpKey{pos: pos, layer: layer, tap: parts[2], forced: forced}] = tapDumpFile{
			path:  filepath.Join(dir, e.Name()),
			dtype: dt,
		}
	}
	return out, nil
}

func verifyTapChain(dir string, files map[tapDumpKey]tapDumpFile) error {
	for k, inFile := range files {
		if k.forced || k.tap != "in" || k.layer <= 0 {
			continue
		}
		prevOutKey := tapDumpKey{pos: k.pos, layer: k.layer - 1, tap: "out", forced: false}
		prevFile, ok := files[prevOutKey]
		if !ok {
			continue
		}
		inVec, err := loadTapVector(inFile)
		if err != nil {
			return err
		}
		outVec, err := loadTapVector(prevFile)
		if err != nil {
			return err
		}
		if len(inVec) != len(outVec) {
			return fmt.Errorf("parity: %s chain broken at P%04d L%02d.in (%d elems) vs L%02d.out (%d elems)", dir, k.pos, k.layer, len(inVec), k.layer-1, len(outVec))
		}
		for i := range inVec {
			if math.Float64bits(inVec[i]) != math.Float64bits(outVec[i]) {
				return fmt.Errorf("parity: %s chain broken at P%04d: L%02d.in[%d]=%g != L%02d.out[%d]=%g", dir, k.pos, k.layer, i, inVec[i], k.layer-1, i, outVec[i])
			}
		}
	}
	return nil
}

func loadTapVector(f tapDumpFile) ([]float64, error) {
	raw, err := os.ReadFile(f.path)
	if err != nil {
		return nil, err
	}
	var cols int
	switch f.dtype {
	case DTypeF32:
		if len(raw)%4 != 0 || len(raw) == 0 {
			return nil, fmt.Errorf("%s: invalid f32 byte size %d", f.path, len(raw))
		}
		cols = len(raw) / 4
	case DTypeBF16, DTypeF16:
		if len(raw)%2 != 0 || len(raw) == 0 {
			return nil, fmt.Errorf("%s: invalid %s byte size %d", f.path, f.dtype, len(raw))
		}
		cols = len(raw) / 2
	case DTypeFP8E4M3FN:
		if len(raw) == 0 {
			return nil, fmt.Errorf("%s: empty fp8 file", f.path)
		}
		cols = len(raw)
	case DTypeQ8_1:
		if len(raw)%36 != 0 || len(raw) == 0 {
			return nil, fmt.Errorf("%s: invalid q8_1 byte size %d", f.path, len(raw))
		}
		cols = (len(raw) / 36) * 32
	}
	return Decode(raw, f.dtype, 1, cols)
}
