package parity

import (
	"bytes"
	"encoding/json"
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
	return TensorOpts{Atol: 1e-3, Rtol: 1e-3, BOSWarnShare: 0.80, SVDTopK: 5, TopK: 5}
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
	Passed                  bool              `json:"passed"`
	Rows                    int               `json:"rows"`
	Cols                    int               `json:"cols"`
	AllFinite               bool              `json:"all_finite"`
	NonFiniteCount          int               `json:"non_finite_count,omitempty"`
	ZeroNormRows            []int             `json:"zero_norm_rows,omitempty"`
	MaxAbsDiff              float64           `json:"max_abs_diff"`
	RMSE                    float64           `json:"rmse"`
	AggregateRelRMSE        float64           `json:"aggregate_rel_rmse"`
	AggregateCosine         float64           `json:"aggregate_cosine"`
	OutsideFrac             float64           `json:"outside_frac"`
	OutsideCount            int               `json:"outside_count"`
	FirstDiffPos            int               `json:"first_diff_pos"`
	FirstThresholdBreachRow int               `json:"first_threshold_breach_row"`
	FirstArgmaxChangeRow    int               `json:"first_argmax_change_row"`
	Row0RefEnergyShare      float64           `json:"row0_ref_energy_share"`
	Row0ErrEnergyShare      float64           `json:"row0_err_energy_share"`
	DominantRefRow          int               `json:"dominant_ref_row"`
	DominantRefEnergyShare  float64           `json:"dominant_ref_energy_share"`
	DominantErrRow          int               `json:"dominant_err_row"`
	DominantErrEnergyShare  float64           `json:"dominant_err_energy_share"`
	OutlierDominated        bool              `json:"outlier_dominated"`
	Warnings                []string          `json:"warnings,omitempty"`
	AllRows                 RowSummary        `json:"all_rows"`
	NonBOS                  *RowSummary       `json:"non_bos,omitempty"`
	TopDims                 []DimLoading      `json:"top_dims,omitempty"`
	TopDimsCumulativeShare  float64           `json:"top_dims_cumulative_share"`
	Sigma1                  float64           `json:"sigma1"`
	Sigma1EnergyFrac        float64           `json:"sigma1_energy_frac"`
	SVDTopRowLoadings       []RowLoading      `json:"svd_top_row_loadings,omitempty"`
	SVDTopDimLoadings       []DimLoading      `json:"svd_top_dim_loadings,omitempty"`
	Logits                  *LogitSummary     `json:"logits,omitempty"`
	RoPEPhase               *RoPEPhaseSummary `json:"rope_phase,omitempty"`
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
	if (opts.RoPETailEnd > 0 || opts.RoPETailStart > 0) &&
		(opts.RoPETailStart < 0 || opts.RoPETailEnd <= opts.RoPETailStart || opts.RoPETailEnd > cols || (opts.RoPETailEnd-opts.RoPETailStart)%2 != 0) {
		return nil, fmt.Errorf("parity: invalid rope tail [%d:%d) for cols=%d", opts.RoPETailStart, opts.RoPETailEnd, cols)
	}

	bosWarn := opts.BOSWarnShare
	if bosWarn <= 0 {
		bosWarn = 0.80
	}
	svdTop, topK := opts.SVDTopK, opts.TopK
	if svdTop <= 0 {
		svdTop = 5
	}
	if topK <= 0 {
		topK = 5
	}

	rep := &TensorReport{
		Rows:                    rows,
		Cols:                    cols,
		AllFinite:               true,
		FirstDiffPos:            -1,
		FirstThresholdBreachRow: -1,
		FirstArgmaxChangeRow:    -1,
	}
	firstNonFiniteRow := -1
	for i := range elems {
		if !isFinite(ref[i]) || !isFinite(cand[i]) {
			rep.AllFinite = false
			rep.NonFiniteCount++
			if firstNonFiniteRow < 0 {
				firstNonFiniteRow = i / cols
			}
		}
	}
	if !rep.AllFinite {
		rep.FirstDiffPos = firstNonFiniteRow
		rep.FirstThresholdBreachRow = firstNonFiniteRow
		rep.Warnings = append(rep.Warnings, fmt.Sprintf("NON_FINITE: %d non-finite elements (first in row %d)", rep.NonFiniteCount, firstNonFiniteRow))
		return rep, nil
	}

	refRowSq, candRowSq, diffRowSq := make([]float64, rows), make([]float64, rows), make([]float64, rows)
	rowCos, rowRel, rowMaxAbs := make([]float64, rows), make([]float64, rows), make([]float64, rows)
	rowOut, rowZeroMismatch := make([]bool, rows), make([]bool, rows)
	colErrSq, deltas := make([]float64, cols), make([]float64, elems)
	var totalRefSq, totalCandSq, totalDiffSq, totalDot float64
	zeroNormMismatch := false

	for r := range rows {
		base := r * cols
		var rSq, cSq, dSq, dot, rMaxAbs float64
		for c := range cols {
			rv, cv := ref[base+c], cand[base+c]
			d := cv - rv
			deltas[base+c] = d
			ad := math.Abs(d)
			rMaxAbs = max(rMaxAbs, ad)
			rep.MaxAbsDiff = max(rep.MaxAbsDiff, ad)
			if ad > opts.Atol+opts.Rtol*math.Abs(rv) {
				rep.OutsideCount++
				rowOut[r] = true
			}
			rSq += rv * rv
			cSq += cv * cv
			dSq += d * d
			dot += rv * cv
			colErrSq[c] += d * d
		}
		rowMaxAbs[r] = rMaxAbs
		refRowSq[r], candRowSq[r], diffRowSq[r] = rSq, cSq, dSq
		totalRefSq, totalCandSq, totalDiffSq, totalDot = totalRefSq+rSq, totalCandSq+cSq, totalDiffSq+dSq, totalDot+dot

		if rSq == 0 || cSq == 0 {
			rep.ZeroNormRows = append(rep.ZeroNormRows, r)
			if rSq == 0 && cSq == 0 {
				rowCos[r], rowRel[r] = 1.0, 0.0
			} else {
				zeroNormMismatch = true
				rowZeroMismatch[r] = true
				rowCos[r] = 0.0
				rowRel[r] = relRMSE(dSq, rSq)
			}
		} else {
			rowCos[r] = dot / (math.Sqrt(rSq) * math.Sqrt(cSq))
			rowRel[r] = math.Sqrt(dSq / rSq)
		}
	}

	rep.RMSE = math.Sqrt(totalDiffSq / float64(elems))
	rep.OutsideFrac = float64(rep.OutsideCount) / float64(elems)
	rep.AggregateRelRMSE = relRMSE(totalDiffSq, totalRefSq)
	if totalRefSq > 0 && totalCandSq > 0 {
		rep.AggregateCosine = totalDot / (math.Sqrt(totalRefSq) * math.Sqrt(totalCandSq))
	} else if totalRefSq == 0 && totalCandSq == 0 {
		rep.AggregateCosine = 1.0
	}

	if totalRefSq > 0 {
		rep.Row0RefEnergyShare = refRowSq[0] / totalRefSq
		for r, v := range refRowSq {
			sh := v / totalRefSq
			if sh > rep.DominantRefEnergyShare {
				rep.DominantRefRow, rep.DominantRefEnergyShare = r, sh
			}
			if rows > 1 && sh > bosWarn {
				rep.OutlierDominated = true
				rep.Warnings = append(rep.Warnings, fmt.Sprintf("OUTLIER_DOMINATED: row %d carries %.1f%% of ref Frobenius energy", r, sh*100.0))
			}
		}
	}
	if totalDiffSq > 0 {
		rep.Row0ErrEnergyShare = diffRowSq[0] / totalDiffSq
		for r, v := range diffRowSq {
			if sh := v / totalDiffSq; sh > rep.DominantErrEnergyShare {
				rep.DominantErrRow, rep.DominantErrEnergyShare = r, sh
			}
		}
	}

	rep.AllRows = summarizeRows(rowRel, rowCos, refRowSq, diffRowSq, 0)
	if rows > 1 {
		nb := summarizeRows(rowRel[1:], rowCos[1:], refRowSq[1:], diffRowSq[1:], 1)
		rep.NonBOS = &nb
	}

	// Per-dim column attribution.
	kDims := min(svdTop, cols)
	dimOrder := argsortDesc(cols, func(i int) float64 { return colErrSq[i] })
	rep.TopDims = make([]DimLoading, 0, kDims)
	var cumShare float64
	for _, j := range dimOrder[:kDims] {
		var sh float64
		if totalDiffSq > 0 {
			sh = colErrSq[j] / totalDiffSq
		}
		cumShare += sh
		rep.TopDims = append(rep.TopDims, DimLoading{Dim: j, EnergyShare: sh, RMSE: math.Sqrt(colErrSq[j] / float64(rows))})
	}
	rep.TopDimsCumulativeShare = min(1.0, cumShare)

	// Deterministic rank-1 SVD via power iteration on Δ.
	if totalDiffSq > 0 {
		sigma1, uVec, vVec := rank1SVD(deltas, rows, cols, rep.DominantErrRow)
		rep.Sigma1 = sigma1
		rep.Sigma1EnergyFrac = min(1.0, (sigma1*sigma1)/totalDiffSq)
		for _, r := range argsortDesc(rows, func(i int) float64 { return math.Abs(uVec[i]) })[:min(svdTop, rows)] {
			rep.SVDTopRowLoadings = append(rep.SVDTopRowLoadings, RowLoading{Row: r, EnergyShare: diffRowSq[r] / totalDiffSq, Loading: uVec[r]})
		}
		for _, j := range argsortDesc(cols, func(i int) float64 { return math.Abs(vVec[i]) })[:kDims] {
			rep.SVDTopDimLoadings = append(rep.SVDTopDimLoadings, DimLoading{Dim: j, EnergyShare: colErrSq[j] / totalDiffSq, Loading: vVec[j]})
		}
	}

	if opts.RoPETailEnd > opts.RoPETailStart {
		rp, err := computeRoPEPhase(ref, cand, rows, cols, opts.RoPETailStart, opts.RoPETailEnd)
		if err != nil {
			return nil, err
		}
		rep.RoPEPhase = rp
	}
	var rowKLs []float64
	if opts.Logits {
		ls, kls, err := computeLogitSummary(ref, cand, rows, cols, topK, opts.ExcludeIDs)
		if err != nil {
			return nil, err
		}
		rep.Logits = ls
		rep.FirstArgmaxChangeRow = ls.FirstMismatchRow
		rowKLs = kls
	}

	hasNumericGate := opts.RelTol > 0 || opts.CosineMin > 0 || opts.MaxAbsMax > 0 || (opts.Logits && opts.MaxKL > 0)
	for r := range rows {
		breach := rowZeroMismatch[r]
		if hasNumericGate {
			if opts.RelTol > 0 && rowRel[r] > opts.RelTol {
				breach = true
			}
			if opts.CosineMin > 0 && rowCos[r] < opts.CosineMin {
				breach = true
			}
			if opts.MaxAbsMax > 0 && rowMaxAbs[r] > opts.MaxAbsMax {
				breach = true
			}
			if opts.Logits && opts.MaxKL > 0 && rowKLs[r] > opts.MaxKL {
				breach = true
			}
		} else if !opts.Logits && rowOut[r] {
			breach = true
		}
		if breach {
			rep.FirstThresholdBreachRow = r
			break
		}
	}
	switch {
	case rep.FirstThresholdBreachRow >= 0 && rep.FirstArgmaxChangeRow >= 0:
		rep.FirstDiffPos = min(rep.FirstThresholdBreachRow, rep.FirstArgmaxChangeRow)
	case rep.FirstArgmaxChangeRow >= 0:
		rep.FirstDiffPos = rep.FirstArgmaxChangeRow
	default:
		rep.FirstDiffPos = rep.FirstThresholdBreachRow
	}

	pass := !zeroNormMismatch
	hasCustomGate := opts.RelTol > 0 || opts.CosineMin > 0 || opts.MaxAbsMax > 0 || opts.MaxKL > 0
	if opts.RelTol > 0 && (rep.AggregateRelRMSE > opts.RelTol || (rep.NonBOS != nil && rep.NonBOS.MaxRelRMSE > opts.RelTol)) {
		pass = false
	}
	if (opts.CosineMin > 0 && rep.AllRows.MinCosine < opts.CosineMin) || (opts.MaxAbsMax > 0 && rep.MaxAbsDiff > opts.MaxAbsMax) {
		pass = false
	}
	if opts.Logits {
		if rep.Logits.TokenAgree != rep.Logits.TokenTotal || (opts.MaxKL > 0 && rep.Logits.MaxKL > opts.MaxKL) {
			pass = false
		}
	} else if !hasCustomGate && rep.OutsideCount > 0 {
		pass = false
	}
	rep.Passed = pass
	return rep, nil
}

func relRMSE(diffSq, refSq float64) float64 {
	if refSq > 0 {
		return math.Sqrt(diffSq / refSq)
	}
	if diffSq > 0 {
		return math.Inf(1)
	}
	return 0
}

func argsortDesc(n int, score func(int) float64) []int {
	ord := make([]int, n)
	for i := range ord {
		ord[i] = i
	}
	sort.Slice(ord, func(a, b int) bool {
		sa, sb := score(ord[a]), score(ord[b])
		if sa != sb {
			return sa > sb
		}
		return ord[a] < ord[b]
	})
	return ord
}

func summarizeRows(rel, cos, refSq, diffSq []float64, rowOffset int) RowSummary {
	var sumRef, sumDiff float64
	maxRel, maxRelRow := -1.0, rowOffset
	minCos, minCosRow := 2.0, rowOffset
	for i := range rel {
		sumRef += refSq[i]
		sumDiff += diffSq[i]
		if rel[i] > maxRel {
			maxRel, maxRelRow = rel[i], i+rowOffset
		}
		if cos[i] < minCos {
			minCos, minCosRow = cos[i], i+rowOffset
		}
	}
	return RowSummary{
		RowCount: len(rel), AggregateRelRMSE: relRMSE(sumDiff, sumRef),
		MedianRelRMSE: medianFloat64(rel), P99RelRMSE: quantileFloat64(rel, 0.99),
		MaxRelRMSE: maxRel, MaxRelRMSERow: maxRelRow,
		MinCosine: minCos, MinCosineRow: minCosRow, MedianCosine: medianFloat64(cos),
	}
}

func medianFloat64(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	cp := slices.Clone(xs)
	slices.Sort(cp)
	if len(cp)%2 == 1 {
		return cp[len(cp)/2]
	}
	return 0.5 * (cp[len(cp)/2-1] + cp[len(cp)/2])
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
	lo, hi := int(math.Floor(pos)), int(math.Ceil(pos))
	if lo == hi {
		return cp[lo]
	}
	frac := pos - float64(lo)
	return cp[lo]*(1-frac) + cp[hi]*frac
}

func rank1SVD(deltas []float64, rows, cols, initRow int) (float64, []float64, []float64) {
	v, u, vNext := make([]float64, cols), make([]float64, rows), make([]float64, cols)
	matVec := func() float64 {
		var normSq float64
		for i := range rows {
			rBase, sum := i*cols, 0.0
			for j := range cols {
				sum += deltas[rBase+j] * v[j]
			}
			u[i] = sum
			normSq += sum * sum
		}
		return normSq
	}
	scale := func(xs []float64, inv float64) {
		for i := range xs {
			xs[i] *= inv
		}
	}

	var vNormSq float64
	for j := range cols {
		v[j] = deltas[initRow*cols+j]
		vNormSq += v[j] * v[j]
	}
	if vNormSq == 0 {
		return 0, u, v
	}
	scale(v, 1.0/math.Sqrt(vNormSq))

	var sigma float64
	for range 64 {
		uNormSq := matVec()
		if uNormSq == 0 {
			break
		}
		scale(u, 1.0/math.Sqrt(uNormSq))
		clear(vNext)
		for i := range rows {
			rBase, ui := i*cols, u[i]
			for j := range cols {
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
			d1, d2 := vNext[j]-v[j], vNext[j]+v[j]
			diffSq += d1 * d1
			sumSq += d2 * d2
			v[j] = vNext[j]
		}
		if min(diffSq, sumSq) < 1e-26 {
			break
		}
	}
	if uNormSq := matVec(); uNormSq > 0 {
		sigma = math.Sqrt(uNormSq)
		scale(u, 1.0/sigma)
	}
	maxJ := 0
	for j, x := range v {
		if math.Abs(x) > math.Abs(v[maxJ]) {
			maxJ = j
		}
	}
	if v[maxJ] < 0 {
		scale(v, -1)
		scale(u, -1)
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
	sortBest := func() {
		sort.Slice(best, func(i, j int) bool { return logitBetter(best[i].Logit, best[i].ID, best[j].Logit, best[j].ID) })
	}
	for id, val := range row {
		if excluded[id] {
			continue
		}
		if len(best) < k {
			best = append(best, TokenLogit{ID: id, Logit: val})
			if len(best) == k {
				sortBest()
			}
		} else if logitBetter(val, id, best[k-1].Logit, best[k-1].ID) {
			best[k-1] = TokenLogit{ID: id, Logit: val}
			for m := k - 1; m > 0 && logitBetter(best[m].Logit, best[m].ID, best[m-1].Logit, best[m-1].ID); m-- {
				best[m], best[m-1] = best[m-1], best[m]
			}
		}
	}
	if len(best) < k {
		sortBest()
	}
	return best
}

func canonicalRank1Based(row []float64, targetID int, excluded map[int]bool) int {
	tv, better := row[targetID], 0
	for id, v := range row {
		if id != targetID && !excluded[id] && logitBetter(v, id, tv, targetID) {
			better++
		}
	}
	return better + 1
}

func rowKL(refRow, candRow []float64, excluded map[int]bool) float64 {
	maxRef, maxCand := math.Inf(-1), math.Inf(-1)
	for id := range refRow {
		if !excluded[id] {
			maxRef, maxCand = max(maxRef, refRow[id]), max(maxCand, candRow[id])
		}
	}
	var sumExpRef, sumExpCand float64
	for id := range refRow {
		if !excluded[id] {
			sumExpRef += math.Exp(refRow[id] - maxRef)
			sumExpCand += math.Exp(candRow[id] - maxCand)
		}
	}
	logZRef, logZCand := maxRef+math.Log(sumExpRef), maxCand+math.Log(sumExpCand)
	var kl float64
	for id := range refRow {
		if !excluded[id] {
			lpRef, lpCand := refRow[id]-logZRef, candRow[id]-logZCand
			if p := math.Exp(lpRef); p > 0 {
				kl += p * (lpRef - lpCand)
			}
		}
	}
	if kl < 0 && kl > -1e-14 {
		return 0
	}
	return kl
}

func computeLogitSummary(ref, cand []float64, rows, cols, topK int, excludeList []int) (*LogitSummary, []float64, error) {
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
		return nil, nil, fmt.Errorf("parity: all %d vocabulary tokens excluded", cols)
	}
	effK := min(topK, activeCols)
	ls := &LogitSummary{TopK: effK, ExcludedIDs: cleanExcluded, TokenTotal: rows, FirstMismatchRow: -1}

	var sumKL, sumOverlap float64
	maxKL, maxKLRow := -1.0, 0
	details := make([]RowLogitDetail, rows)
	rowKLs := make([]float64, rows)

	for r := range rows {
		rRow, cRow := ref[r*cols:(r+1)*cols], cand[r*cols:(r+1)*cols]
		rTop, cTop := topKRow(rRow, max(effK, 2), excluded), topKRow(cRow, max(effK, 2), excluded)
		if rTop[0].ID == cTop[0].ID {
			ls.TokenAgree++
		} else {
			ls.MismatchRows = append(ls.MismatchRows, r)
			if ls.FirstMismatchRow < 0 {
				ls.FirstMismatchRow = r
			}
		}
		rK, cK := rTop[:effK], cTop[:effK]
		sameOrder, rSet := true, make(map[int]bool, effK)
		for idx := range effK {
			if rK[idx].ID != cK[idx].ID {
				sameOrder = false
			}
			rSet[rK[idx].ID] = true
		}
		overlap := 0
		for idx := range effK {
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
		rowKLs[r] = kl
		sumKL += kl
		if kl > maxKL {
			maxKL, maxKLRow = kl, r
		}
		details[r] = RowLogitDetail{
			Row: r, RefTopK: slices.Clone(rK), CandTopK: slices.Clone(cK),
			RefMargin12: refMargin, CandMargin12: candMargin,
			CandRankOfRefTop1: canonicalRank1Based(cRow, rTop[0].ID, excluded),
			RefRankOfCandTop1: canonicalRank1Based(rRow, cTop[0].ID, excluded),
			KL:                kl,
		}
	}
	ls.TopKMeanOverlap, ls.MeanKL, ls.MaxKL, ls.MaxKLRow, ls.LastRowKL = sumOverlap/float64(rows), sumKL/float64(rows), maxKL, maxKLRow, details[rows-1].KL
	worst, last := details[maxKLRow], details[rows-1]
	ls.WorstRow, ls.LastRow = &worst, &last
	return ls, rowKLs, nil
}

func computeRoPEPhase(ref, cand []float64, rows, cols, start, end int) (*RoPEPhaseSummary, error) {
	pairs := (end - start) / 2
	angles := make([]float64, pairs)
	maxRad, maxPair := -1.0, 0
	for m := range pairs {
		c0, c1 := start+2*m, start+2*m+1
		var reSum, imSum float64
		for r := range rows {
			base := r * cols
			xr, xi, yr, yi := ref[base+c0], ref[base+c1], cand[base+c0], cand[base+c1]
			reSum += xr*yr + xi*yi
			imSum += xr*yi - xi*yr
		}
		if reSum == 0 && imSum == 0 {
			return nil, fmt.Errorf("parity: zero complex correlation on RoPE pair %d (cols %d,%d)", m, c0, c1)
		}
		ang := math.Abs(math.Atan2(imSum, reSum))
		angles[m] = ang
		if ang > maxRad {
			maxRad, maxPair = ang, m
		}
	}
	return &RoPEPhaseSummary{StartCol: start, EndCol: end, Pairs: pairs, MedianPhaseRad: medianFloat64(angles), MaxPhaseRad: maxRad, MaxPhasePair: maxPair}, nil
}

// TapFileSpec maps one producer tap filename to its logical coordinates and storage dtype.
type TapFileSpec struct {
	Position int    `json:"position"`
	Layer    int    `json:"layer"`
	Tap      string `json:"tap"`
	DType    DType  `json:"dtype"`
	Forced   bool   `json:"forced,omitempty"`
}

// TapDirMap maps producer tap filenames in refDir and candDir to logical
// (position, layer, tap, dtype) coordinates. In JSON, either a flat object
// mapping filename -> TapFileSpec (applied to both ref and cand directories) or
// an object with "ref" and "cand" filename maps is accepted.
type TapDirMap struct {
	Ref  map[string]TapFileSpec `json:"ref,omitempty"`
	Cand map[string]TapFileSpec `json:"cand,omitempty"`
}

// LoadTapDirMap reads and validates a JSON tap-map file from path.
func LoadTapDirMap(path string) (*TapDirMap, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("parity: read tap map %q: %w", path, err)
	}
	m, err := ParseTapDirMap(raw)
	if err != nil {
		return nil, fmt.Errorf("parity: parse tap map %q: %w", path, err)
	}
	return m, nil
}

// ParseTapDirMap parses and validates a JSON tap-map document.
func ParseTapDirMap(data []byte) (*TapDirMap, error) {
	var rawTop map[string]json.RawMessage
	if err := json.Unmarshal(data, &rawTop); err != nil {
		return nil, fmt.Errorf("invalid JSON object: %w", err)
	}
	if len(rawTop) == 0 {
		return nil, fmt.Errorf("tap map is empty")
	}
	isSplit := len(rawTop) <= 2
	for k, v := range rawTop {
		if k != "ref" && k != "cand" {
			isSplit = false
			break
		}
		var probe map[string]json.RawMessage
		if err := json.Unmarshal(v, &probe); err != nil {
			isSplit = false
			break
		}
		if _, hasTap := probe["tap"]; hasTap {
			if _, hasDType := probe["dtype"]; hasDType {
				isSplit = false
				break
			}
		}
	}

	var out TapDirMap
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if isSplit {
		if err := dec.Decode(&out); err != nil {
			return nil, err
		}
	} else {
		var flat map[string]TapFileSpec
		if err := dec.Decode(&flat); err != nil {
			return nil, err
		}
		out.Ref = flat
		out.Cand = flat
	}
	if err := validateTapSpecMap("ref", out.Ref); err != nil {
		return nil, err
	}
	if err := validateTapSpecMap("cand", out.Cand); err != nil {
		return nil, err
	}
	if len(out.Ref) == 0 && len(out.Cand) == 0 {
		return nil, fmt.Errorf("tap map has no entries")
	}
	return &out, nil
}

func validateTapSpecMap(side string, m map[string]TapFileSpec) error {
	for name, spec := range m {
		if strings.TrimSpace(name) == "" {
			return fmt.Errorf("%s: empty filename key", side)
		}
		if spec.Position < 0 {
			return fmt.Errorf("%s %q: negative position %d", side, name, spec.Position)
		}
		if spec.Layer < 0 {
			return fmt.Errorf("%s %q: negative layer %d", side, name, spec.Layer)
		}
		tap := strings.TrimSpace(spec.Tap)
		if tap == "" {
			return fmt.Errorf("%s %q: missing tap name", side, name)
		}
		dt, err := ParseDType(string(spec.DType))
		if err != nil {
			return fmt.Errorf("%s %q: %w", side, name, err)
		}
		spec.Tap = tap
		spec.DType = dt
		m[name] = spec
	}
	return nil
}

// TapBisectOpts configures directory-level P<pos>.L<layer>.<tap>.<dtype> chain bisection.
type TapBisectOpts struct {
	Cols          int     // optional column width (0 = 1D vector per tap dump)
	Atol          float64 // elementwise absolute tolerance (active when CheckElemTol or Atol/Rtol > 0)
	Rtol          float64 // elementwise relative tolerance (active when CheckElemTol or Atol/Rtol > 0)
	CheckElemTol  bool    // enforce elementwise |cand-ref| <= Atol + Rtol*|ref| on every tap
	RelTol        float64 // optional relative RMSE threshold (>0)
	CosineMin     float64 // optional minimum cosine threshold (>0)
	MaxAbsMax     float64 // optional maximum absolute diff threshold (>0)
	RoPETailStart int
	RoPETailEnd   int
	AllowPartial  bool       // opt-in partial comparison when ref keys are missing on cand (non-qualifying)
	TapMap        *TapDirMap // optional explicit producer filename -> (position, layer, tap, dtype) map
}

// TapBisectEntry summarizes comparison metrics for one (layer, tap) across all dumped positions.
type TapBisectEntry struct {
	Layer            int      `json:"layer"`
	Tap              string   `json:"tap"`
	Positions        []int    `json:"positions"`
	FirstBadPos      int      `json:"first_bad_pos"`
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
	Passed            bool             `json:"passed"`
	Partial           bool             `json:"partial"`
	RelTol            float64          `json:"rel_tol"`
	CosineMin         float64          `json:"cos_min,omitempty"`
	MaxAbsMax         float64          `json:"max_abs,omitempty"`
	RefCount          int              `json:"ref_count"`
	CandCount         int              `json:"cand_count"`
	MatchedCount      int              `json:"matched_count"`
	VerifiedEdgeCount int              `json:"verified_edge_count"`
	ChainVerified     bool             `json:"chain_verified"`
	MissingRefKeys    []string         `json:"missing_ref_keys,omitempty"`
	ExtraCandKeys     []string         `json:"extra_cand_keys,omitempty"`
	FirstBadPos       int              `json:"first_bad_pos"`
	FirstBadLayer     int              `json:"first_bad_layer"`
	FirstBadTap       string           `json:"first_bad_tap,omitempty"`
	Entries           []TapBisectEntry `json:"entries"`
	RoPEMaxPhaseRad   *float64         `json:"rope_max_phase_rad,omitempty"`
}

var canonicalTapOrder = map[string]int{
	"in": 0, "hc_attn_pre": 1, "attn_norm": 2, "Qraw": 3, "KVraw": 4,
	"KVnorm": 5, "Qcur": 6, "KVrope": 7, "KVcur": 8, "heads": 9,
	"heads_post": 10, "attn_low": 11, "attn_out": 12, "after_attn": 13,
	"ffn_norm": 14, "out": 15,
}

type tapDumpKey struct {
	pos, layer int
	tap        string
	forced     bool
}

func (k tapDumpKey) String() string {
	return fmt.Sprintf("P%04d.L%02d.%s", k.pos, k.layer, k.tap)
}

type tapEdge struct {
	pos, layer int
}

type tapDumpFile struct {
	path  string
	dtype DType
}

func compareTapOrder(aLayer int, aTap string, bLayer int, bTap string) int {
	if aLayer != bLayer {
		if aLayer < bLayer {
			return -1
		}
		return 1
	}
	oi, oki := canonicalTapOrder[aTap]
	oj, okj := canonicalTapOrder[bTap]
	if oki != okj {
		if oki {
			return -1
		}
		return 1
	}
	if oki {
		if oi < oj {
			return -1
		}
		if oi > oj {
			return 1
		}
		return 0
	}
	return strings.Compare(aTap, bTap)
}

func formatSortedTapKeys(ks []tapDumpKey) []string {
	if len(ks) == 0 {
		return nil
	}
	sort.Slice(ks, func(i, j int) bool {
		if c := compareTapOrder(ks[i].layer, ks[i].tap, ks[j].layer, ks[j].tap); c != 0 {
			return c < 0
		}
		return ks[i].pos < ks[j].pos
	})
	out := make([]string, len(ks))
	for i, k := range ks {
		out[i] = k.String()
	}
	return out
}

// CompareTapDirs walks P<pos>.L<layer>.<tap>[.forced].<dtype> (or opts.TapMap)
// files in refDir and candDir, verifies in[L] == out[L-1] continuity, requires
// full coverage of reference taps unless opts.AllowPartial is set, and enforces
// all configured numerical thresholds on every matched tap.
func CompareTapDirs(refDir, candDir string, opts TapBisectOpts) (*TapBisectReport, error) {
	if opts.Cols < 0 || opts.Atol < 0 || opts.Rtol < 0 || opts.RelTol < 0 || opts.MaxAbsMax < 0 || opts.CosineMin < 0 || opts.CosineMin > 1 {
		return nil, fmt.Errorf("parity: invalid tap-dir options (cols=%d atol=%g rtol=%g rel_tol=%g cos_min=%g max_abs=%g)",
			opts.Cols, opts.Atol, opts.Rtol, opts.RelTol, opts.CosineMin, opts.MaxAbsMax)
	}
	var refMap, candMap map[string]TapFileSpec
	if opts.TapMap != nil {
		if err := validateTapSpecMap("ref", opts.TapMap.Ref); err != nil {
			return nil, fmt.Errorf("parity: invalid tap map: %w", err)
		}
		if err := validateTapSpecMap("cand", opts.TapMap.Cand); err != nil {
			return nil, fmt.Errorf("parity: invalid tap map: %w", err)
		}
		refMap, candMap = opts.TapMap.Ref, opts.TapMap.Cand
	}
	refFiles, err := scanTapDir(refDir, refMap)
	if err != nil {
		return nil, err
	}
	candFiles, err := scanTapDir(candDir, candMap)
	if err != nil {
		return nil, err
	}
	if len(refFiles) == 0 || len(candFiles) == 0 {
		if opts.TapMap != nil {
			return nil, fmt.Errorf("parity: tap dirs must contain P<pos>.L<layer>.<tap>.<dtype> or tap-map files (ref=%d, cand=%d)", len(refFiles), len(candFiles))
		}
		return nil, fmt.Errorf("parity: tap dirs must contain P<pos>.L<layer>.<tap>.<dtype> files (ref=%d, cand=%d)", len(refFiles), len(candFiles))
	}
	refEdges, err := verifyTapChain(refDir, refFiles)
	if err != nil {
		return nil, err
	}
	candEdges, err := verifyTapChain(candDir, candFiles)
	if err != nil {
		return nil, err
	}
	verifiedEdgeCount := 0
	for e := range refEdges {
		if candEdges[e] {
			verifiedEdgeCount++
		}
	}

	type ltKey struct {
		layer int
		tap   string
	}
	positionsByLT := make(map[ltKey][]int)
	var missingRef, extraCand []tapDumpKey
	var refCount, candCount, matchedCount int
	for k := range refFiles {
		if k.forced {
			continue
		}
		refCount++
		if _, ok := candFiles[k]; ok {
			matchedCount++
			lk := ltKey{k.layer, k.tap}
			positionsByLT[lk] = append(positionsByLT[lk], k.pos)
		} else {
			missingRef = append(missingRef, k)
		}
	}
	for k := range candFiles {
		if k.forced {
			continue
		}
		candCount++
		if _, ok := refFiles[k]; !ok {
			extraCand = append(extraCand, k)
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
		return compareTapOrder(keys[i].layer, keys[i].tap, keys[j].layer, keys[j].tap) < 0
	})

	missingRefKeys := formatSortedTapKeys(missingRef)
	extraCandKeys := formatSortedTapKeys(extraCand)

	rep := &TapBisectReport{
		Passed:            true,
		Partial:           opts.AllowPartial,
		RelTol:            opts.RelTol,
		CosineMin:         opts.CosineMin,
		MaxAbsMax:         opts.MaxAbsMax,
		RefCount:          refCount,
		CandCount:         candCount,
		MatchedCount:      matchedCount,
		VerifiedEdgeCount: verifiedEdgeCount,
		ChainVerified:     false,
		MissingRefKeys:    missingRefKeys,
		ExtraCandKeys:     extraCandKeys,
		FirstBadPos:       -1,
		FirstBadLayer:     -1,
	}
	if len(missingRefKeys) > 0 && !opts.AllowPartial {
		rep.Passed = false
	}

	elemCheck := opts.CheckElemTol || opts.Atol > 0 || opts.Rtol > 0
	hasAnyGate := opts.RelTol > 0 || opts.CosineMin > 0 || opts.MaxAbsMax > 0 || elemCheck

	var maxRoPE float64
	hasRoPE := false

	for _, lk := range keys {
		posList := positionsByLT[lk]
		rels := make([]float64, 0, len(posList))
		var sumRefSq, sumDiffSq, maxAbs, forcedRefSq, forcedDiffSq float64
		minCos, maxRel, maxPos, hasForced := 2.0, -1.0, posList[0], false
		entryFirstBadPos := -1
		entryPosExceeds := false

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
			rows, cols := 1, len(rv)
			if opts.Cols > 0 && len(rv)%opts.Cols == 0 {
				rows, cols = len(rv)/opts.Cols, opts.Cols
			}
			tr, err := CompareTensors(rv, cv, rows, cols, TensorOpts{
				Atol:          opts.Atol,
				Rtol:          opts.Rtol,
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
				maxRel, maxPos = tr.AggregateRelRMSE, p
			}
			tapMinCos := min(tr.AggregateCosine, tr.AllRows.MinCosine)
			minCos, maxAbs = min(minCos, tapMinCos), max(maxAbs, tr.MaxAbsDiff)

			posExceeds := false
			if !hasAnyGate {
				posExceeds = tr.MaxAbsDiff > 0
			} else {
				if opts.RelTol > 0 && tr.AggregateRelRMSE > opts.RelTol {
					posExceeds = true
				}
				if opts.MaxAbsMax > 0 && tr.MaxAbsDiff > opts.MaxAbsMax {
					posExceeds = true
				}
				if opts.CosineMin > 0 && tapMinCos < opts.CosineMin {
					posExceeds = true
				}
				if elemCheck && tr.OutsideCount > 0 {
					posExceeds = true
				}
			}
			if posExceeds {
				entryPosExceeds = true
				if entryFirstBadPos < 0 {
					entryFirstBadPos = p
				}
			}

			for idx := range rv {
				d := cv[idx] - rv[idx]
				sumRefSq += rv[idx] * rv[idx]
				sumDiffSq += d * d
			}
			if tr.RoPEPhase != nil {
				hasRoPE, maxRoPE = true, max(maxRoPE, tr.RoPEPhase.MaxPhaseRad)
			}
			if cf, ok := candFiles[tapDumpKey{pos: p, layer: lk.layer, tap: lk.tap, forced: true}]; ok {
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

		aggRel := relRMSE(sumDiffSq, sumRefSq)
		exceeds := entryPosExceeds
		if !hasAnyGate && maxAbs > 0 {
			exceeds = true
		}
		if opts.RelTol > 0 && (maxRel > opts.RelTol || aggRel > opts.RelTol) {
			exceeds = true
		}
		if opts.MaxAbsMax > 0 && maxAbs > opts.MaxAbsMax {
			exceeds = true
		}
		if opts.CosineMin > 0 && minCos < opts.CosineMin {
			exceeds = true
		}
		if exceeds {
			if entryFirstBadPos < 0 {
				entryFirstBadPos = maxPos
			}
			rep.Passed = false
			if rep.FirstBadLayer < 0 {
				rep.FirstBadPos, rep.FirstBadLayer, rep.FirstBadTap = entryFirstBadPos, lk.layer, lk.tap
			}
		}
		var forcedPtr *float64
		if hasForced && forcedRefSq > 0 {
			fr := math.Sqrt(forcedDiffSq / forcedRefSq)
			forcedPtr = &fr
		}
		rep.Entries = append(rep.Entries, TapBisectEntry{
			Layer: lk.layer, Tap: lk.tap, Positions: posList, FirstBadPos: entryFirstBadPos,
			AggregateRelRMSE: aggRel, MedianRelRMSE: medianFloat64(rels),
			MaxRelRMSE: maxRel, MaxRelRMSEPos: maxPos, MinCosine: minCos, MaxAbsDiff: maxAbs,
			ForcedRelRMSE: forcedPtr, ExceedsTol: exceeds,
		})
	}
	if hasRoPE {
		rep.RoPEMaxPhaseRad = &maxRoPE
	}
	rep.ChainVerified = rep.Passed && !rep.Partial && len(rep.MissingRefKeys) == 0 && rep.VerifiedEdgeCount > 0
	return rep, nil
}

func scanTapDir(dir string, tapMap map[string]TapFileSpec) (map[tapDumpKey]tapDumpFile, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	out := make(map[tapDumpKey]tapDumpFile)
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		name := e.Name()
		if spec, ok := tapMap[name]; ok {
			k := tapDumpKey{pos: spec.Position, layer: spec.Layer, tap: spec.Tap, forced: spec.Forced}
			if prev, dup := out[k]; dup {
				return nil, fmt.Errorf("parity: duplicate tap key %s in %s (%s and %s)", k, dir, filepath.Base(prev.path), name)
			}
			out[k] = tapDumpFile{path: filepath.Join(dir, name), dtype: spec.DType}
			continue
		}
		parts := strings.Split(name, ".")
		if (len(parts) != 4 && len(parts) != 5) || !strings.HasPrefix(parts[0], "P") || !strings.HasPrefix(parts[1], "L") {
			continue
		}
		pos, err1 := strconv.Atoi(parts[0][1:])
		layer, err2 := strconv.Atoi(parts[1][1:])
		if err1 != nil || err2 != nil || pos < 0 || layer < 0 {
			continue
		}
		forced, ext := false, parts[3]
		if len(parts) == 5 {
			if parts[3] != "forced" {
				continue
			}
			forced, ext = true, parts[4]
		}
		if dt, err := ParseDType(ext); err == nil {
			k := tapDumpKey{pos: pos, layer: layer, tap: parts[2], forced: forced}
			if prev, dup := out[k]; dup {
				return nil, fmt.Errorf("parity: duplicate tap key %s in %s (%s and %s)", k, dir, filepath.Base(prev.path), name)
			}
			out[k] = tapDumpFile{path: filepath.Join(dir, name), dtype: dt}
		}
	}
	return out, nil
}

func verifyTapChain(dir string, files map[tapDumpKey]tapDumpFile) (map[tapEdge]bool, error) {
	edges := make(map[tapEdge]bool)
	for k, inFile := range files {
		if k.forced || k.tap != "in" || k.layer <= 0 {
			continue
		}
		prevFile, ok := files[tapDumpKey{pos: k.pos, layer: k.layer - 1, tap: "out"}]
		if !ok {
			continue
		}
		inVec, err := loadTapVector(inFile)
		if err != nil {
			return nil, err
		}
		outVec, err := loadTapVector(prevFile)
		if err != nil {
			return nil, err
		}
		if len(inVec) != len(outVec) {
			return nil, fmt.Errorf("parity: %s chain broken at P%04d L%02d.in (%d elems) vs L%02d.out (%d elems)", dir, k.pos, k.layer, len(inVec), k.layer-1, len(outVec))
		}
		for i := range inVec {
			if math.Float64bits(inVec[i]) != math.Float64bits(outVec[i]) {
				return nil, fmt.Errorf("parity: %s chain broken at P%04d: L%02d.in[%d]=%g != L%02d.out[%d]=%g", dir, k.pos, k.layer, i, inVec[i], k.layer-1, i, outVec[i])
			}
		}
		edges[tapEdge{pos: k.pos, layer: k.layer}] = true
	}
	return edges, nil
}

func loadTapVector(f tapDumpFile) ([]float64, error) {
	raw, err := os.ReadFile(f.path)
	if err != nil {
		return nil, err
	}
	if len(raw) == 0 {
		return nil, fmt.Errorf("%s: empty %s file", f.path, f.dtype)
	}
	var cols int
	switch f.dtype {
	case DTypeF32:
		if len(raw)%4 != 0 {
			return nil, fmt.Errorf("%s: invalid f32 byte size %d", f.path, len(raw))
		}
		cols = len(raw) / 4
	case DTypeBF16, DTypeF16:
		if len(raw)%2 != 0 {
			return nil, fmt.Errorf("%s: invalid %s byte size %d", f.path, f.dtype, len(raw))
		}
		cols = len(raw) / 2
	case DTypeFP8E4M3FN:
		cols = len(raw)
	case DTypeQ8_1:
		if len(raw)%36 != 0 {
			return nil, fmt.Errorf("%s: invalid q8_1 byte size %d", f.path, len(raw))
		}
		cols = (len(raw) / 36) * 32
	default:
		return nil, fmt.Errorf("%s: unsupported dtype %q", f.path, f.dtype)
	}
	return Decode(raw, f.dtype, 1, cols)
}
