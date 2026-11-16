package egservecmd

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"slices"
	"strings"
)

// CostModelWeights holds the six weights of the e-graph extraction cost
// model, one per cost term: HBM traffic, L2 residency, shared-memory bank
// conflicts, register spills, scoreboard waits and barrier synchronization.
type CostModelWeights struct {
	HBMBandwidthWeight   float64 `json:"hbm_bandwidth_weight"`
	L2ResidencyWeight    float64 `json:"l2_residency_weight"`
	SharedBankPenalty    float64 `json:"shared_bank_penalty"`
	RegSpillPenalty      float64 `json:"reg_spill_penalty"`
	ScoreboardWaitWeight float64 `json:"scoreboard_wait_weight"`
	BarrierSyncWeight    float64 `json:"barrier_sync_weight"`
}

// CalibrationSample pairs one candidate's cost terms with its measured
// latency. Features are in microseconds, in [CostModelWeights] field order,
// so that the unit-weight prediction is their sum.
type CalibrationSample struct {
	Iteration         int        `json:"iteration"`
	Phase             string     `json:"phase,omitempty"`
	Features          [6]float64 `json:"features"`
	MeasuredLatencyUs float64    `json:"measured_latency_us"`
}

// CandidateCalibrationResidual records, for one sample, the measured latency,
// the unit-weight prediction, the fitted prediction and their errors.
type CandidateCalibrationResidual struct {
	Iteration            int     `json:"iteration"`
	Phase                string  `json:"phase"`
	MeasuredLatencyUs    float64 `json:"measured_latency_us"`
	PriorPredictedUs     float64 `json:"prior_predicted_us"`
	PosteriorPredictedUs float64 `json:"posterior_predicted_us"`
	PriorAbsErrorPct     float64 `json:"prior_abs_error_pct"`
	PosteriorAbsErrorPct float64 `json:"posterior_abs_error_pct"`
	RankingInverted      bool    `json:"ranking_inverted"`
}

// CostCalibrationReport is the result of fitting [CostModelWeights] to
// measured samples. When no measurement exists, Measurement is
// [MeasurementUnknown] and the remaining fields are empty.
type CostCalibrationReport struct {
	Arch                 string                         `json:"arch"`
	Measurement          string                         `json:"measurement"`
	SampleCount          int                            `json:"sample_count,omitempty"`
	PriorWeights         *CostModelWeights              `json:"prior_weights,omitempty"`
	PosteriorWeights     *CostModelWeights              `json:"posterior_weights,omitempty"`
	PriorMAPEPct         float64                        `json:"prior_mape_pct,omitempty"`
	PosteriorMAPEPct     float64                        `json:"posterior_mape_pct,omitempty"`
	PriorSpearmanRho     float64                        `json:"prior_spearman_rho,omitempty"`
	PosteriorSpearmanRho float64                        `json:"posterior_spearman_rho,omitempty"`
	InversionsResolved   int                            `json:"inversions_resolved,omitempty"`
	Residuals            []CandidateCalibrationResidual `json:"residuals,omitempty"`
}

// errNoCalibrationRecord reports that a trajectory carries no measured
// latencies and no cost terms to fit against.
var errNoCalibrationRecord = errors.New(MeasurementUnknown)

// unitWeights is the uncalibrated prior: every cost term counts once.
var unitWeights = CostModelWeights{1, 1, 1, 1, 1, 1}

func (w CostModelWeights) toArray() [6]float64 {
	return [6]float64{
		w.HBMBandwidthWeight,
		w.L2ResidencyWeight,
		w.SharedBankPenalty,
		w.RegSpillPenalty,
		w.ScoreboardWaitWeight,
		w.BarrierSyncWeight,
	}
}

func weightsFromArray(a [6]float64) CostModelWeights {
	return CostModelWeights{
		HBMBandwidthWeight:   round2(a[0]),
		L2ResidencyWeight:    round2(a[1]),
		SharedBankPenalty:    round2(a[2]),
		RegSpillPenalty:      round2(a[3]),
		ScoreboardWaitWeight: round2(a[4]),
		BarrierSyncWeight:    round2(a[5]),
	}
}

func dotWeightsFeatures(w [6]float64, x [6]float64) float64 {
	var sum float64
	for k := range 6 {
		sum += w[k] * x[k]
	}
	return sum
}

// fitWeights solves the nonnegative least-squares problem
//
//	min_{w >= 0}  sum_i (w . x_i - y_i)^2
//
// by cyclic coordinate descent from the unit weights.
func fitWeights(samples []CalibrationSample) [6]float64 {
	var gram [6][6]float64
	var proj [6]float64
	for _, s := range samples {
		for j := range 6 {
			proj[j] += s.Features[j] * s.MeasuredLatencyUs
			for k := range 6 {
				gram[j][k] += s.Features[j] * s.Features[k]
			}
		}
	}
	w := unitWeights.toArray()
	for range 1000 {
		maxDelta := 0.0
		for j := range 6 {
			if gram[j][j] <= 0 {
				continue
			}
			rhs := proj[j]
			for k := range 6 {
				if k != j {
					rhs -= gram[j][k] * w[k]
				}
			}
			next := max(rhs/gram[j][j], 0)
			maxDelta = max(maxDelta, math.Abs(next-w[j]))
			w[j] = next
		}
		if maxDelta < 1e-12 {
			break
		}
	}
	return w
}

// CalibrateEGraphCostModel fits [CostModelWeights] to measured samples and
// compares the fit with the unit-weight prior by mean absolute percentage
// error, Spearman rank correlation and resolved ranking inversions.
// It returns an error unless every sample has a positive measured latency.
func CalibrateEGraphCostModel(arch string, samples []CalibrationSample) (*CostCalibrationReport, error) {
	if len(samples) == 0 {
		return nil, errNoCalibrationRecord
	}
	for _, s := range samples {
		if s.MeasuredLatencyUs <= 0 {
			return nil, fmt.Errorf("calibrate candidate %d: %w", s.Iteration, errNoCalibrationRecord)
		}
	}

	n := len(samples)
	priorArr := unitWeights.toArray()
	postArr := fitWeights(samples)

	measured := make([]float64, n)
	priorPred := make([]float64, n)
	postPred := make([]float64, n)
	residuals := make([]CandidateCalibrationResidual, n)
	var sumPriorErr, sumPostErr float64
	for i, s := range samples {
		y := s.MeasuredLatencyUs
		measured[i] = y
		priorPred[i] = dotWeightsFeatures(priorArr, s.Features)
		postPred[i] = dotWeightsFeatures(postArr, s.Features)
		priorErr := 100 * math.Abs(priorPred[i]-y) / y
		postErr := 100 * math.Abs(postPred[i]-y) / y
		sumPriorErr += priorErr
		sumPostErr += postErr
		residuals[i] = CandidateCalibrationResidual{
			Iteration:            s.Iteration,
			Phase:                s.Phase,
			MeasuredLatencyUs:    round2(y),
			PriorPredictedUs:     round2(priorPred[i]),
			PosteriorPredictedUs: round2(postPred[i]),
			PriorAbsErrorPct:     round2(priorErr),
			PosteriorAbsErrorPct: round2(postErr),
		}
	}

	// A pair is a resolved inversion when the prior orders it against the
	// measurement and the fit orders it with the measurement.
	inversions := 0
	for i := range n {
		for j := i + 1; j < n; j++ {
			meas := cmp.Compare(measured[i], measured[j])
			prior := cmp.Compare(priorPred[i], priorPred[j])
			post := cmp.Compare(postPred[i], postPred[j])
			if meas != 0 && prior != 0 && prior != meas && post == meas {
				inversions++
				residuals[i].RankingInverted = true
				residuals[j].RankingInverted = true
			}
		}
	}

	prior := unitWeights
	post := weightsFromArray(postArr)
	return &CostCalibrationReport{
		Arch:                 arch,
		Measurement:          "measured",
		SampleCount:          n,
		PriorWeights:         &prior,
		PosteriorWeights:     &post,
		PriorMAPEPct:         round2(sumPriorErr / float64(n)),
		PosteriorMAPEPct:     round2(sumPostErr / float64(n)),
		PriorSpearmanRho:     round3(computeSpearmanRho(measured, priorPred)),
		PosteriorSpearmanRho: round3(computeSpearmanRho(measured, postPred)),
		InversionsResolved:   inversions,
		Residuals:            residuals,
	}, nil
}

// computeSpearmanRho computes Spearman's rank correlation coefficient rho
// between two non-empty equal-length slices x and y.
func computeSpearmanRho(x, y []float64) float64 {
	n := len(x)
	if n <= 1 || len(y) != n {
		return 1.0
	}
	rx := fractionalRanks(x)
	ry := fractionalRanks(y)

	mean := float64(n+1) / 2.0
	var cov, varX, varY float64
	for i := range n {
		dx := rx[i] - mean
		dy := ry[i] - mean
		cov += dx * dy
		varX += dx * dx
		varY += dy * dy
	}
	denom := math.Sqrt(varX * varY)
	if denom <= 1e-12 {
		return 1.0
	}
	return clampFloat64(cov/denom, -1.0, 1.0)
}

func fractionalRanks(vals []float64) []float64 {
	type indexedVal struct {
		idx int
		val float64
	}
	items := make([]indexedVal, len(vals))
	for i, v := range vals {
		items[i] = indexedVal{idx: i, val: v}
	}
	slices.SortFunc(items, func(a, b indexedVal) int {
		if c := cmp.Compare(a.val, b.val); c != 0 {
			return c
		}
		return cmp.Compare(a.idx, b.idx)
	})

	ranks := make([]float64, len(vals))
	for i := 0; i < len(items); {
		j := i + 1
		for j < len(items) && math.Abs(items[j].val-items[i].val) <= 1e-9 {
			j++
		}
		avgRank := float64(i+j+1) / 2.0
		for k := i; k < j; k++ {
			ranks[items[k].idx] = avgRank
		}
		i = j
	}
	return ranks
}

// handleEGraphCalibrate serves GET and POST /v1/egraph/calibrate. A POST body
// may carry measured samples ({"arch": ..., "samples": [...]}); otherwise the
// report declines with [MeasurementUnknown], because the recorded trajectory
// carries neither measured latencies nor per-term costs.
func (s *EGServer) handleEGraphCalibrate(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead && r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	arch := strings.TrimSpace(r.URL.Query().Get("arch"))
	if arch == "" {
		arch = s.cfg.Arch
	}
	var req struct {
		Arch    string              `json:"arch"`
		Samples []CalibrationSample `json:"samples"`
	}
	if r.Method == http.MethodPost && r.Body != nil {
		defer r.Body.Close()
		dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, 4<<20))
		if err := dec.Decode(&req); err != nil && !errors.Is(err, io.EOF) {
			http.Error(w, "invalid json body: "+err.Error(), http.StatusBadRequest)
			return
		}
		if a := strings.TrimSpace(req.Arch); a != "" {
			arch = a
		}
	}

	report := &CostCalibrationReport{Arch: arch, Measurement: MeasurementUnknown}
	if len(req.Samples) > 0 {
		rep, err := CalibrateEGraphCostModel(arch, req.Samples)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		report = rep
	}

	w.Header().Set("Content-Type", "application/json")
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	_ = enc.Encode(report)
}
