package timing

import (
	"errors"
	"fmt"
	"math"
)

// GaugePair holds back-to-back measurements of the reference workload.
type GaugePair struct {
	A1 float64 `json:"a1"`
	A2 float64 `json:"a2"`
}

// GaugeEstimate describes the noise of an individual reference reading.
type GaugeEstimate struct {
	Repeat          float64 `json:"sigma_repeat"`
	Reproduce       float64 `json:"sigma_repro"`
	Sigma           float64 `json:"sigma_grr"`
	MRE             float64 `json:"mre"`
	Sessions        int     `json:"sessions"`
	PairsPerRestart int     `json:"pairs_per_restart"`
}

// GaugeRR estimates within-pair and between-restart variance. Each session
// starts independently from cold and contains the same number of A-A pairs.
// Readings are finite and nonnegative.
// Between-restart variance subtracts the repeat variance of a session mean;
// negative variance-component estimates are set to zero.
func GaugeRR(sessions [][]GaugePair) (GaugeEstimate, error) {
	if len(sessions) < 2 || len(sessions[0]) < 2 {
		return GaugeEstimate{}, errors.New("need at least two restarts and two pairs per restart")
	}
	n := len(sessions[0])
	var within, mean, between float64
	for i, pairs := range sessions {
		if len(pairs) != n {
			return GaugeEstimate{}, fmt.Errorf("restart %d: got %d pairs, want %d", i+1, len(pairs), n)
		}
		var sessionMean float64
		for j, p := range pairs {
			if !finite(p.A1) || p.A1 < 0 || !finite(p.A2) || p.A2 < 0 {
				return GaugeEstimate{}, fmt.Errorf("restart %d pair %d: readings must be finite and nonnegative", i+1, j+1)
			}
			d := p.A1 - p.A2
			within += d * d / 2
			center := p.A1/2 + p.A2/2
			sessionMean += (center - sessionMean) / float64(j+1)
		}
		d := sessionMean - mean
		mean += d / float64(i+1)
		between += d * (sessionMean - mean)
	}
	repeatVar := within / (float64(len(sessions)) * float64(n))
	reproVar := max(0, between/float64(len(sessions)-1)-repeatVar/(2*float64(n)))
	sigma := math.Sqrt(repeatVar + reproVar)
	if !finite(6 * sigma) {
		return GaugeEstimate{}, errors.New("gauge estimate overflowed")
	}
	return GaugeEstimate{
		Repeat: math.Sqrt(repeatVar), Reproduce: math.Sqrt(reproVar), Sigma: sigma,
		MRE: 6 * sigma, Sessions: len(sessions), PairsPerRestart: n,
	}, nil
}

// AllanPoint is a nonoverlapping Allan-variance estimate. Differences counts
// the adjacent block-mean differences that contributed to the estimate.
type AllanPoint struct {
	Tau         float64 `json:"tau_seconds"`
	Variance    float64 `json:"variance"`
	Differences int     `json:"differences"`
}

// AllanVariance estimates half the mean squared difference between adjacent
// block means of equally spaced, nonnegative readings. It discards a partial trailing block
// and requires at least three complete blocks at the requested scale.
func AllanVariance(values []float64, interval float64, block int) (AllanPoint, error) {
	if !finitePositive(interval) || block < 1 || len(values)/block < 3 {
		return AllanPoint{}, errors.New("need positive cadence and block size with at least three complete blocks")
	}
	tau := interval * float64(block)
	if !finitePositive(tau) {
		return AllanPoint{}, errors.New("averaging time overflowed")
	}
	var previous, sum float64
	count := len(values) / block
	for k := range count {
		var mean float64
		for j, value := range values[k*block : (k+1)*block] {
			if !finite(value) || value < 0 {
				return AllanPoint{}, fmt.Errorf("reading %d must be finite and nonnegative", k*block+j+1)
			}
			mean += (value - mean) / float64(j+1)
		}
		if k > 0 {
			d := mean - previous
			sum += d * d / 2
		}
		previous = mean
	}
	variance := sum / float64(count-1)
	if !finite(variance) {
		return AllanPoint{}, errors.New("allan variance overflowed")
	}
	return AllanPoint{Tau: tau, Variance: variance, Differences: count - 1}, nil
}
