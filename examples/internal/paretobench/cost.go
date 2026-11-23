package paretobench

import (
	"errors"
	"fmt"
	"math"
	"strings"
)

// HardwareRate describes the hourly cost and optional power envelope of the
// hardware backing a benchmark operating point. HourlyUSD and TDPWatts are
// totals for the full GPUCount-device deployment.
type HardwareRate struct {
	SKU        string  `json:"sku"`
	GPUCount   int     `json:"gpu_count"`
	HourlyUSD  float64 `json:"hourly_usd"`
	RateSource string  `json:"rate_source"`
	TDPWatts   float64 `json:"tdp_watts,omitempty"`
}

// Validate reports whether r has a valid SKU, positive GPU count, finite
// positive hourly rate, non-empty rate source, and non-negative finite TDP.
func (r HardwareRate) Validate() error {
	if strings.TrimSpace(r.SKU) == "" {
		return errors.New("hardware rate: empty sku")
	}
	if r.GPUCount <= 0 {
		return fmt.Errorf("hardware rate: gpu_count must be positive, got %d", r.GPUCount)
	}
	if !isFinitePositive(r.HourlyUSD) {
		return fmt.Errorf("hardware rate: hourly_usd must be finite and positive, got %v", r.HourlyUSD)
	}
	if strings.TrimSpace(r.RateSource) == "" {
		return errors.New("hardware rate: empty rate_source")
	}
	if math.IsNaN(r.TDPWatts) || math.IsInf(r.TDPWatts, 0) || r.TDPWatts < 0 {
		return fmt.Errorf("hardware rate: tdp_watts must be finite and non-negative, got %v", r.TDPWatts)
	}
	return nil
}

// CostPer1MOutputTokens returns the hardware cost in USD to generate one
// million output tokens at outputTokPerSec.
func CostPer1MOutputTokens(rate HardwareRate, outputTokPerSec float64) (float64, error) {
	if err := rate.Validate(); err != nil {
		return 0, err
	}
	if !isFinitePositive(outputTokPerSec) {
		return 0, fmt.Errorf("cost per 1M output tokens: output_tok_per_s must be finite and positive, got %v", outputTokPerSec)
	}
	cost := (rate.HourlyUSD / 3600.0) * (1e6 / outputTokPerSec)
	if !isFinitePositive(cost) {
		return 0, fmt.Errorf("cost per 1M output tokens: non-finite result %v", cost)
	}
	return cost, nil
}

// JoulesPerOutputToken returns the energy in joules per output token at
// outputTokPerSec when rate.TDPWatts is positive.
func JoulesPerOutputToken(rate HardwareRate, outputTokPerSec float64) (float64, error) {
	if err := rate.Validate(); err != nil {
		return 0, err
	}
	if !isFinitePositive(rate.TDPWatts) {
		return 0, fmt.Errorf("joules per output token: tdp_watts must be positive, got %v", rate.TDPWatts)
	}
	if !isFinitePositive(outputTokPerSec) {
		return 0, fmt.Errorf("joules per output token: output_tok_per_s must be finite and positive, got %v", outputTokPerSec)
	}
	j := rate.TDPWatts / outputTokPerSec
	if !isFinitePositive(j) {
		return 0, fmt.Errorf("joules per output token: non-finite result %v", j)
	}
	return j, nil
}

func isFinitePositive(x float64) bool {
	return !math.IsNaN(x) && !math.IsInf(x, 0) && x > 0
}

func isFiniteNonNeg(x float64) bool {
	return !math.IsNaN(x) && !math.IsInf(x, 0) && x >= 0
}
