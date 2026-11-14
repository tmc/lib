package pdsim

import (
	"fmt"
	"math"

	"github.com/tmc/lib/examples/internal/pdcost"
)

// Terms are a configuration's whole-candidate costs, measured apart from
// the step fit. A nil term keeps the base model's value.
type Terms struct {
	// Contention is the decode slowdown under a saturating prefill on the
	// other partition of a green-context split. It does not record a fit
	// of the split itself, so split steps stay outside the envelope.
	Contention *pdcost.Contention
	// Transfer is the node KV handoff cost. Its fitted sizes bound the
	// handoffs the envelope admits.
	Transfer *pdcost.Transfer
}

// RegimeCostModel binds the regime-conditioned model m to configuration
// cfg with pdcost.Model.At and converts it to a CostModel on base, as
// LoadMeasuredCostModel converts a file, then applies terms. A
// configuration outside m's fitted range is an error, not an
// extrapolated model.
func RegimeCostModel(m *pdcost.Model, cfg pdcost.Config, terms Terms, base *CostModel, shape pdcost.Shape, contextTokens int, admission ...MeasuredCostOptions) (*CostModel, error) {
	if m == nil {
		return nil, fmt.Errorf("pdsim: regime cost model required")
	}
	if len(admission) > 1 {
		return nil, fmt.Errorf("pdsim: at most one measured cost option set is allowed")
	}
	allowSynthetic := len(admission) == 1 && admission[0].AllowSynthetic
	bound, err := m.At(cfg)
	if err != nil {
		return nil, fmt.Errorf("pdsim: bind %q: %w", cfg.Name, err)
	}
	if len(bound.OutOfRange) > 0 {
		return nil, fmt.Errorf("pdsim: configuration %q outside the fitted range: %v", cfg.Name, bound.OutOfRange)
	}
	out, err := measuredCostModel(bound, base, shape, contextTokens, allowSynthetic, "observed bounds of the model bound at "+cfg.Name, nil)
	if err != nil {
		return nil, err
	}
	if c := terms.Contention; c != nil {
		if c.Kind != pdcost.MeasurementNative && !allowSynthetic {
			return nil, fmt.Errorf("pdsim: synthetic contention requires explicit allow-synthetic")
		}
		if !(c.Factor >= 1) || math.IsInf(c.Factor, 0) {
			return nil, fmt.Errorf("pdsim: invalid contention factor %g", c.Factor)
		}
		out.GreenDecodeContentionFactor = c.Factor
	}
	if t := terms.Transfer; t != nil {
		if t.Kind != pdcost.MeasurementNative && !allowSynthetic {
			return nil, fmt.Errorf("pdsim: synthetic transfer requires explicit allow-synthetic")
		}
		if t.LatencyMS < 0 || t.MSPerByte < 0 || t.MinBytes <= 0 || t.MaxBytes < t.MinBytes {
			return nil, fmt.Errorf("pdsim: invalid transfer term")
		}
		// LatencyMS + MSPerByte*bytes is NodeKVOverheadMS +
		// bytes/(NodeKVBandwidthGBps*1e6).
		out.NodeKVOverheadMS = t.LatencyMS
		out.NodeKVBandwidthGBps = math.MaxFloat64
		if t.MSPerByte > 0 {
			out.NodeKVBandwidthGBps = 1 / (t.MSPerByte * 1e6)
		}
		out.Envelope.TransferBytes = &ByteRange{Min: t.MinBytes, Max: t.MaxBytes}
	}
	return out, nil
}

// Score runs reqs open loop, at most limit in flight (0 for no cap),
// under cfg with its cost model replaced by m bound to config and terms.
func Score(m *pdcost.Model, config pdcost.Config, terms Terms, cfg SimConfig, shape pdcost.Shape, contextTokens int, policy Policy, reqs []RequestSpec, limit int, admission ...MeasuredCostOptions) (SimMetrics, error) {
	base := cfg.Model
	if base == nil {
		base = DefaultL4Llama1BCostModel()
	}
	model, err := RegimeCostModel(m, config, terms, base, shape, contextTokens, admission...)
	if err != nil {
		return SimMetrics{}, err
	}
	cfg.Model = model
	metrics := RunCappedOpenLoop(cfg, policy, reqs, limit)
	if metrics.Error != "" {
		return metrics, fmt.Errorf("pdsim: score: %s", metrics.Error)
	}
	return metrics, nil
}
