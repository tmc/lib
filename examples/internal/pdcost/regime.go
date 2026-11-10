package pdcost

import (
	"encoding/hex"
	"fmt"
	"slices"
)

// MeasurementDerived labels a value computed from other numbers rather than
// measured. Contention and transfer terms refuse it: derived constants stay
// out of the model.
const MeasurementDerived = "derived"

func validateTermProvenance(kind string, sources []Source) error {
	switch kind {
	case MeasurementNative, MeasurementSynthetic:
	case MeasurementDerived:
		return fmt.Errorf("pdcost: derived constants cannot enter the model")
	default:
		return fmt.Errorf("pdcost: explicit native or synthetic measurement kind required")
	}
	if len(sources) == 0 {
		return fmt.Errorf("pdcost: term sources required")
	}
	for _, s := range sources {
		b, err := hex.DecodeString(s.SHA256)
		if s.Path == "" || err != nil || len(b) != 32 {
			return fmt.Errorf("pdcost: invalid source digest for %q", s.Path)
		}
	}
	return verifySources(sources)
}

// A Contention is the measured slowdown of decode steps on one layout while
// a saturating prefill runs on the other partition: the median decode step
// time with the prefill running over the median without it. A factor of 1
// means no contention. It is a whole-configuration term applied to step
// predictions after the fit, never folded into the per-op coefficients.
type Contention struct {
	Layout         string   `json:"layout"`
	Factor         float64  `json:"factor"`
	AloneSteps     int      `json:"alone_steps"`
	ContendedSteps int      `json:"contended_steps"`
	Kind           string   `json:"measurement_kind"`
	Sources        []Source `json:"sources"`
}

// FitContention measures layout's contention factor from decode step times
// taken alone and alongside a saturating prefill.
func FitContention(layout, kind string, sources []Source, alone, contended []float64) (Contention, error) {
	if layout == "" {
		return Contention{}, fmt.Errorf("pdcost: contention layout required")
	}
	if err := validateTermProvenance(kind, sources); err != nil {
		return Contention{}, err
	}
	if len(alone) == 0 || len(contended) == 0 {
		return Contention{}, fmt.Errorf("pdcost: contention needs alone and contended steps")
	}
	for _, v := range append(slices.Clone(alone), contended...) {
		if !finite(v) || v <= 0 {
			return Contention{}, fmt.Errorf("pdcost: invalid contention step time %g", v)
		}
	}
	return Contention{
		Layout:         layout,
		Factor:         percentile(contended, 50) / percentile(alone, 50),
		AloneSteps:     len(alone),
		ContendedSteps: len(contended),
		Kind:           kind,
		Sources:        slices.Clone(sources),
	}, nil
}

// Apply scales p's operation times by the contention factor. Host time is
// not scaled: the prefill competes for the device, not the host.
func (c Contention) Apply(p Prediction) (Prediction, error) {
	if !finite(c.Factor) || c.Factor <= 0 {
		return Prediction{}, fmt.Errorf("pdcost: invalid contention factor")
	}
	out := p
	out.OpMS = make(map[string]float64, len(p.OpMS))
	out.StepMS = p.HostMS
	for _, op := range opNames(p.OpMS) {
		out.OpMS[op] = p.OpMS[op] * c.Factor
		out.StepMS += out.OpMS[op]
	}
	return out, nil
}

// A TransferSample is one measured KV handoff.
type TransferSample struct {
	Bytes int64   `json:"bytes"`
	MS    float64 `json:"ms"`
}

// A Transfer is an affine KV handoff cost, LatencyMS + MSPerByte*bytes,
// fitted to measured handoffs. MinBytes and MaxBytes bound the fitted sizes.
type Transfer struct {
	LatencyMS float64  `json:"latency_ms"`
	MSPerByte float64  `json:"ms_per_byte"`
	MinBytes  int64    `json:"min_bytes"`
	MaxBytes  int64    `json:"max_bytes"`
	Residual  Residual `json:"fit_residual"`
	Kind      string   `json:"measurement_kind"`
	Sources   []Source `json:"sources"`
}

// FitTransfer fits a Transfer to measured handoffs of at least two sizes.
// Coefficients are nonnegative under the same rule as Fit.
func FitTransfer(kind string, sources []Source, samples []TransferSample) (Transfer, error) {
	if err := validateTermProvenance(kind, sources); err != nil {
		return Transfer{}, err
	}
	if len(samples) == 0 {
		return Transfer{}, fmt.Errorf("pdcost: no measured transfers")
	}
	t := Transfer{MinBytes: samples[0].Bytes, MaxBytes: samples[0].Bytes, Kind: kind, Sources: slices.Clone(sources)}
	rows := make([][]float64, len(samples))
	y := make([]float64, len(samples))
	for i, s := range samples {
		if s.Bytes <= 0 || !finite(s.MS) || s.MS <= 0 {
			return Transfer{}, fmt.Errorf("pdcost: invalid transfer sample %d", i)
		}
		t.MinBytes, t.MaxBytes = min(t.MinBytes, s.Bytes), max(t.MaxBytes, s.Bytes)
		rows[i], y[i] = []float64{1, float64(s.Bytes)}, s.MS
	}
	if t.MinBytes == t.MaxBytes {
		return Transfer{}, fmt.Errorf("pdcost: transfer fit needs at least two sizes")
	}
	beta, _, err := fitNonnegative(rows, y, []int{0, 1}, []string{"latency", "bytes"})
	if err != nil {
		return Transfer{}, fmt.Errorf("pdcost: fit transfer: %w", err)
	}
	t.LatencyMS, t.MSPerByte = beta[0], beta[1]
	for _, s := range samples {
		ms, _, _ := t.Predict(s.Bytes)
		t.Residual.add(ms, s.MS)
	}
	t.Residual.finish()
	return t, nil
}

// Predict returns the handoff time for bytes and whether bytes lies outside
// the fitted sizes.
func (t Transfer) Predict(bytes int64) (ms float64, extrapolated bool, err error) {
	if bytes <= 0 {
		return 0, false, fmt.Errorf("pdcost: invalid transfer size %d", bytes)
	}
	ms = t.LatencyMS + t.MSPerByte*float64(bytes)
	if !finite(ms) || ms <= 0 {
		return 0, false, fmt.Errorf("pdcost: invalid transfer prediction")
	}
	return ms, bytes < t.MinBytes || bytes > t.MaxBytes, nil
}
