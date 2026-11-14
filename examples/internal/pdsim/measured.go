package pdsim

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"os"
	"sort"

	"github.com/tmc/lib/examples/internal/pdcost"
)

// MeasuredCostOptions controls admission of explicitly synthetic input.
// The zero value requires native input. AllowSynthetic preserves the synthetic
// marker in returned provenance; it does not establish native calibration.
type MeasuredCostOptions struct{ AllowSynthetic bool }

// LoadMeasuredCostModel loads a pdcost model for base's GPU and shape, and
// converts its per-op costs to the simulator's decode curve and prefill slopes.
// Context length is fixed; conversion checks coverage within the base curve
// and row limits. Callers must keep active decode rows within those limits. Actuator and transfer parameters retain
// base's provenance. Consecutive-prefill clock-ramp corrections are cleared
// because the fit does not measure history dependence.
func LoadMeasuredCostModel(path string, base *CostModel, shape pdcost.Shape, contextTokens int, admission ...MeasuredCostOptions) (*CostModel, error) {
	if base == nil || base.MaxStepRows < 1 || len(base.DecodeCurve) == 0 || contextTokens < 0 {
		return nil, fmt.Errorf("pdsim: base model and context length required")
	}
	if shape.Model != base.Provenance.Model || shape.DType != base.Provenance.DType {
		return nil, fmt.Errorf("pdsim: simulated shape does not match base workload")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("pdsim: read measured costs: %w", err)
	}
	fitted, err := pdcost.Read(bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	if len(admission) > 1 {
		return nil, fmt.Errorf("pdsim: at most one measured cost option set is allowed")
	}
	allowSynthetic := len(admission) == 1 && admission[0].AllowSynthetic
	sum := sha256.Sum256(data)
	return measuredCostModel(fitted, base, shape, contextTokens, allowSynthetic, "observed bounds of "+path, &pdcost.Source{Path: path, SHA256: fmt.Sprintf("%x", sum)})
}

// measuredCostModel converts fitted to a CostModel on base. envSource
// names the envelope's bounds; file, if set, is appended to the fit's
// sources.
func measuredCostModel(fitted *pdcost.Model, base *CostModel, shape pdcost.Shape, contextTokens int, allowSynthetic bool, envSource string, file *pdcost.Source) (*CostModel, error) {
	if base == nil || base.MaxStepRows < 1 || len(base.DecodeCurve) == 0 || contextTokens < 0 {
		return nil, fmt.Errorf("pdsim: base model and context length required")
	}
	if shape.Model != base.Provenance.Model || shape.DType != base.Provenance.DType {
		return nil, fmt.Errorf("pdsim: simulated shape does not match base workload")
	}
	if fitted.Provenance.Kind != pdcost.MeasurementNative && !allowSynthetic {
		return nil, fmt.Errorf("pdsim: synthetic step costs require explicit allow-synthetic")
	}
	if err := fitted.CheckTarget(base.Provenance.GPU, shape); err != nil {
		return nil, err
	}
	kv := 1
	for _, factor := range []int{shape.Layers, shape.KVHeads, shape.HeadDim, shape.ElementBytes, 2} {
		if factor < 1 || kv > int(^uint(0)>>1)/factor {
			return nil, fmt.Errorf("pdsim: invalid kv shape")
		}
		kv *= factor
	}
	if kv != base.KVBytesPerToken {
		return nil, fmt.Errorf("pdsim: measured kv shape does not match base workload")
	}
	maxDecode := base.DecodeCurve[len(base.DecodeCurve)-1].Batch
	if maxDecode < 1 || maxDecode > base.MaxStepRows {
		return nil, fmt.Errorf("pdsim: invalid base decode curve")
	}
	checked := func(d, p int) (float64, error) {
		pred, err := fitted.Predict(pdcost.Composition{DecodeRows: d, PromptRows: p, ContextTokens: contextTokens})
		if err != nil {
			return 0, err
		}
		if pred.Extrapolated {
			return 0, fmt.Errorf("pdsim: unmeasured composition d=%d p=%d context=%d", d, p, contextTokens)
		}
		return pred.StepMS, nil
	}
	out := base.Clone()
	out.DecodeCurve = nil
	out.PrefillSlopes = nil
	out.ConsecutivePrefillSlopes = nil
	for d := 0; d <= maxDecode; d++ {
		p := 0
		if d == 0 {
			p = 1
		}
		value, err := checked(d, p)
		if err != nil {
			return nil, err
		}
		// Each selected band's op coefficients are affine in prompt rows.
		piece := fitted.Pieces[len(fitted.Pieces)-1]
		for _, candidate := range fitted.Pieces {
			if d <= candidate.MaxDecodeRows {
				piece = candidate
				break
			}
		}
		names := make([]string, 0, len(piece.Ops))
		for name := range piece.Ops {
			names = append(names, name)
		}
		sort.Strings(names)
		slope := 0.0
		for _, name := range names {
			slope += piece.Ops[name][2]
		}
		value -= float64(p) * slope
		if value < 0 {
			return nil, fmt.Errorf("pdsim: negative fitted decode baseline")
		}
		if _, err := checked(d, max(1, base.MaxStepRows-d)); err != nil {
			return nil, err
		}
		out.DecodeCurve = append(out.DecodeCurve, DecodeLatencyPoint{Batch: d, MS: value})
	}
	for _, piece := range fitted.Pieces {
		names := make([]string, 0, len(piece.Ops))
		for name := range piece.Ops {
			names = append(names, name)
		}
		sort.Strings(names)
		slope := 0.0
		for _, name := range names {
			slope += piece.Ops[name][2]
		}
		out.PrefillSlopes = append(out.PrefillSlopes, PrefillSlopeEntry{MaxDecodeRows: piece.MaxDecodeRows, MaxPaddedRows: int(^uint(0) >> 1), MSPerRow: slope})
	}
	// The checks above priced every decode batch up to maxDecode, alone
	// and with the step filled to MaxStepRows, inside the fit's observed
	// bounds. The context range is where every piece observed steps; the
	// simulator prices all steps at contextTokens.
	context := ContextRange{Min: 0, Max: int(^uint(0) >> 1)}
	for _, piece := range fitted.Pieces {
		context.Min = max(context.Min, piece.Min.ContextTokens)
		context.Max = min(context.Max, piece.Max.ContextTokens)
	}
	if context.Min > context.Max {
		return nil, fmt.Errorf("pdsim: fitted pieces observed no common context range")
	}
	out.Envelope = &Envelope{MaxDecodeRows: maxDecode, MaxStepRows: base.MaxStepRows, Context: &context, Source: envSource}
	out.IsolatedPrefillBaseMS = out.DecodeCurve[0].MS
	out.IsolatedPrefillMSPerRow = out.PrefillSlopes[0].MSPerRow
	provenance := fitted.Provenance
	provenance.Sources = append([]pdcost.Source(nil), provenance.Sources...)
	if file != nil {
		provenance.Sources = append(provenance.Sources, *file)
	}
	out.Provenance.StepFit = &provenance
	out.Provenance.StepFitContextTokens = &contextTokens
	return out, nil
}
