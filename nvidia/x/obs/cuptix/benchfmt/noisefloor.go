package benchfmt

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
)

// NoiseFloorSchema identifies the canonical JSON schema for serialized
// empirical noise floors.
const NoiseFloorSchema = "noise-floor/v1"

// Default calibration parameters applied when the corresponding
// NoiseFloorConfig field is zero.
const (
	DefaultNoiseFloorMargin = 1.25
	DefaultMinNullSamples   = 3
)

// Common baseline regimes for empirical null-distribution calibration.
// Callers may supply any non-empty, control-free regime identifier.
const (
	RegimeStockRepeat = "stock_repeat"
	RegimeTP1VsTP4    = "tp1_vs_tp4"
	RegimeSeedRepeat  = "seed_repeat"
)

// VerdictStatus classifies an observed metric against a calibrated NoiseFloor.
type VerdictStatus string

const (
	VerdictWithinNoise VerdictStatus = "WITHIN_NOISE"
	VerdictAboveFloor  VerdictStatus = "ABOVE_FLOOR"
	VerdictUnproven    VerdictStatus = "UNPROVEN"
)

// NullSample is one baseline measurement drawn from a null regime (such as
// repeated stock runs or TP1-vs-TP4 equivalence runs). Calibration operates on
// math.Abs(Value) so both unsigned divergences (KL, L-inf, token-flip rate) and
// symmetric signed deltas (for example +-1.2% latency delta) produce a
// nonnegative noise floor.
type NullSample struct {
	Metric string  `json:"metric"`
	Regime string  `json:"regime"`
	Value  float64 `json:"value"`
}

// NoiseFloorConfig controls empirical noise-floor calibration.
// Zero values for Margin and MinSamples select DefaultNoiseFloorMargin and
// DefaultMinNullSamples.
type NoiseFloorConfig struct {
	// Margin multiplies empirical p95 to compute the calibrated floor.
	// Must be >= 1 when set; zero defaults to DefaultNoiseFloorMargin.
	Margin float64 `json:"margin"`
	// MinFloor lower-bounds the calibrated floor:
	// floor = max(p95 * margin, min_floor). Must be finite and >= 0.
	MinFloor float64 `json:"min_floor"`
	// MinSamples is the minimum number of null samples required.
	// Must be >= 1 when set; zero defaults to DefaultMinNullSamples.
	MinSamples int `json:"min_samples"`
}

// NoiseFloor is a calibrated empirical null distribution for one metric and
// baseline regime. It serializes under the "noise-floor/v1" schema.
type NoiseFloor struct {
	Schema   string  `json:"schema"`
	Metric   string  `json:"metric"`
	Regime   string  `json:"regime"`
	N        int     `json:"n"`
	Median   float64 `json:"median"`
	MAD      float64 `json:"mad"`
	P95      float64 `json:"p95"`
	P99      float64 `json:"p99"`
	Max      float64 `json:"max"`
	Margin   float64 `json:"margin"`
	MinFloor float64 `json:"min_floor"`
	Floor    float64 `json:"floor"`
}

// FloorVerdict is the outcome of comparing an observed metric value against a
// calibrated NoiseFloor.
type FloorVerdict struct {
	Status       VerdictStatus `json:"status"`
	Metric       string        `json:"metric,omitempty"`
	Regime       string        `json:"regime"`
	Observed     float64       `json:"observed"`
	Floor        float64       `json:"floor"`
	RatioToFloor float64       `json:"ratio_to_floor"`
	MarginUsed   float64       `json:"margin_used"`
	Reason       string        `json:"reason,omitempty"`
}

// NoiseFloorCalibrator calibrates empirical null distributions and evaluates
// candidate observations against calibrated floors. Its zero value uses
// DefaultNoiseFloorMargin and DefaultMinNullSamples.
type NoiseFloorCalibrator struct {
	Config NoiseFloorConfig
}

// Calibrate computes a NoiseFloor using the calibrator's Config.
func (c NoiseFloorCalibrator) Calibrate(samples []NullSample) (NoiseFloor, error) {
	return CalibrateNoiseFloor(samples, c.Config)
}

// Evaluate compares observed against floor.
func (NoiseFloorCalibrator) Evaluate(observed float64, floor NoiseFloor) FloorVerdict {
	return EvaluateAgainstFloor(observed, floor)
}

// ErrNoiseFloorRegimeSplit reports that baseline observations separated into
// two supported groups. Qualification must treat the result as unproven.
var ErrNoiseFloorRegimeSplit = errors.New("baseline has separate measurement regimes")

// QualifyAgainstBaseline calibrates repeated positive timings and classifies
// the signed fractional change of observed from their median. On any
// calibration error the verdict is UNPROVEN and the floor is empty.
func QualifyAgainstBaseline(metric string, repeats []float64, observed float64, cfg NoiseFloorConfig) (FloorVerdict, error) {
	refuse := func(err error) (FloorVerdict, error) {
		return FloorVerdict{Status: VerdictUnproven, Metric: metric, Regime: RegimeStockRepeat, Reason: err.Error()}, err
	}
	if len(repeats) == 0 || !(observed > 0) || math.IsInf(observed, 0) {
		return refuse(errors.New("qualification requires baseline repeats and a positive finite observation"))
	}
	vals := slices.Clone(repeats)
	for _, v := range vals {
		if !(v > 0) || math.IsInf(v, 0) {
			return refuse(errors.New("qualification requires positive finite baseline timings"))
		}
	}
	slices.Sort(vals)
	if err := checkRegimeSplit(vals); err != nil {
		return refuse(err)
	}
	median := linearQuantile(vals, 0.5)
	samples := make([]NullSample, len(vals))
	for i, v := range vals {
		samples[i] = NullSample{Metric: metric, Regime: RegimeStockRepeat, Value: (v - median) / median}
	}
	floor, err := calibrateNoiseFloor(samples, cfg, false)
	if err != nil {
		return refuse(err)
	}
	return EvaluateAgainstFloor((observed-median)/median, floor), nil
}

// checkRegimeSplit rejects a gap with at least two observations on each
// side, exceeding twice either group's span and 2% of the larger edge magnitude.
// Requiring two observations on each side distinguishes a split from a
// single outlier.
func checkRegimeSplit(sorted []float64) error {
	for i := 2; i <= len(sorted)-2; i++ {
		lo, hi := sorted[i-1], sorted[i]
		gap := hi - lo
		span := max(lo-sorted[0], sorted[len(sorted)-1]-hi)
		if gap > 2*span && gap > 0.02*max(math.Abs(lo), math.Abs(hi)) {
			return fmt.Errorf("%w: gap %g to %g (%d and %d samples)", ErrNoiseFloorRegimeSplit, lo, hi, i, len(sorted)-i)
		}
	}
	return nil
}

// CalibrateNoiseFloor computes a robust empirical null distribution from
// baseline repeats for a single metric and regime:
//
//	floor = max(p95 * margin, min_floor)
//
// It fails closed on empty, under-sampled, non-finite (NaN/Inf), mixed-metric,
// mixed-regime, regime splits, or invalid configuration inputs.
func CalibrateNoiseFloor(samples []NullSample, cfg NoiseFloorConfig) (NoiseFloor, error) {
	return calibrateNoiseFloor(samples, cfg, true)
}

func calibrateNoiseFloor(samples []NullSample, cfg NoiseFloorConfig, checkSplit bool) (NoiseFloor, error) {
	if math.IsNaN(cfg.Margin) || math.IsInf(cfg.Margin, 0) {
		return NoiseFloor{}, fmt.Errorf("benchfmt: calibrate noise floor: margin must be finite")
	}
	margin := cfg.Margin
	if margin == 0 {
		margin = DefaultNoiseFloorMargin
	}
	if margin < 1 {
		return NoiseFloor{}, fmt.Errorf("benchfmt: calibrate noise floor: margin %g must be >= 1", margin)
	}
	if math.IsNaN(cfg.MinFloor) || math.IsInf(cfg.MinFloor, 0) || cfg.MinFloor < 0 {
		return NoiseFloor{}, fmt.Errorf("benchfmt: calibrate noise floor: min_floor must be finite and >= 0")
	}
	if cfg.MinSamples < 0 {
		return NoiseFloor{}, fmt.Errorf("benchfmt: calibrate noise floor: min_samples %d must be >= 0", cfg.MinSamples)
	}
	minSamples := cfg.MinSamples
	if minSamples == 0 {
		minSamples = DefaultMinNullSamples
	}
	if len(samples) == 0 {
		return NoiseFloor{}, fmt.Errorf("benchfmt: calibrate noise floor: no samples")
	}
	if len(samples) < minSamples {
		return NoiseFloor{}, fmt.Errorf("benchfmt: calibrate noise floor: need at least %d samples, got %d", minSamples, len(samples))
	}

	metric := samples[0].Metric
	regime := samples[0].Regime
	if !text(metric) {
		return NoiseFloor{}, fmt.Errorf("benchfmt: calibrate noise floor: invalid metric %q", metric)
	}
	if !text(regime) {
		return NoiseFloor{}, fmt.Errorf("benchfmt: calibrate noise floor: invalid regime %q", regime)
	}

	vals := make([]float64, len(samples))
	for i, s := range samples {
		if s.Metric != metric {
			return NoiseFloor{}, fmt.Errorf("benchfmt: calibrate noise floor: mixed metrics %q and %q", metric, s.Metric)
		}
		if s.Regime != regime {
			return NoiseFloor{}, fmt.Errorf("benchfmt: calibrate noise floor: mixed regimes %q and %q", regime, s.Regime)
		}
		if math.IsNaN(s.Value) || math.IsInf(s.Value, 0) {
			return NoiseFloor{}, fmt.Errorf("benchfmt: calibrate noise floor: sample %d has non-finite value", i)
		}
		vals[i] = s.Value
	}
	if checkSplit {
		slices.Sort(vals)
		if err := checkRegimeSplit(vals); err != nil {
			return NoiseFloor{}, err
		}
	}
	for i, v := range vals {
		vals[i] = math.Abs(v)
	}
	slices.Sort(vals)

	median := linearQuantile(vals, 0.5)
	devs := make([]float64, len(vals))
	for i, v := range vals {
		devs[i] = math.Abs(v - median)
	}
	slices.Sort(devs)
	mad := linearQuantile(devs, 0.5)

	p95 := linearQuantile(vals, 0.95)
	p99 := linearQuantile(vals, 0.99)
	maxVal := vals[len(vals)-1]

	scaled := p95 * margin
	if math.IsNaN(scaled) || math.IsInf(scaled, 0) {
		return NoiseFloor{}, fmt.Errorf("benchfmt: calibrate noise floor: floor overflow")
	}
	floorVal := math.Max(scaled, cfg.MinFloor)

	return NoiseFloor{
		Schema:   NoiseFloorSchema,
		Metric:   metric,
		Regime:   regime,
		N:        len(samples),
		Median:   median,
		MAD:      mad,
		P95:      p95,
		P99:      p99,
		Max:      maxVal,
		Margin:   margin,
		MinFloor: cfg.MinFloor,
		Floor:    floorVal,
	}, nil
}

// Validate checks that f is a well-formed, finite noise-floor/v1 record.
func (f NoiseFloor) Validate() error {
	if f.Schema != NoiseFloorSchema {
		return fmt.Errorf("benchfmt: unsupported noise floor schema %q (want %q)", f.Schema, NoiseFloorSchema)
	}
	if !text(f.Metric) {
		return fmt.Errorf("benchfmt: noise floor requires valid metric")
	}
	if !text(f.Regime) {
		return fmt.Errorf("benchfmt: noise floor requires valid regime")
	}
	if f.N <= 0 {
		return fmt.Errorf("benchfmt: noise floor requires n >= 1, got %d", f.N)
	}
	for _, field := range []struct {
		name string
		val  float64
	}{
		{"median", f.Median},
		{"mad", f.MAD},
		{"p95", f.P95},
		{"p99", f.P99},
		{"max", f.Max},
		{"margin", f.Margin},
		{"min_floor", f.MinFloor},
		{"floor", f.Floor},
	} {
		if math.IsNaN(field.val) || math.IsInf(field.val, 0) {
			return fmt.Errorf("benchfmt: noise floor %s must be finite", field.name)
		}
		if field.val < 0 {
			return fmt.Errorf("benchfmt: noise floor %s must be >= 0", field.name)
		}
	}
	if f.Margin < 1 {
		return fmt.Errorf("benchfmt: noise floor margin %g must be >= 1", f.Margin)
	}
	if f.Median > f.Max || f.P95 > f.P99 || f.P99 > f.Max {
		return fmt.Errorf("benchfmt: noise floor quantiles are not monotonic")
	}
	if f.Floor < f.MinFloor {
		return fmt.Errorf("benchfmt: noise floor %g is below min_floor %g", f.Floor, f.MinFloor)
	}
	return nil
}

// EvaluateAgainstFloor compares an observed metric value (using its magnitude
// math.Abs(observed)) against a calibrated NoiseFloor. It returns WITHIN_NOISE
// when |observed| <= floor.Floor, ABOVE_FLOOR when |observed| > floor.Floor,
// and UNPROVEN whenever observed is non-finite, floor is invalid/uncalibrated,
// or a nonzero observation is evaluated against a zero floor.
func EvaluateAgainstFloor(observed float64, floor NoiseFloor) FloorVerdict {
	v := FloorVerdict{
		Metric:     floor.Metric,
		Regime:     floor.Regime,
		Observed:   observed,
		Floor:      floor.Floor,
		MarginUsed: floor.Margin,
	}
	if math.IsNaN(observed) || math.IsInf(observed, 0) {
		v.Status = VerdictUnproven
		v.Reason = "observed value is not finite"
		return v
	}
	if err := floor.Validate(); err != nil {
		v.Status = VerdictUnproven
		v.Reason = err.Error()
		return v
	}
	absObs := math.Abs(observed)
	if floor.Floor == 0 {
		if absObs == 0 {
			v.Status = VerdictWithinNoise
			v.RatioToFloor = 0
			return v
		}
		v.Status = VerdictUnproven
		v.Reason = "calibrated floor is zero; set min_floor > 0 to evaluate nonzero observations"
		return v
	}
	ratio := absObs / floor.Floor
	if math.IsNaN(ratio) || math.IsInf(ratio, 0) {
		v.Status = VerdictUnproven
		v.Reason = "ratio to floor overflow"
		return v
	}
	v.RatioToFloor = ratio
	if absObs <= floor.Floor {
		v.Status = VerdictWithinNoise
	} else {
		v.Status = VerdictAboveFloor
	}
	return v
}

// EncodeNoiseFloor validates floor and writes its canonical noise-floor/v1 JSON
// representation to w. Invalid input writes nothing.
func EncodeNoiseFloor(w io.Writer, floor NoiseFloor) error {
	if err := floor.Validate(); err != nil {
		return err
	}
	data, err := json.Marshal(floor)
	if err != nil {
		return fmt.Errorf("benchfmt: encode noise floor: %w", err)
	}
	var out bytes.Buffer
	out.Write(data)
	out.WriteByte('\n')
	_, err = out.WriteTo(w)
	return err
}

// DecodeNoiseFloor reads one canonical noise-floor/v1 JSON document, rejecting
// unknown fields, unsupported schemas, trailing documents, invalid statistics,
// and inputs larger than 64 MiB.
func DecodeNoiseFloor(r io.Reader) (NoiseFloor, error) {
	return decodeNoiseFloorLimit(r, maxInputBytes)
}

func decodeNoiseFloorLimit(r io.Reader, limit int64) (NoiseFloor, error) {
	var floor NoiseFloor
	input := &io.LimitedReader{R: r, N: limit + 1}
	d := json.NewDecoder(input)
	d.DisallowUnknownFields()
	err := d.Decode(&floor)
	if input.N == 0 {
		return NoiseFloor{}, fmt.Errorf("benchfmt: input exceeds %d bytes", limit)
	}
	if err != nil {
		return NoiseFloor{}, fmt.Errorf("benchfmt: decode noise floor: %w", err)
	}
	var extra any
	err = d.Decode(&extra)
	if input.N == 0 {
		return NoiseFloor{}, fmt.Errorf("benchfmt: input exceeds %d bytes", limit)
	}
	if err != io.EOF {
		if err == nil {
			err = fmt.Errorf("trailing JSON document")
		}
		return NoiseFloor{}, fmt.Errorf("benchfmt: decode noise floor: %w", err)
	}
	if err := floor.Validate(); err != nil {
		return NoiseFloor{}, err
	}
	return floor, nil
}

// linearQuantile computes the empirical q-quantile (0 <= q <= 1) of a non-empty
// ascending slice using R-7 linear interpolation.
func linearQuantile(sorted []float64, q float64) float64 {
	if len(sorted) == 1 {
		return sorted[0]
	}
	idx := q * float64(len(sorted)-1)
	lo := int(math.Floor(idx))
	hi := int(math.Ceil(idx))
	if lo == hi {
		return sorted[lo]
	}
	frac := idx - float64(lo)
	return sorted[lo] + frac*(sorted[hi]-sorted[lo])
}
