package benchfmt

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"strings"
	"sync"
	"testing"
)

func ExampleCalibrateNoiseFloor() {
	samples := []NullSample{
		{Metric: "kl_divergence", Regime: RegimeTP1VsTP4, Value: 0.08},
		{Metric: "kl_divergence", Regime: RegimeTP1VsTP4, Value: 0.10},
		{Metric: "kl_divergence", Regime: RegimeTP1VsTP4, Value: 0.12},
		{Metric: "kl_divergence", Regime: RegimeTP1VsTP4, Value: 0.14},
	}
	floor, err := CalibrateNoiseFloor(samples, NoiseFloorConfig{Margin: 1.25})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	vOK := EvaluateAgainstFloor(0.14, floor)
	vReg := EvaluateAgainstFloor(0.35, floor)
	fmt.Printf("%s %s %s\n", floor.Schema, vOK.Status, vReg.Status)
	// Output: noise-floor/v1 WITHIN_NOISE ABOVE_FLOOR
}

func ExampleEvaluateAgainstFloor() {
	samples := []NullSample{
		{Metric: "latency_delta_pct", Regime: RegimeStockRepeat, Value: -1.2},
		{Metric: "latency_delta_pct", Regime: RegimeStockRepeat, Value: -0.4},
		{Metric: "latency_delta_pct", Regime: RegimeStockRepeat, Value: 0.8},
		{Metric: "latency_delta_pct", Regime: RegimeStockRepeat, Value: 1.2},
	}
	floor, _ := CalibrateNoiseFloor(samples, NoiseFloorConfig{Margin: 1.25})
	v := EvaluateAgainstFloor(1.0, floor)
	fmt.Printf("%s regime=%s margin=%.2f\n", v.Status, v.Regime, v.MarginUsed)
	// Output: WITHIN_NOISE regime=stock_repeat margin=1.25
}

func approxEqual(a, b, tol float64) bool {
	return math.Abs(a-b) <= tol
}

func TestCalibrateNoiseFloorTP1VsTP4KL(t *testing.T) {
	// Stock TP1 vs TP4 KL null distribution spanning 0.08..0.14.
	// A fixed threshold of KL <= 0.10 wrongly rejects valid stock TP1-vs-TP4 runs.
	raw := []float64{0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14}
	samples := make([]NullSample, len(raw))
	for i, v := range raw {
		samples[i] = NullSample{
			Metric: "kl_divergence",
			Regime: RegimeTP1VsTP4,
			Value:  v,
		}
	}

	cal := NoiseFloorCalibrator{Config: NoiseFloorConfig{
		Margin:     1.25,
		MinFloor:   0.01,
		MinSamples: 5,
	}}
	floor, err := cal.Calibrate(samples)
	if err != nil {
		t.Fatalf("Calibrate: %v", err)
	}

	if floor.Schema != NoiseFloorSchema {
		t.Fatalf("schema = %q, want %q", floor.Schema, NoiseFloorSchema)
	}
	if floor.N != 7 {
		t.Fatalf("n = %d, want 7", floor.N)
	}
	if !approxEqual(floor.Median, 0.11, 1e-12) {
		t.Fatalf("median = %g, want 0.11", floor.Median)
	}
	if !approxEqual(floor.MAD, 0.02, 1e-12) {
		t.Fatalf("mad = %g, want 0.02", floor.MAD)
	}
	// Linear quantile on 7 points (indices 0..6):
	// p95 -> idx 5.7 -> 0.13 + 0.7*(0.14-0.13) = 0.137
	// p99 -> idx 5.94 -> 0.13 + 0.94*(0.14-0.13) = 0.1394
	wantP95 := 0.137
	wantP99 := 0.1394
	wantFloor := wantP95 * 1.25
	if !approxEqual(floor.P95, wantP95, 1e-12) {
		t.Fatalf("p95 = %g, want %g", floor.P95, wantP95)
	}
	if !approxEqual(floor.P99, wantP99, 1e-12) {
		t.Fatalf("p99 = %g, want %g", floor.P99, wantP99)
	}
	if !approxEqual(floor.Max, 0.14, 1e-12) {
		t.Fatalf("max = %g, want 0.14", floor.Max)
	}
	if !approxEqual(floor.Floor, wantFloor, 1e-12) {
		t.Fatalf("floor = %g, want %g", floor.Floor, wantFloor)
	}

	for _, tc := range []struct {
		name       string
		observed   float64
		wantStatus VerdictStatus
	}{
		{"tp1_vs_tp4_median_above_fixed_0.10", 0.11, VerdictWithinNoise},
		{"tp1_vs_tp4_upper_tail_0.14", 0.14, VerdictWithinNoise},
		{"at_exact_calibrated_floor", wantFloor, VerdictWithinNoise},
		{"real_regression_0.35", 0.35, VerdictAboveFloor},
	} {
		t.Run(tc.name, func(t *testing.T) {
			v := cal.Evaluate(tc.observed, floor)
			if v.Status != tc.wantStatus {
				t.Fatalf("status = %s, want %s (floor=%g, ratio=%g)", v.Status, tc.wantStatus, v.Floor, v.RatioToFloor)
			}
			if v.Regime != RegimeTP1VsTP4 {
				t.Fatalf("regime = %q, want %q", v.Regime, RegimeTP1VsTP4)
			}
			if v.MarginUsed != 1.25 {
				t.Fatalf("margin_used = %g, want 1.25", v.MarginUsed)
			}
			wantRatio := math.Abs(tc.observed) / floor.Floor
			if !approxEqual(v.RatioToFloor, wantRatio, 1e-12) {
				t.Fatalf("ratio_to_floor = %g, want %g", v.RatioToFloor, wantRatio)
			}
		})
	}
}

func TestCalibrateNoiseFloorLatencyStockRepeat(t *testing.T) {
	// Latency stock-repeat null distribution with symmetric +-1.2% deltas.
	raw := []float64{-1.2, -0.9, -0.4, 0.2, 0.7, 1.1, 1.2}
	samples := make([]NullSample, len(raw))
	for i, v := range raw {
		samples[i] = NullSample{
			Metric: "latency_delta_pct",
			Regime: RegimeStockRepeat,
			Value:  v,
		}
	}

	floor, err := CalibrateNoiseFloor(samples, NoiseFloorConfig{})
	if err != nil {
		t.Fatalf("CalibrateNoiseFloor: %v", err)
	}
	if floor.Margin != DefaultNoiseFloorMargin {
		t.Fatalf("margin = %g, want default %g", floor.Margin, DefaultNoiseFloorMargin)
	}
	// Abs sorted: [0.2, 0.4, 0.7, 0.9, 1.1, 1.2, 1.2]
	// p95 -> idx 5.7 -> 1.2, floor = 1.2 * 1.25 = 1.5
	if !approxEqual(floor.P95, 1.2, 1e-12) {
		t.Fatalf("p95 = %g, want 1.2", floor.P95)
	}
	if !approxEqual(floor.Floor, 1.5, 1e-12) {
		t.Fatalf("floor = %g, want 1.5", floor.Floor)
	}

	for _, tc := range []struct {
		name       string
		observed   float64
		wantStatus VerdictStatus
	}{
		{"candidate_plus_1.0_pct", +1.0, VerdictWithinNoise},
		{"candidate_minus_1.0_pct", -1.0, VerdictWithinNoise},
		{"candidate_plus_6.5_pct", +6.5, VerdictAboveFloor},
		{"candidate_minus_6.5_pct", -6.5, VerdictAboveFloor},
	} {
		t.Run(tc.name, func(t *testing.T) {
			v := EvaluateAgainstFloor(tc.observed, floor)
			if v.Status != tc.wantStatus {
				t.Fatalf("status = %s, want %s (ratio=%g)", v.Status, tc.wantStatus, v.RatioToFloor)
			}
			if v.Regime != RegimeStockRepeat {
				t.Fatalf("regime = %q, want %q", v.Regime, RegimeStockRepeat)
			}
			if v.MarginUsed != DefaultNoiseFloorMargin {
				t.Fatalf("margin_used = %g, want %g", v.MarginUsed, DefaultNoiseFloorMargin)
			}
			wantRatio := math.Abs(tc.observed) / floor.Floor
			if !approxEqual(v.RatioToFloor, wantRatio, 1e-12) {
				t.Fatalf("ratio_to_floor = %g, want %g", v.RatioToFloor, wantRatio)
			}
		})
	}
}

func TestCalibrateNoiseFloorMinFloorClamp(t *testing.T) {
	samples := []NullSample{
		{Metric: "token_flip_rate", Regime: RegimeSeedRepeat, Value: 0},
		{Metric: "token_flip_rate", Regime: RegimeSeedRepeat, Value: 0},
		{Metric: "token_flip_rate", Regime: RegimeSeedRepeat, Value: 0},
	}
	floor, err := CalibrateNoiseFloor(samples, NoiseFloorConfig{
		Margin:   1.5,
		MinFloor: 0.002,
	})
	if err != nil {
		t.Fatalf("CalibrateNoiseFloor: %v", err)
	}
	if floor.P95 != 0 || floor.Floor != 0.002 {
		t.Fatalf("p95=%g floor=%g, want p95=0 floor=0.002", floor.P95, floor.Floor)
	}
	if v := EvaluateAgainstFloor(0.001, floor); v.Status != VerdictWithinNoise {
		t.Fatalf("0.001 status = %s, want WITHIN_NOISE", v.Status)
	}
	if v := EvaluateAgainstFloor(0.005, floor); v.Status != VerdictAboveFloor {
		t.Fatalf("0.005 status = %s, want ABOVE_FLOOR", v.Status)
	}
}

func TestCalibrateNoiseFloorRejectsInvalidInputs(t *testing.T) {
	valid3 := []NullSample{
		{Metric: "linf_err", Regime: RegimeStockRepeat, Value: 1e-4},
		{Metric: "linf_err", Regime: RegimeStockRepeat, Value: 2e-4},
		{Metric: "linf_err", Regime: RegimeStockRepeat, Value: 3e-4},
	}

	for _, tc := range []struct {
		name    string
		samples []NullSample
		cfg     NoiseFloorConfig
	}{
		{"nil_samples", nil, NoiseFloorConfig{}},
		{"empty_samples", []NullSample{}, NoiseFloorConfig{}},
		{"under_sampled_default", valid3[:2], NoiseFloorConfig{}},
		{"under_sampled_custom", valid3, NoiseFloorConfig{MinSamples: 5}},
		{"nan_sample", []NullSample{
			{Metric: "kl", Regime: RegimeStockRepeat, Value: 0.1},
			{Metric: "kl", Regime: RegimeStockRepeat, Value: math.NaN()},
			{Metric: "kl", Regime: RegimeStockRepeat, Value: 0.2},
		}, NoiseFloorConfig{}},
		{"pos_inf_sample", []NullSample{
			{Metric: "kl", Regime: RegimeStockRepeat, Value: 0.1},
			{Metric: "kl", Regime: RegimeStockRepeat, Value: math.Inf(1)},
			{Metric: "kl", Regime: RegimeStockRepeat, Value: 0.2},
		}, NoiseFloorConfig{}},
		{"neg_inf_sample", []NullSample{
			{Metric: "kl", Regime: RegimeStockRepeat, Value: 0.1},
			{Metric: "kl", Regime: RegimeStockRepeat, Value: math.Inf(-1)},
			{Metric: "kl", Regime: RegimeStockRepeat, Value: 0.2},
		}, NoiseFloorConfig{}},
		{"empty_metric", []NullSample{
			{Metric: "", Regime: RegimeStockRepeat, Value: 0.1},
			{Metric: "", Regime: RegimeStockRepeat, Value: 0.2},
			{Metric: "", Regime: RegimeStockRepeat, Value: 0.3},
		}, NoiseFloorConfig{}},
		{"control_char_metric", []NullSample{
			{Metric: "kl\n", Regime: RegimeStockRepeat, Value: 0.1},
			{Metric: "kl\n", Regime: RegimeStockRepeat, Value: 0.2},
			{Metric: "kl\n", Regime: RegimeStockRepeat, Value: 0.3},
		}, NoiseFloorConfig{}},
		{"empty_regime", []NullSample{
			{Metric: "kl", Regime: "   ", Value: 0.1},
			{Metric: "kl", Regime: "   ", Value: 0.2},
			{Metric: "kl", Regime: "   ", Value: 0.3},
		}, NoiseFloorConfig{}},
		{"mixed_metrics", []NullSample{
			{Metric: "kl", Regime: RegimeStockRepeat, Value: 0.1},
			{Metric: "linf", Regime: RegimeStockRepeat, Value: 0.2},
			{Metric: "kl", Regime: RegimeStockRepeat, Value: 0.3},
		}, NoiseFloorConfig{}},
		{"mixed_regimes", []NullSample{
			{Metric: "kl", Regime: RegimeStockRepeat, Value: 0.1},
			{Metric: "kl", Regime: RegimeTP1VsTP4, Value: 0.2},
			{Metric: "kl", Regime: RegimeStockRepeat, Value: 0.3},
		}, NoiseFloorConfig{}},
		{"margin_below_one", valid3, NoiseFloorConfig{Margin: 0.9}},
		{"negative_margin", valid3, NoiseFloorConfig{Margin: -1.5}},
		{"nan_margin", valid3, NoiseFloorConfig{Margin: math.NaN()}},
		{"inf_margin", valid3, NoiseFloorConfig{Margin: math.Inf(1)}},
		{"negative_min_floor", valid3, NoiseFloorConfig{MinFloor: -0.01}},
		{"nan_min_floor", valid3, NoiseFloorConfig{MinFloor: math.NaN()}},
		{"inf_min_floor", valid3, NoiseFloorConfig{MinFloor: math.Inf(1)}},
		{"negative_min_samples", valid3, NoiseFloorConfig{MinSamples: -1}},
		{"floor_overflow", []NullSample{
			{Metric: "kl", Regime: RegimeStockRepeat, Value: math.MaxFloat64},
			{Metric: "kl", Regime: RegimeStockRepeat, Value: math.MaxFloat64},
			{Metric: "kl", Regime: RegimeStockRepeat, Value: math.MaxFloat64},
		}, NoiseFloorConfig{Margin: 2}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := CalibrateNoiseFloor(tc.samples, tc.cfg); err == nil {
				t.Fatalf("accepted invalid input %s", tc.name)
			}
		})
	}
}

func TestEvaluateAgainstFloorUnproven(t *testing.T) {
	validFloor, err := CalibrateNoiseFloor([]NullSample{
		{Metric: "kl", Regime: RegimeTP1VsTP4, Value: 0.08},
		{Metric: "kl", Regime: RegimeTP1VsTP4, Value: 0.10},
		{Metric: "kl", Regime: RegimeTP1VsTP4, Value: 0.12},
	}, NoiseFloorConfig{Margin: 1.25})
	if err != nil {
		t.Fatal(err)
	}

	zeroFloor, err := CalibrateNoiseFloor([]NullSample{
		{Metric: "token_flip_rate", Regime: RegimeStockRepeat, Value: 0},
		{Metric: "token_flip_rate", Regime: RegimeStockRepeat, Value: 0},
		{Metric: "token_flip_rate", Regime: RegimeStockRepeat, Value: 0},
	}, NoiseFloorConfig{})
	if err != nil {
		t.Fatal(err)
	}
	if v := EvaluateAgainstFloor(0, zeroFloor); v.Status != VerdictWithinNoise || v.RatioToFloor != 0 {
		t.Fatalf("zero on zero floor: got status=%s ratio=%g", v.Status, v.RatioToFloor)
	}

	for _, tc := range []struct {
		name     string
		observed float64
		floor    NoiseFloor
	}{
		{"nan_observed", math.NaN(), validFloor},
		{"pos_inf_observed", math.Inf(1), validFloor},
		{"neg_inf_observed", math.Inf(-1), validFloor},
		{"uncalibrated_zero_struct", 0.1, NoiseFloor{}},
		{"bad_schema", 0.1, func() NoiseFloor { f := validFloor; f.Schema = "noise-floor/v2"; return f }()},
		{"zero_n", 0.1, func() NoiseFloor { f := validFloor; f.N = 0; return f }()},
		{"nan_floor", 0.1, func() NoiseFloor { f := validFloor; f.Floor = math.NaN(); return f }()},
		{"negative_floor", 0.1, func() NoiseFloor { f := validFloor; f.Floor = -0.1; return f }()},
		{"margin_below_one", 0.1, func() NoiseFloor { f := validFloor; f.Margin = 0.5; return f }()},
		{"nonzero_against_zero_floor", 0.05, zeroFloor},
	} {
		t.Run(tc.name, func(t *testing.T) {
			v := EvaluateAgainstFloor(tc.observed, tc.floor)
			if v.Status != VerdictUnproven {
				t.Fatalf("status = %s, want UNPROVEN", v.Status)
			}
			if v.Reason == "" {
				t.Fatalf("expected non-empty reason for UNPROVEN")
			}
		})
	}
}

func TestNoiseFloorJSONRoundTripAndValidation(t *testing.T) {
	floor, err := CalibrateNoiseFloor([]NullSample{
		{Metric: "kl_divergence", Regime: RegimeTP1VsTP4, Value: 0.08},
		{Metric: "kl_divergence", Regime: RegimeTP1VsTP4, Value: 0.11},
		{Metric: "kl_divergence", Regime: RegimeTP1VsTP4, Value: 0.14},
	}, NoiseFloorConfig{Margin: 1.25, MinFloor: 0.01})
	if err != nil {
		t.Fatal(err)
	}

	var buf bytes.Buffer
	if err := EncodeNoiseFloor(&buf, floor); err != nil {
		t.Fatalf("EncodeNoiseFloor: %v", err)
	}
	if !strings.Contains(buf.String(), `"schema":"noise-floor/v1"`) {
		t.Fatalf("missing schema in encoded JSON: %s", buf.String())
	}

	got, err := DecodeNoiseFloor(&buf)
	if err != nil {
		t.Fatalf("DecodeNoiseFloor: %v", err)
	}
	if got != floor {
		t.Fatalf("round-trip mismatch:\ngot:  %+v\nwant: %+v", got, floor)
	}

	// Invalid NoiseFloor writes nothing atomically.
	var badOut bytes.Buffer
	if err := EncodeNoiseFloor(&badOut, NoiseFloor{}); err == nil || badOut.Len() != 0 {
		t.Fatalf("EncodeNoiseFloor wrote %d bytes on invalid floor (err=%v)", badOut.Len(), err)
	}

	for _, tc := range []struct {
		name  string
		input string
	}{
		{"unknown_field", `{"schema":"noise-floor/v1","metric":"kl","regime":"stock_repeat","n":3,"median":0.1,"mad":0.01,"p95":0.12,"p99":0.13,"max":0.14,"margin":1.25,"min_floor":0,"floor":0.15,"extra":1}`},
		{"wrong_schema", `{"schema":"noise-floor/v2","metric":"kl","regime":"stock_repeat","n":3,"median":0.1,"mad":0.01,"p95":0.12,"p99":0.13,"max":0.14,"margin":1.25,"min_floor":0,"floor":0.15}`},
		{"trailing_doc", `{"schema":"noise-floor/v1","metric":"kl","regime":"stock_repeat","n":3,"median":0.1,"mad":0.01,"p95":0.12,"p99":0.13,"max":0.14,"margin":1.25,"min_floor":0,"floor":0.15} {}`},
		{"non_monotonic_quantiles", `{"schema":"noise-floor/v1","metric":"kl","regime":"stock_repeat","n":3,"median":0.1,"mad":0.01,"p95":0.20,"p99":0.13,"max":0.14,"margin":1.25,"min_floor":0,"floor":0.25}`},
		{"floor_below_min_floor", `{"schema":"noise-floor/v1","metric":"kl","regime":"stock_repeat","n":3,"median":0.1,"mad":0.01,"p95":0.12,"p99":0.13,"max":0.14,"margin":1.25,"min_floor":0.5,"floor":0.15}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := DecodeNoiseFloor(strings.NewReader(tc.input)); err == nil {
				t.Fatalf("accepted invalid JSON %s", tc.name)
			}
		})
	}

	// Bounded input check matching benchfmt.Decode.
	r := &endlessSpaces{}
	if _, err := decodeNoiseFloorLimit(r, 32); err == nil || !strings.Contains(err.Error(), "input exceeds") {
		t.Fatalf("unbounded reader: %v", err)
	}
	if r.read != 33 {
		t.Fatalf("read %d bytes, want 33", r.read)
	}
}

func TestNoiseFloorCalibratorConcurrent(t *testing.T) {
	samples := []NullSample{
		{Metric: "kl_divergence", Regime: RegimeTP1VsTP4, Value: 0.08},
		{Metric: "kl_divergence", Regime: RegimeTP1VsTP4, Value: 0.10},
		{Metric: "kl_divergence", Regime: RegimeTP1VsTP4, Value: 0.12},
		{Metric: "kl_divergence", Regime: RegimeTP1VsTP4, Value: 0.14},
	}
	cal := NoiseFloorCalibrator{Config: NoiseFloorConfig{Margin: 1.25}}

	var wg sync.WaitGroup
	errs := make(chan error, 16)
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			floor, err := cal.Calibrate(samples)
			if err != nil {
				errs <- err
				return
			}
			if v := cal.Evaluate(0.14, floor); v.Status != VerdictWithinNoise {
				errs <- fmt.Errorf("expected WITHIN_NOISE, got %s", v.Status)
				return
			}
			if v := cal.Evaluate(0.35, floor); v.Status != VerdictAboveFloor {
				errs <- fmt.Errorf("expected ABOVE_FLOOR, got %s", v.Status)
				return
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}
}

func TestNoiseFloorRegimeSplit(t *testing.T) {
	for _, tt := range []struct {
		name    string
		repeats []float64
		split   bool
	}{
		{"distinct", []float64{184, 215, 185, 212, 217}, true},
		{"one outlier", []float64{183, 184, 184.5, 185, 217}, false},
		{"continuous", []float64{184, 190, 197, 201, 213}, false},
		{"small jitter", []float64{184, 184, 184.1, 184.1}, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			samples := make([]NullSample, len(tt.repeats))
			for i, v := range tt.repeats {
				samples[i] = NullSample{Metric: "latency", Regime: RegimeStockRepeat, Value: v}
			}
			floor, err := CalibrateNoiseFloor(samples, NoiseFloorConfig{})
			if errors.Is(err, ErrNoiseFloorRegimeSplit) != tt.split || (!tt.split && err != nil) {
				t.Fatalf("CalibrateNoiseFloor = %+v, %v; want split=%t", floor, err, tt.split)
			}
			got, err := QualifyAgainstBaseline("latency", tt.repeats, 186, NoiseFloorConfig{})
			if tt.split && (got.Status != VerdictUnproven || got.Floor != 0 || !errors.Is(err, ErrNoiseFloorRegimeSplit)) {
				t.Fatalf("QualifyAgainstBaseline = %+v, %v; want UNPROVEN with no floor", got, err)
			}
			if !tt.split && (got.Status == VerdictUnproven || err != nil) {
				t.Fatalf("QualifyAgainstBaseline = %+v, %v; want calibrated verdict", got, err)
			}
		})
	}
}

func TestNoiseFloorOpposedSignedRegimes(t *testing.T) {
	samples := []NullSample{
		{Metric: "latency_delta", Regime: RegimeStockRepeat, Value: -0.08},
		{Metric: "latency_delta", Regime: RegimeStockRepeat, Value: 0.08},
		{Metric: "latency_delta", Regime: RegimeStockRepeat, Value: -0.08},
		{Metric: "latency_delta", Regime: RegimeStockRepeat, Value: 0.08},
	}
	floor, err := CalibrateNoiseFloor(samples, NoiseFloorConfig{})
	if !errors.Is(err, ErrNoiseFloorRegimeSplit) || floor != (NoiseFloor{}) {
		t.Fatalf("CalibrateNoiseFloor = %+v, %v; want a regime split and no floor", floor, err)
	}
}

func ExampleQualifyAgainstBaseline() {
	verdict, _ := QualifyAgainstBaseline("latency", []float64{99, 100, 101}, 104, NoiseFloorConfig{})
	fmt.Println(verdict.Status)
	// Output: ABOVE_FLOOR
}
