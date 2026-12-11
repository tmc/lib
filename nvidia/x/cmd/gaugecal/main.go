// Command gaugecal analyzes a cold-restart and fixed-cadence calibration trace.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/timing"
)

type trace struct {
	Source     string               `json:"source"`
	Effect     *float64             `json:"effect,omitempty"`
	Reference  *float64             `json:"reference,omitempty"`
	Sessions   [][]timing.GaugePair `json:"sessions"`
	ABBABlocks []timing.Block       `json:"abba_blocks,omitempty"`
	Series     series               `json:"series"`
}

type series struct {
	Interval float64   `json:"interval_seconds"`
	Values   []float64 `json:"values"`
}

type report struct {
	Source        string                `json:"source"`
	InputSHA256   string                `json:"input_sha256"`
	Unit          string                `json:"unit"`
	Effect        *float64              `json:"effect,omitempty"`
	Reference     *float64              `json:"reference,omitempty"`
	Gauge         *timing.GaugeEstimate `json:"gauge,omitempty"`
	GRR           *float64              `json:"grr,omitempty"`
	GRRStatus     string                `json:"grr_status"`
	MREFraction   *float64              `json:"mre_fraction,omitempty"`
	MREPrediction bounds                `json:"mre_prediction_fraction"`
	MREComparison string                `json:"mre_comparison"`
	ABBABlocks    int                   `json:"abba_blocks"`
	SeriesSeconds float64               `json:"series_seconds"`
	Allan         []timing.AllanPoint   `json:"allan"`
	TauStar       *float64              `json:"tau_star_seconds,omitempty"`
	TauPrediction bounds                `json:"tau_prediction_seconds"`
	TauComparison string                `json:"tau_comparison"`
	Missing       []string              `json:"missing,omitempty"`
}

type bounds struct {
	Low  float64 `json:"low"`
	High float64 `json:"high"`
}

func (b bounds) compare(x *float64) string {
	switch {
	case x == nil:
		return "unmeasured"
	case *x < b.Low:
		return "below_prediction"
	case *x > b.High:
		return "above_prediction"
	default:
		return "within_prediction"
	}
}

func isABBATimingSource(source string) bool {
	switch source {
	case "cuda-abba", "gpu-abba", "gb10-abba":
		return true
	}
	if prefix, ok := strings.CutSuffix(source, "-abba"); ok {
		if _, err := cuda.ParseSM(prefix); err == nil {
			return true
		}
	}
	return false
}

func analyze(t trace) (report, error) {
	r := report{Source: t.Source, Effect: t.Effect, Reference: t.Reference, GRRStatus: "unmeasured"}
	abbaSource := isABBATimingSource(t.Source)
	switch {
	case abbaSource:
		r.Unit, r.MREPrediction, r.TauPrediction = "us", bounds{0.02, 0.02}, bounds{30, 60}
	case t.Source == "m4max-ioreport":
		r.Unit, r.MREPrediction, r.TauPrediction = "mJ", bounds{0.05, 0.08}, bounds{5, 15}
	default:
		return report{}, fmt.Errorf("unknown source %q", t.Source)
	}
	for _, field := range []struct {
		name  string
		value *float64
	}{{"effect", t.Effect}, {"reference", t.Reference}} {
		if field.value == nil {
			r.Missing = append(r.Missing, field.name)
		} else if !positive(*field.value) {
			return report{}, fmt.Errorf("%s must be finite and positive", field.name)
		}
	}
	for i, block := range t.ABBABlocks {
		if !abbaSource {
			return report{}, errors.New("abba blocks require an abba timing source")
		}
		if _, err := block.Ratio(0, timing.Geometric); err != nil {
			return report{}, fmt.Errorf("abba block %d: %w", i+1, err)
		}
	}
	r.ABBABlocks = len(t.ABBABlocks)
	if abbaSource && r.ABBABlocks == 0 {
		r.Missing = append(r.Missing, "abba_blocks")
	}
	if len(t.Sessions) == 0 {
		r.Missing = append(r.Missing, "cold_restart_sessions")
	} else {
		if abbaSource {
			for i, pairs := range t.Sessions {
				for j, p := range pairs {
					if !positive(p.A1) || !positive(p.A2) {
						return report{}, fmt.Errorf("restart %d pair %d: device times must be finite and positive", i+1, j+1)
					}
				}
			}
		}
		gauge, err := timing.GaugeRR(t.Sessions)
		if err != nil {
			return report{}, fmt.Errorf("gauge r&r: %w", err)
		}
		r.Gauge = &gauge
		if t.Effect != nil {
			ratio := gauge.Sigma / *t.Effect
			if math.IsInf(ratio, 0) {
				return report{}, errors.New("grr ratio overflowed")
			}
			r.GRR = &ratio
			switch {
			case ratio > 0.30:
				r.GRRStatus = "fault"
			case ratio > 0.10:
				r.GRRStatus = "over_threshold"
			default:
				r.GRRStatus = "pass"
			}
		}
		if t.Reference != nil {
			fraction := gauge.MRE / *t.Reference
			if math.IsInf(fraction, 0) {
				return report{}, errors.New("mre fraction overflowed")
			}
			r.MREFraction = &fraction
		}
	}
	if err := analyzeSeries(t.Series, &r); err != nil {
		return report{}, err
	}
	r.MREComparison = r.MREPrediction.compare(r.MREFraction)
	r.TauComparison = r.TauPrediction.compare(r.TauStar)
	return r, nil
}

func analyzeSeries(s series, r *report) error {
	if len(s.Values) == 0 {
		r.Missing = append(r.Missing, "allan_series")
		return nil
	}
	if !positive(s.Interval) {
		return errors.New("series interval must be finite and positive")
	}
	for i, x := range s.Values {
		if x < 0 || math.IsNaN(x) || math.IsInf(x, 0) {
			return fmt.Errorf("series reading %d must be finite and nonnegative", i+1)
		}
		if x == 0 && isABBATimingSource(r.Source) {
			return fmt.Errorf("series reading %d must be a positive device time", i+1)
		}
	}
	r.SeriesSeconds = s.Interval * float64(len(s.Values))
	if math.IsInf(r.SeriesSeconds, 0) {
		return errors.New("series duration overflowed")
	}
	if r.SeriesSeconds < 900 {
		r.Missing = append(r.Missing, "uninterrupted_15_minute_series")
	}
	grid := [...]float64{0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 300}
	for _, tau := range grid {
		exact := tau / s.Interval
		block := math.Round(exact)
		if block < 1 || block > float64(len(s.Values)/3) || math.Abs(exact-block) > 1e-9 {
			continue
		}
		point, err := timing.AllanVariance(s.Values, s.Interval, int(block))
		if err != nil {
			return fmt.Errorf("allan variance: %w", err)
		}
		r.Allan = append(r.Allan, point)
	}
	if len(r.Allan) != len(grid) {
		r.Missing = append(r.Missing, "complete_allan_sweep")
	}
	// Report a candidate knee only for a strict interior global minimum.
	// Flat, monotone and edge-minimum curves leave the knee unresolved.
	minimum, unique := 0, true
	for i := 1; i < len(r.Allan); i++ {
		switch a, b := r.Allan[i].Variance, r.Allan[minimum].Variance; {
		case a < b:
			minimum, unique = i, true
		case a == b:
			unique = false
		}
	}
	if unique && minimum > 0 && minimum < len(r.Allan)-1 {
		r.TauStar = &r.Allan[minimum].Tau
		return nil
	}
	r.Missing = append(r.Missing, "resolved_tau_star")
	return nil
}

func positive(x float64) bool { return x > 0 && !math.IsInf(x, 0) }

func run(in io.Reader, out io.Writer) error {
	raw, err := io.ReadAll(in)
	if err != nil {
		return err
	}
	d := json.NewDecoder(bytes.NewReader(raw))
	d.DisallowUnknownFields()
	var t trace
	if err := d.Decode(&t); err != nil {
		return err
	}
	if err := d.Decode(new(json.RawMessage)); err != io.EOF {
		return errors.New("expected exactly one JSON trace")
	}
	r, err := analyze(t)
	if err != nil {
		return err
	}
	r.InputSHA256 = fmt.Sprintf("%x", sha256.Sum256(raw))
	e := json.NewEncoder(out)
	e.SetIndent("", "  ")
	return e.Encode(r)
}

func main() {
	if len(os.Args) != 1 {
		fmt.Fprintln(os.Stderr, "usage: gaugecal < trace.json > report.json")
		os.Exit(2)
	}
	if err := run(os.Stdin, os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, "gaugecal:", err)
		os.Exit(1)
	}
}
