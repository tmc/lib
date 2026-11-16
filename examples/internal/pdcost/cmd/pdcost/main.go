// Command pdcost fits, checks, and compares offline scheduling cost models.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/tmc/lib/examples/internal/pdcost"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
func run() error {
	mode := flag.String("mode", "fit", "fit, fit-spans, spans (print the capture), check, diff, split, or fit-steplog")
	input := flag.String("input", "", "capture JSON, spans JSONL, or first fitted model")
	output := flag.String("output", "", "fitted model destination")
	cuts := flag.String("cuts", "4,16,64", "inclusive decode-row band limits")
	maxError := flag.Float64("max-holdout-error-pct", -1, "explicit per-op and step error limit; negative disables fit gating")
	holdout := flag.String("holdout", "", "optional independent measured capture JSON")
	against := flag.String("against", "", "second model for diff")
	provenance := flag.String("provenance", "", "provenance JSON required by fit-spans")
	shuffleSeed := flag.Uint64("shuffle-seed", 0, "split: nonzero fits the shuffled-span control with this seed")
	maxMedian := flag.Float64("max-median-pct", -1, "split: inside-range per-configuration median step error limit; negative disables")
	maxP90 := flag.Float64("max-p90-pct", -1, "split: inside-range per-configuration p90 step error limit; negative disables")
	prefillWindow := flag.Int("prefill-window", 1, "fit-steplog: consecutive prefill steps per window")
	experts := flag.Int("experts", 0, "fit-steplog: MoE experts per layer; 0 for a dense model")
	topK := flag.Int("top-k", 0, "fit-steplog: MoE experts read per token")
	flag.Parse()
	if *input == "" {
		return fmt.Errorf("pdcost: -input required")
	}
	f, err := os.Open(*input)
	if err != nil {
		return fmt.Errorf("pdcost: open input: %w", err)
	}
	defer f.Close()
	encoder := json.NewEncoder(os.Stdout)
	encoder.SetIndent("", "  ")
	if *mode == "diff" {
		a, err := pdcost.Read(f)
		if err != nil {
			return err
		}
		bfile, err := os.Open(*against)
		if err != nil {
			return fmt.Errorf("pdcost: open comparison model: %w", err)
		}
		defer bfile.Close()
		b, err := pdcost.Read(bfile)
		if err != nil {
			return err
		}
		changes, err := pdcost.Diff(a, b)
		if err != nil {
			return err
		}
		return encoder.Encode(struct {
			BeforeKind string          `json:"before_measurement_kind"`
			AfterKind  string          `json:"after_measurement_kind"`
			Changes    []pdcost.Change `json:"changes"`
		}{a.Provenance.Kind, b.Provenance.Kind, changes})
	}
	if *mode == "fit-steplog" {
		var moe *pdcost.MoE
		if *experts > 0 {
			moe = &pdcost.MoE{Experts: *experts, TopK: *topK}
		}
		return runStepLog(f, *prefillWindow, moe, os.Stdout)
	}
	if *mode == "split" {
		bands, err := parseCuts(*cuts)
		if err != nil {
			return err
		}
		model, err := runSplit(f, bands, *shuffleSeed, *maxMedian, *maxP90, os.Stdout)
		if model != nil && *output != "" {
			if err := writeModel(*output, model); err != nil {
				return err
			}
		}
		return err
	}
	if *mode == "check" {
		if *maxError < 0 {
			return fmt.Errorf("pdcost: check requires -max-holdout-error-pct")
		}
		model, err := pdcost.Read(f)
		if err != nil {
			return err
		}
		hf, err := os.Open(*holdout)
		if err != nil {
			return fmt.Errorf("pdcost: open hold-out capture: %w", err)
		}
		defer hf.Close()
		capture, err := pdcost.ReadCapture(hf)
		if err != nil {
			return err
		}
		report, err := model.Evaluate(capture)
		if err != nil {
			return err
		}
		if err := encoder.Encode(struct {
			MeasurementKind string `json:"measurement_kind"`
			pdcost.Report
		}{model.Provenance.Kind, report}); err != nil {
			return err
		}
		return checkReport(report, *maxError)
	}
	hash := sha256.New()
	if _, err := io.Copy(hash, f); err != nil {
		return fmt.Errorf("pdcost: hash input: %w", err)
	}
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return fmt.Errorf("pdcost: rewind input: %w", err)
	}
	sourcePath, err := filepath.Abs(*input)
	if err != nil {
		return fmt.Errorf("pdcost: input path: %w", err)
	}
	inputSource := pdcost.Source{Path: sourcePath, SHA256: fmt.Sprintf("%x", hash.Sum(nil))}
	var capture pdcost.Capture
	switch *mode {
	case "fit":
		capture, err = pdcost.ReadCapture(f)
	case "fit-spans", "spans":
		pf, e := os.Open(*provenance)
		if e != nil {
			return fmt.Errorf("pdcost: open provenance: %w", e)
		}
		defer pf.Close()
		var p pdcost.Provenance
		d := json.NewDecoder(pf)
		d.DisallowUnknownFields()
		if e := d.Decode(&p); e != nil {
			return fmt.Errorf("pdcost: decode provenance: %w", e)
		}
		capture, err = pdcost.ReadSpans(f, p)
	default:
		return fmt.Errorf("pdcost: unknown mode %q", *mode)
	}
	if err != nil {
		return err
	}
	bands, err := parseCuts(*cuts)
	if err != nil {
		return err
	}
	capture.Provenance.Sources = append(capture.Provenance.Sources, inputSource)
	if *mode == "spans" {
		return encoder.Encode(capture)
	}
	model, err := pdcost.Fit(capture, bands)
	if err != nil {
		return err
	}
	var check *pdcost.Report
	if *holdout != "" {
		hf, err := os.Open(*holdout)
		if err != nil {
			return fmt.Errorf("pdcost: open hold-out capture: %w", err)
		}
		defer hf.Close()
		c, err := pdcost.ReadCapture(hf)
		if err != nil {
			return err
		}
		report, err := model.Evaluate(c)
		if err != nil {
			return err
		}
		if err := checkReport(report, *maxError); err != nil {
			return err
		}
		check = &report
	}
	if *output == "" {
		return fmt.Errorf("pdcost: -output required for fit")
	}
	if err := writeModel(*output, model); err != nil {
		return err
	}
	return encoder.Encode(struct {
		MeasurementKind string         `json:"measurement_kind"`
		Pieces          []pdcost.Piece `json:"fit"`
		Holdout         *pdcost.Report `json:"holdout,omitempty"`
	}{model.Provenance.Kind, model.Pieces, check})
}

func parseCuts(s string) ([]int, error) {
	var bands []int
	for _, raw := range strings.Split(s, ",") {
		n, err := strconv.Atoi(raw)
		if err != nil {
			return nil, fmt.Errorf("pdcost: parse cuts: %w", err)
		}
		bands = append(bands, n)
	}
	return bands, nil
}

// splitInput is the split mode's input: a split fixed before the fit and the
// measured captures of every configuration it names.
type splitInput struct {
	Split    pdcost.Split `json:"split"`
	Captures []struct {
		Config  pdcost.Config   `json:"config"`
		Capture json.RawMessage `json:"capture"`
	} `json:"captures"`
}

// runSplit fits the split, scores its held-out configurations, writes the
// report to w, and gates the inside column. With a nonzero seed, the fit
// configurations are replaced by their shuffled-span controls. The fitted
// model is returned even when the gate fails.
func runSplit(r io.Reader, cuts []int, seed uint64, maxMedian, maxP90 float64, w io.Writer) (*pdcost.Model, error) {
	var in splitInput
	d := json.NewDecoder(r)
	d.DisallowUnknownFields()
	if err := d.Decode(&in); err != nil {
		return nil, fmt.Errorf("pdcost: decode split input: %w", err)
	}
	fit := map[string]bool{}
	for _, name := range in.Split.Fit {
		fit[name] = true
	}
	var captures []pdcost.ConfigCapture
	for _, c := range in.Captures {
		capture, err := pdcost.ReadCapture(bytes.NewReader(c.Capture))
		if err != nil {
			return nil, fmt.Errorf("pdcost: configuration %q: %w", c.Config.Name, err)
		}
		if seed != 0 && fit[c.Config.Name] {
			capture = pdcost.Shuffled(capture, seed)
		}
		captures = append(captures, pdcost.ConfigCapture{Config: c.Config, Capture: capture})
	}
	model, err := pdcost.FitSplit(in.Split, captures, cuts)
	if err != nil {
		return nil, err
	}
	report, err := model.EvaluateSplit(captures)
	if err != nil {
		return nil, err
	}
	e := json.NewEncoder(w)
	e.SetIndent("", "  ")
	if err := e.Encode(struct {
		MeasurementKind string `json:"measurement_kind"`
		ShuffleSeed     uint64 `json:"shuffle_seed,omitempty"`
		pdcost.SplitReport
	}{model.Provenance.Kind, seed, report}); err != nil {
		return nil, err
	}
	return model, checkSplit(report, maxMedian, maxP90)
}

// checkSplit gates each inside-range configuration. Outside-range
// configurations are reported, not gated. A gate with no inside-range
// configuration fails: it would have checked nothing.
func checkSplit(r pdcost.SplitReport, maxMedian, maxP90 float64) error {
	if !finite(maxMedian) || !finite(maxP90) {
		return fmt.Errorf("pdcost: non-finite split error limit")
	}
	if maxMedian < 0 && maxP90 < 0 {
		return nil
	}
	if len(r.Inside) == 0 {
		return fmt.Errorf("pdcost: split %q has no held-out configuration inside the fitted range", r.Split)
	}
	for _, c := range r.Inside {
		if maxMedian >= 0 && c.StepMedianPercent > maxMedian {
			return fmt.Errorf("pdcost: %s median step error %.6g%% exceeds %.6g%%", c.Config, c.StepMedianPercent, maxMedian)
		}
		if maxP90 >= 0 && c.StepP90Percent > maxP90 {
			return fmt.Errorf("pdcost: %s p90 step error %.6g%% exceeds %.6g%%", c.Config, c.StepP90Percent, maxP90)
		}
	}
	return nil
}

func finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }

func checkReport(report pdcost.Report, limit float64) error {
	if math.IsNaN(limit) || math.IsInf(limit, 0) {
		return fmt.Errorf("pdcost: non-finite hold-out error limit")
	}
	if limit < 0 {
		return nil
	}
	if report.Steps.MaxPercent > limit {
		return fmt.Errorf("pdcost: hold-out step error %.6g%% exceeds %.6g%%", report.Steps.MaxPercent, limit)
	}
	for op, residual := range report.Ops {
		if residual.MaxPercent > limit {
			return fmt.Errorf("pdcost: hold-out op %s error %.6g%% exceeds %.6g%%", op, residual.MaxPercent, limit)
		}
	}
	if report.Extrapolated > 0 {
		return fmt.Errorf("pdcost: hold-out includes %d extrapolated predictions", report.Extrapolated)
	}
	return nil
}

func writeModel(path string, model *pdcost.Model) error {
	output, err := filepath.Abs(path)
	if err != nil {
		return fmt.Errorf("pdcost: output path: %w", err)
	}
	outputInfo, _ := os.Stat(output)
	if model != nil {
		for _, source := range model.Provenance.Sources {
			sourcePath, err := filepath.Abs(source.Path)
			if err != nil {
				return fmt.Errorf("pdcost: source path: %w", err)
			}
			sourceInfo, _ := os.Stat(sourcePath)
			if output == sourcePath || (outputInfo != nil && sourceInfo != nil && os.SameFile(outputInfo, sourceInfo)) {
				return fmt.Errorf("pdcost: output would overwrite fit source %q", source.Path)
			}
		}
	}
	file, err := os.CreateTemp(filepath.Dir(output), "."+filepath.Base(output)+".*")
	if err != nil {
		return fmt.Errorf("pdcost: create output model: %w", err)
	}
	defer os.Remove(file.Name())
	writeErr := pdcost.Write(file, model)
	closeErr := file.Close()
	if writeErr != nil {
		return fmt.Errorf("pdcost: write output model: %w", writeErr)
	}
	if closeErr != nil {
		return fmt.Errorf("pdcost: close output model: %w", closeErr)
	}
	if err := os.Rename(file.Name(), output); err != nil {
		return fmt.Errorf("pdcost: replace output model: %w", err)
	}
	return nil
}
