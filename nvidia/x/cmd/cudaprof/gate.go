package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

const gateUsage = "usage: cudaprof gate -base base.pprof[,...] -cand cand.pprof[,...] [-hw-receipt FILE[,...]] [-allow-hw-straggler] [-max-regress-pct 5.0] [-max-eager-regress-pp 5.0] [-max-overhead-tax moderate] [-window NAME [-name-windows a,b] [-window-file FILE]] [-rank-pattern RE] [-align clock|collective] [-allow-incomparable] [-allow-throttled] [-json]"

type gateOptions struct {
	base              []string
	cand              []string
	hwReceipts        []string
	maxRegressPct     float64
	maxEagerRegressPP float64
	maxOverheadTax    string
	window            windowFlags
	rankPattern       *regexp.Regexp
	align             advise.Alignment
	allowIncomparable bool
	allowThrottled    bool
	allowHWStraggler  bool
	json              bool
}

type gateCheck struct {
	Name      string   `json:"name"`
	Status    string   `json:"status"` // PASS, FAIL, WARN, SKIP
	BaseValue string   `json:"base_value,omitempty"`
	CandValue string   `json:"cand_value,omitempty"`
	DeltaPct  *float64 `json:"delta_pct,omitempty"`
	Threshold string   `json:"threshold,omitempty"`
	Detail    string   `json:"detail"`
}

type gateReport struct {
	Pass             bool                      `json:"pass"`
	Verdict          string                    `json:"verdict"`
	Base             []string                  `json:"base"`
	Cand             []string                  `json:"cand"`
	Checks           []gateCheck               `json:"checks"`
	Failures         []string                  `json:"failures,omitempty"`
	Comparison       advise.FleetCompareReport `json:"comparison"`
	HardwareBaseline *advise.HWBaselineSummary `json:"hardware_baseline,omitempty"`
}

func parseGateArgs(rawArgs []string) (gateOptions, cudaprof.Limits, error) {
	args, limits, err := parseReadLimits(rawArgs)
	if err != nil {
		return gateOptions{}, cudaprof.Limits{}, &exitCodeError{Code: 2, Err: err}
	}
	fs := flag.NewFlagSet("gate", flag.ContinueOnError)
	fs.SetOutput(io.Discard)

	var (
		listBase fleetPathList
		listCand fleetPathList
		listHW   fleetPathList
		rankPat  string
		align    string
		opts     gateOptions
	)
	fs.Var(&listBase, "base", "baseline capture path(s), comma-separated or repeatable")
	fs.Var(&listCand, "cand", "candidate capture path(s), comma-separated or repeatable")
	fs.Var(&listHW, "hw-receipt", "gpustraggler -json receipt path(s), comma-separated or repeatable")
	fs.Float64Var(&opts.maxRegressPct, "max-regress-pct", 5.0, "maximum allowed regression (%) for window and compute time")
	fs.Float64Var(&opts.maxEagerRegressPP, "max-eager-regress-pp", 5.0, "maximum allowed increase (percentage points) in eager kernel ratio")
	fs.StringVar(&opts.maxOverheadTax, "max-overhead-tax", "moderate", "maximum allowed profiler overhead tax level: low, moderate, or high")
	opts.window.register(fs)
	fs.StringVar(&rankPat, "rank-pattern", "", "regexp naming each worker rank from its command line")
	fs.StringVar(&align, "align", string(advise.AlignClock), "cross-rank alignment: clock or collective")
	fs.BoolVar(&opts.allowIncomparable, "allow-incomparable", false, "warn instead of failing on comparability issues")
	fs.BoolVar(&opts.allowThrottled, "allow-throttled", false, "warn instead of failing when NVML throttling is detected")
	fs.BoolVar(&opts.allowHWStraggler, "allow-hw-straggler", false, "warn instead of failing when gpustraggler receipt flags a slow or power-capped GPU")
	fs.BoolVar(&opts.json, "json", false, "emit JSON report")

	if err := fs.Parse(args); err != nil {
		return gateOptions{}, cudaprof.Limits{}, &exitCodeError{Code: 2, Err: fmt.Errorf("%w\n%s", err, gateUsage)}
	}
	if fs.NArg() > 0 {
		return gateOptions{}, cudaprof.Limits{}, &exitCodeError{Code: 2, Err: fmt.Errorf("gate: unexpected positional argument %q\n%s", fs.Arg(0), gateUsage)}
	}
	if len(listBase) == 0 || len(listCand) == 0 {
		return gateOptions{}, cudaprof.Limits{}, &exitCodeError{Code: 2, Err: fmt.Errorf("gate: both -base and -cand are required\n%s", gateUsage)}
	}
	if opts.maxRegressPct < 0 || opts.maxEagerRegressPP < 0 {
		return gateOptions{}, cudaprof.Limits{}, &exitCodeError{Code: 2, Err: errors.New("gate: regression thresholds must be non-negative")}
	}
	opts.maxOverheadTax = strings.ToLower(strings.TrimSpace(opts.maxOverheadTax))
	if overheadTaxRank(opts.maxOverheadTax) < 0 {
		return gateOptions{}, cudaprof.Limits{}, &exitCodeError{Code: 2, Err: fmt.Errorf("gate: unknown -max-overhead-tax %q (want low, moderate, or high)", opts.maxOverheadTax)}
	}
	switch advise.Alignment(align) {
	case advise.AlignClock, advise.AlignCollective:
		opts.align = advise.Alignment(align)
	default:
		return gateOptions{}, cudaprof.Limits{}, &exitCodeError{Code: 2, Err: fmt.Errorf("gate: unknown -align %q (want clock or collective)", align)}
	}
	if rankPat != "" {
		re, err := regexp.Compile(rankPat)
		if err != nil {
			return gateOptions{}, cudaprof.Limits{}, &exitCodeError{Code: 2, Err: fmt.Errorf("gate: -rank-pattern: %w", err)}
		}
		opts.rankPattern = re
	}
	if _, err := opts.window.request(true); err != nil {
		return gateOptions{}, cudaprof.Limits{}, &exitCodeError{Code: 2, Err: fmt.Errorf("gate: %w", err)}
	}
	opts.base = append([]string(nil), listBase...)
	opts.cand = append([]string(nil), listCand...)
	opts.hwReceipts = append([]string(nil), listHW...)
	return opts, limits, nil
}

func runGateCommand(rawArgs []string, stdout, stderr io.Writer) error {
	opts, limits, err := parseGateArgs(rawArgs)
	if err != nil {
		return err
	}

	fopts := fleetOptions{
		window:            opts.window,
		rankPattern:       opts.rankPattern,
		align:             opts.align,
		allowIncomparable: opts.allowIncomparable,
	}

	loadArm := func(paths []string) ([]advise.FleetSample, []*advise.OverheadReport, error) {
		samples := make([]advise.FleetSample, 0, len(paths))
		overheads := make([]*advise.OverheadReport, 0, len(paths))
		for _, p := range paths {
			s, err := loadFleetSample(p, fopts, limits, stderr)
			if err != nil {
				return nil, nil, &exitCodeError{Code: 2, Err: err}
			}
			samples = append(samples, s)
			if ov := loadGateOverhead(p, opts.rankPattern, limits); ov != nil {
				overheads = append(overheads, ov)
			}
		}
		return samples, overheads, nil
	}

	baseSamples, baseOverheads, err := loadArm(opts.base)
	if err != nil {
		return err
	}
	candSamples, candOverheads, err := loadArm(opts.cand)
	if err != nil {
		return err
	}

	var hwBase *advise.HWBaselineSummary
	if len(opts.hwReceipts) > 0 {
		hwBase, err = advise.LoadHWBaseline(opts.hwReceipts)
		if err != nil {
			return &exitCodeError{Code: 2, Err: fmt.Errorf("gate: %w", err)}
		}
	}

	rep := evaluateGate(opts, baseSamples, candSamples, baseOverheads, candOverheads, hwBase)

	if opts.json {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(rep); err != nil {
			return err
		}
	} else {
		if _, err := io.WriteString(stdout, formatGateTable(rep)); err != nil {
			return err
		}
	}
	if !rep.Pass {
		return &exitCodeError{Code: 1}
	}
	return nil
}

func loadGateOverhead(path string, pattern *regexp.Regexp, limits cudaprof.Limits) *advise.OverheadReport {
	abs, err := filepath.Abs(path)
	if err != nil {
		return nil
	}
	fi, err := os.Stat(abs)
	if err != nil {
		return nil
	}
	if fi.IsDir() {
		data, err := os.ReadFile(filepath.Join(abs, "overhead.json"))
		if err != nil {
			return nil
		}
		var rep advise.OverheadReport
		if json.Unmarshal(data, &rep) == nil && rep.Summary.TaxLevel != "" {
			return &rep
		}
		return nil
	}
	if strings.HasSuffix(strings.ToLower(abs), ".json") {
		return nil
	}
	cap, err := readCapturePathLimits(abs, limits)
	if err != nil {
		return nil
	}
	rep, err := analyzeCaptureOverhead(cap, filepath.Base(path), pattern, 0, 0)
	if err != nil {
		return nil
	}
	return rep
}

func evaluateGate(opts gateOptions, baseSamples, candSamples []advise.FleetSample, baseOverheads, candOverheads []*advise.OverheadReport, hwBase *advise.HWBaselineSummary) gateReport {
	cmp := advise.CompareFleets(baseSamples, candSamples)
	if hwBase != nil {
		combined := append(append([]advise.StragglerCount(nil), cmp.A.Stragglers...), cmp.B.Stragglers...)
		hwBase = hwBase.CorrelateStragglers(combined)
		cmp.HardwareBaseline = hwBase
	}
	rep := gateReport{
		Pass:             true,
		Verdict:          "PASS",
		Base:             opts.base,
		Cand:             opts.cand,
		Comparison:       cmp,
		HardwareBaseline: hwBase,
	}

	addCheck := func(c gateCheck) {
		rep.Checks = append(rep.Checks, c)
		if c.Status == "FAIL" {
			rep.Pass = false
			rep.Verdict = "FAIL"
			rep.Failures = append(rep.Failures, fmt.Sprintf("%s: %s", c.Name, c.Detail))
		}
	}

	// 1. Comparability gate.
	if cmp.Comparable {
		addCheck(gateCheck{
			Name:   "comparability",
			Status: "PASS",
			Detail: "base and candidate captures are comparable",
		})
	} else {
		st := "FAIL"
		if opts.allowIncomparable {
			st = "WARN"
		}
		reasons := make([]string, 0, len(cmp.ComparabilityIssues))
		for _, iss := range cmp.ComparabilityIssues {
			reasons = append(reasons, fmt.Sprintf("%s (%s)", iss.Kind, iss.Detail))
		}
		addCheck(gateCheck{
			Name:   "comparability",
			Status: st,
			Detail: fmt.Sprintf("%d comparability issue(s): %s", len(cmp.ComparabilityIssues), strings.Join(reasons, "; ")),
		})
	}

	// 2. Window & compute regression thresholds.
	metricByKey := make(map[string]advise.FleetMetricComparison, len(cmp.Metrics))
	for _, m := range cmp.Metrics {
		metricByKey[m.Metric] = m
	}

	metricChecksMeasured := 0
	checkPctRegress := func(key, unit string) {
		m, ok := metricByKey[key]
		if !ok || m.A.Count == 0 || m.B.Count == 0 {
			addCheck(gateCheck{Name: key, Status: "SKIP", Detail: "metric not measured in both arms"})
			return
		}
		metricChecksMeasured++
		dp := m.DeltaPct
		baseVal := fmt.Sprintf("%.3f %s", m.A.Median, unit)
		candVal := fmt.Sprintf("%.3f %s", m.B.Median, unit)
		thresh := fmt.Sprintf("<= +%.1f%%", opts.maxRegressPct)
		if m.A.Median > 0 && dp > opts.maxRegressPct {
			addCheck(gateCheck{
				Name:      key,
				Status:    "FAIL",
				BaseValue: baseVal,
				CandValue: candVal,
				DeltaPct:  &dp,
				Threshold: thresh,
				Detail:    fmt.Sprintf("regressed by %+.2f%% (exceeds +%.1f%%)", dp, opts.maxRegressPct),
			})
			return
		}
		addCheck(gateCheck{
			Name:      key,
			Status:    "PASS",
			BaseValue: baseVal,
			CandValue: candVal,
			DeltaPct:  &dp,
			Threshold: thresh,
			Detail:    fmt.Sprintf("delta %+.2f%% within +%.1f%% budget", dp, opts.maxRegressPct),
		})
	}
	checkPctRegress("window_ms", "ms")
	checkPctRegress("mean_rank_compute_ms", "ms")

	// 3. Eager kernel ratio regression (percentage points).
	if m, ok := metricByKey["eager_kernel_ratio"]; ok && m.A.Count > 0 && m.B.Count > 0 {
		metricChecksMeasured++
		deltaPP := (m.B.Median - m.A.Median) * 100
		baseVal := fmt.Sprintf("%.1f%%", m.A.Median*100)
		candVal := fmt.Sprintf("%.1f%%", m.B.Median*100)
		thresh := fmt.Sprintf("<= +%.1f pp", opts.maxEagerRegressPP)
		if deltaPP > opts.maxEagerRegressPP {
			addCheck(gateCheck{
				Name:      "eager_kernel_ratio",
				Status:    "FAIL",
				BaseValue: baseVal,
				CandValue: candVal,
				DeltaPct:  &deltaPP,
				Threshold: thresh,
				Detail:    fmt.Sprintf("eager kernel share increased by %+.1f pp (exceeds +%.1f pp)", deltaPP, opts.maxEagerRegressPP),
			})
		} else {
			addCheck(gateCheck{
				Name:      "eager_kernel_ratio",
				Status:    "PASS",
				BaseValue: baseVal,
				CandValue: candVal,
				DeltaPct:  &deltaPP,
				Threshold: thresh,
				Detail:    fmt.Sprintf("eager kernel share delta %+.1f pp within +%.1f pp budget", deltaPP, opts.maxEagerRegressPP),
			})
		}
	} else {
		addCheck(gateCheck{Name: "eager_kernel_ratio", Status: "SKIP", Detail: "eager kernel ratio not measured"})
	}
	if metricChecksMeasured == 0 {
		addCheck(gateCheck{
			Name:   "metrics_measured",
			Status: "FAIL",
			Detail: "every metric check was SKIP; at least one metric must be measured in both arms",
		})
	}

	// 4. Profiler overhead tax check.
	maxAllowedRank := overheadTaxRank(opts.maxOverheadTax)
	worstBaseTax, worstCandTax := "", ""
	worstRank := -1
	var highCaptures []string
	checkOverheadArm := func(label string, list []*advise.OverheadReport) string {
		worst := ""
		worstR := -1
		for _, ov := range list {
			if ov == nil {
				continue
			}
			r := overheadTaxRank(ov.Summary.TaxLevel)
			if r > worstR {
				worstR = r
				worst = ov.Summary.TaxLevel
			}
			if r > worstRank {
				worstRank = r
			}
			if r > maxAllowedRank {
				name := ov.Capture
				if name == "" {
					name = label
				}
				highCaptures = append(highCaptures, fmt.Sprintf("%s=%s", name, ov.Summary.TaxLevel))
			}
		}
		return worst
	}
	worstBaseTax = checkOverheadArm("base", baseOverheads)
	worstCandTax = checkOverheadArm("cand", candOverheads)
	if worstRank < 0 {
		addCheck(gateCheck{Name: "overhead_tax", Status: "SKIP", Threshold: "<= " + opts.maxOverheadTax, Detail: "no profiler overhead metadata available"})
	} else if len(highCaptures) > 0 {
		addCheck(gateCheck{
			Name:      "overhead_tax",
			Status:    "FAIL",
			BaseValue: worstBaseTax,
			CandValue: worstCandTax,
			Threshold: "<= " + opts.maxOverheadTax,
			Detail:    fmt.Sprintf("profiler overhead tax exceeds %s: %s", opts.maxOverheadTax, strings.Join(highCaptures, ", ")),
		})
	} else {
		addCheck(gateCheck{
			Name:      "overhead_tax",
			Status:    "PASS",
			BaseValue: worstBaseTax,
			CandValue: worstCandTax,
			Threshold: "<= " + opts.maxOverheadTax,
			Detail:    fmt.Sprintf("profiler overhead tax within %s limit", opts.maxOverheadTax),
		})
	}

	// 5. NVML throttling check.
	var throttledNotes []string
	hasTelemetry := false
	baseNVML, candNVML := "none", "none"
	inspectNVML := func(arm string, samples []advise.FleetSample) string {
		armHas := false
		armThrottled := false
		for _, s := range samples {
			if s.GPUTelemetry == nil {
				continue
			}
			hasTelemetry = true
			armHas = true
			if s.GPUTelemetry.Throttled {
				armThrottled = true
				reason := "throttled"
				if len(s.GPUTelemetry.ThrottleReasons) > 0 {
					reason = strings.Join(s.GPUTelemetry.ThrottleReasons, ",")
				}
				throttledNotes = append(throttledNotes, fmt.Sprintf("%s:%s (%s)", arm, s.Name, reason))
			}
		}
		if !armHas {
			return "none"
		}
		if armThrottled {
			return "throttled"
		}
		return "ok"
	}
	baseNVML = inspectNVML("base", baseSamples)
	candNVML = inspectNVML("cand", candSamples)
	if !hasTelemetry {
		addCheck(gateCheck{Name: "nvml_throttle", Status: "SKIP", Detail: "no NVML gpu_telemetry recorded"})
	} else if len(throttledNotes) > 0 {
		st := "FAIL"
		if opts.allowThrottled {
			st = "WARN"
		}
		addCheck(gateCheck{
			Name:      "nvml_throttle",
			Status:    st,
			BaseValue: baseNVML,
			CandValue: candNVML,
			Threshold: "unthrottled",
			Detail:    fmt.Sprintf("NVML throttling observed: %s", strings.Join(throttledNotes, "; ")),
		})
	} else {
		addCheck(gateCheck{
			Name:      "nvml_throttle",
			Status:    "PASS",
			BaseValue: baseNVML,
			CandValue: candNVML,
			Threshold: "unthrottled",
			Detail:    "no NVML throttling observed",
		})
	}

	// 6. Hardware baseline (gpustraggler -json) check.
	if hwBase == nil {
		addCheck(gateCheck{
			Name:   "hw_baseline",
			Status: "SKIP",
			Detail: "no gpustraggler -hw-receipt provided",
		})
	} else if hwBase.HasHardwareStraggler() {
		st := "FAIL"
		if opts.allowHWStraggler {
			st = "WARN"
		}
		addCheck(gateCheck{
			Name:      "hw_baseline",
			Status:    st,
			BaseValue: hwBase.ShortMetrics(),
			CandValue: hwBase.Verdict,
			Threshold: "healthy",
			Detail:    hwBase.GateDetail(),
		})
	} else {
		addCheck(gateCheck{
			Name:      "hw_baseline",
			Status:    "PASS",
			BaseValue: hwBase.ShortMetrics(),
			CandValue: hwBase.Verdict,
			Threshold: "healthy",
			Detail:    hwBase.GateDetail(),
		})
	}

	return rep
}

func overheadTaxRank(level string) int {
	switch strings.ToLower(strings.TrimSpace(level)) {
	case "low":
		return 0
	case "moderate":
		return 1
	case "high":
		return 2
	default:
		return -1
	}
}

func formatGateTable(rep gateReport) string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "cudaprof gate: %s\n", rep.Verdict)
	fmt.Fprintf(&sb, "base: %s\ncand: %s\n\n", strings.Join(rep.Base, ", "), strings.Join(rep.Cand, ", "))
	tw := tabwriter.NewWriter(&sb, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "CHECK\tSTATUS\tBASE\tCAND\tTHRESHOLD\tDETAIL")
	for _, c := range rep.Checks {
		bVal, cVal, th := c.BaseValue, c.CandValue, c.Threshold
		if bVal == "" {
			bVal = "-"
		}
		if cVal == "" {
			cVal = "-"
		}
		if th == "" {
			th = "-"
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\n", c.Name, c.Status, bVal, cVal, th, c.Detail)
	}
	tw.Flush()
	if len(rep.Failures) > 0 {
		sb.WriteString("\nFailures:\n")
		for _, f := range rep.Failures {
			fmt.Fprintf(&sb, "  - %s\n", f)
		}
	}
	return sb.String()
}
