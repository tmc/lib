package nvtelemetry

import (
	"bytes"
	"context"
	"encoding/csv"
	"errors"
	"fmt"
	"math"
	"os/exec"
	"strconv"
	"strings"
	"time"
)

// ErrOracleDivergence is returned when an nvtelemetry GPU field reading
// diverges from the nvidia-smi or dcgmi dmon oracle beyond polling tolerance
// or has a unit-conversion mismatch (such as W vs mW).
var ErrOracleDivergence = errors.New("nvtelemetry: oracle field divergence")

// OracleFieldValue holds a parsed oracle reading and its availability status.
type OracleFieldValue struct {
	Available bool
	Value     float64
	IntValue  uint64
	Raw       string
}

// OracleSample holds the 12 GPU telemetry fields covering all 10 field
// categories mapped by nvtelemetry from either nvidia-smi or dcgmi dmon.
type OracleSample struct {
	Source  string
	Metrics map[string]OracleFieldValue
}

// OracleFieldComparison records the comparison of a single nvtelemetry metric
// against nvidia-smi and dcgmi dmon on the same sample window.
type OracleFieldComparison struct {
	Metric                  string  `json:"metric"`
	Unit                    string  `json:"unit"`
	NVTelemetryAvailable    bool    `json:"nvtelemetry_available"`
	NVTelemetryUnavailCause string  `json:"nvtelemetry_unavailable_reason,omitempty"`
	NVTelemetryBefore       float64 `json:"nvtelemetry_before"`
	NVTelemetryAfter        float64 `json:"nvtelemetry_after"`
	SMIOracleAvailable      bool    `json:"smi_oracle_available"`
	SMIOracleValue          float64 `json:"smi_oracle_value"`
	DCGMOracleAvailable     bool    `json:"dcgm_oracle_available"`
	DCGMOracleValue         float64 `json:"dcgm_oracle_value"`
	Tolerance               float64 `json:"tolerance"`
	DeltaSMI                float64 `json:"delta_smi"`
	DeltaDCGM               float64 `json:"delta_dcgm"`
	Passed                  bool    `json:"passed"`
	Detail                  string  `json:"detail"`
}

// OracleMetricOrder returns the deterministic order of all 12 GPU telemetry
// fields verified by TestNativeTelemetryDCGMOracle.
func OracleMetricOrder() []string {
	return []string{
		MetricTemperatureC,
		MetricSMClockMHz,
		MetricMemoryClockMHz,
		MetricPowerUsageMW,
		MetricTotalEnergyMJ,
		MetricPCIeRxBytesPerSec,
		MetricPCIeTxBytesPerSec,
		MetricGPUUtilization,
		MetricMemoryUtilization,
		"ecc_corrected_errors",
		"ecc_uncorrected_errors",
		MetricClocksEventReasons,
	}
}

// nvidiaSMIQueryColumns lists the exact --query-gpu columns queried from nvidia-smi.
var nvidiaSMIQueryColumns = []string{
	"temperature.gpu",
	"clocks.current.sm",
	"clocks.current.memory",
	"power.draw",
	"utilization.gpu",
	"utilization.memory",
	"ecc.errors.corrected.volatile.total",
	"ecc.errors.uncorrected.volatile.total",
	"clocks_event_reasons.active",
}

// QueryNvidiaSMIOracle runs nvidia-smi --query-gpu and nvidia-smi -q for gpuIndex
// and returns the parsed canonical OracleSample (converting W -> mW, KB/s -> B/s, J -> mJ).
func QueryNvidiaSMIOracle(ctx context.Context, gpuIndex int) (*OracleSample, error) {
	idxArg := strconv.Itoa(gpuIndex)
	queryArg := "--query-gpu=" + strings.Join(nvidiaSMIQueryColumns, ",")
	cmd := exec.CommandContext(ctx, "nvidia-smi", "-i", idxArg, queryArg, "--format=csv,noheader,nounits")
	out, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("nvidia-smi --query-gpu: %w", err)
	}
	sample, err := ParseNvidiaSMIQueryCSV(string(out))
	if err != nil {
		return nil, err
	}

	qCmd := exec.CommandContext(ctx, "nvidia-smi", "-i", idxArg, "-q")
	if qOut, qErr := qCmd.Output(); qErr == nil {
		ParseNvidiaSMIQText(string(qOut), sample)
	}
	return sample, nil
}

// ParseNvidiaSMIQueryCSV parses a single CSV row from nvidia-smi --query-gpu
// (matching nvidiaSMIQueryColumns) and converts units into nvtelemetry's canonical
// units (e.g., power.draw in Watts -> power_milliwatts in mW).
func ParseNvidiaSMIQueryCSV(csvText string) (*OracleSample, error) {
	line := strings.TrimSpace(csvText)
	if idx := strings.IndexByte(line, '\n'); idx >= 0 {
		line = strings.TrimSpace(line[:idx])
	}
	r := csv.NewReader(strings.NewReader(line))
	fields, err := r.Read()
	if err != nil {
		return nil, fmt.Errorf("parse nvidia-smi CSV: %w", err)
	}
	if len(fields) != len(nvidiaSMIQueryColumns) {
		return nil, fmt.Errorf("nvidia-smi CSV has %d fields, want %d", len(fields), len(nvidiaSMIQueryColumns))
	}
	for i := range fields {
		fields[i] = strings.TrimSpace(fields[i])
	}

	s := &OracleSample{
		Source:  "nvidia-smi",
		Metrics: make(map[string]OracleFieldValue, len(OracleMetricOrder())),
	}

	parseScalar := func(raw string, scale float64) OracleFieldValue {
		if raw == "" || strings.Contains(strings.ToUpper(raw), "N/A") || strings.Contains(strings.ToUpper(raw), "NOT SUPPORTED") {
			return OracleFieldValue{Available: false, Raw: raw}
		}
		v, err := strconv.ParseFloat(raw, 64)
		if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
			return OracleFieldValue{Available: false, Raw: raw}
		}
		scaled := v * scale
		return OracleFieldValue{
			Available: true,
			Value:     scaled,
			IntValue:  uint64(math.Round(scaled)),
			Raw:       raw,
		}
	}

	s.Metrics[MetricTemperatureC] = parseScalar(fields[0], 1.0)
	s.Metrics[MetricSMClockMHz] = parseScalar(fields[1], 1.0)
	s.Metrics[MetricMemoryClockMHz] = parseScalar(fields[2], 1.0)
	// nvidia-smi reports power.draw in Watts; canonical unit is milliwatts (1000 mW / W).
	s.Metrics[MetricPowerUsageMW] = parseScalar(fields[3], 1000.0)
	s.Metrics[MetricGPUUtilization] = parseScalar(fields[4], 1.0)
	s.Metrics[MetricMemoryUtilization] = parseScalar(fields[5], 1.0)
	s.Metrics["ecc_corrected_errors"] = parseScalar(fields[6], 1.0)
	s.Metrics["ecc_uncorrected_errors"] = parseScalar(fields[7], 1.0)

	rawReasons := strings.TrimSpace(fields[8])
	if rawReasons == "" || strings.Contains(strings.ToUpper(rawReasons), "N/A") || strings.Contains(strings.ToUpper(rawReasons), "NOT SUPPORTED") {
		s.Metrics[MetricClocksEventReasons] = OracleFieldValue{Available: false, Raw: rawReasons}
	} else {
		trimmed := strings.TrimPrefix(strings.TrimPrefix(rawReasons, "0x"), "0X")
		base := 10
		if strings.HasPrefix(strings.ToLower(rawReasons), "0x") {
			base = 16
		}
		if mask, err := strconv.ParseUint(trimmed, base, 64); err == nil {
			s.Metrics[MetricClocksEventReasons] = OracleFieldValue{
				Available: true,
				Value:     float64(mask),
				IntValue:  mask,
				Raw:       rawReasons,
			}
		} else {
			s.Metrics[MetricClocksEventReasons] = OracleFieldValue{Available: false, Raw: rawReasons}
		}
	}
	return s, nil
}

// ParseNvidiaSMIQText extracts PCIe Tx/Rx Throughput (in KB/s -> bytes_per_sec)
// and Total Energy Consumption (in J or mJ -> millijoules) from `nvidia-smi -q`.
func ParseNvidiaSMIQText(text string, dst *OracleSample) {
	if dst == nil {
		return
	}
	if dst.Metrics == nil {
		dst.Metrics = make(map[string]OracleFieldValue)
	}
	for _, rawLine := range strings.Split(text, "\n") {
		line := strings.TrimSpace(rawLine)
		parts := strings.SplitN(line, ":", 2)
		if len(parts) != 2 {
			continue
		}
		key := strings.TrimSpace(parts[0])
		val := strings.TrimSpace(parts[1])
		switch key {
		case "Rx Throughput":
			dst.Metrics[MetricPCIeRxBytesPerSec] = parseSMIQValueWithUnit(val)
		case "Tx Throughput":
			dst.Metrics[MetricPCIeTxBytesPerSec] = parseSMIQValueWithUnit(val)
		case "Total Energy Consumption":
			dst.Metrics[MetricTotalEnergyMJ] = parseSMIQEnergy(val)
		}
	}
}

func parseSMIQValueWithUnit(val string) OracleFieldValue {
	if val == "" || strings.Contains(strings.ToUpper(val), "N/A") {
		return OracleFieldValue{Available: false, Raw: val}
	}
	fields := strings.Fields(val)
	if len(fields) == 0 {
		return OracleFieldValue{Available: false, Raw: val}
	}
	n, err := strconv.ParseFloat(fields[0], 64)
	if err != nil {
		return OracleFieldValue{Available: false, Raw: val}
	}
	scale := 1024.0 // default KB/s -> B/s
	if len(fields) >= 2 {
		switch strings.ToUpper(fields[1]) {
		case "B/S":
			scale = 1.0
		case "KB/S", "KIB/S":
			scale = 1024.0
		case "MB/S", "MIB/S":
			scale = 1024.0 * 1024.0
		case "GB/S", "GIB/S":
			scale = 1024.0 * 1024.0 * 1024.0
		}
	}
	scaled := n * scale
	return OracleFieldValue{
		Available: true,
		Value:     scaled,
		IntValue:  uint64(math.Round(scaled)),
		Raw:       val,
	}
}

func parseSMIQEnergy(val string) OracleFieldValue {
	if val == "" || strings.Contains(strings.ToUpper(val), "N/A") {
		return OracleFieldValue{Available: false, Raw: val}
	}
	fields := strings.Fields(val)
	if len(fields) == 0 {
		return OracleFieldValue{Available: false, Raw: val}
	}
	n, err := strconv.ParseFloat(fields[0], 64)
	if err != nil {
		return OracleFieldValue{Available: false, Raw: val}
	}
	scale := 1000.0 // J -> mJ
	if len(fields) >= 2 {
		switch strings.ToUpper(fields[1]) {
		case "MJ":
			scale = 1.0
		case "J":
			scale = 1000.0
		case "KJ":
			scale = 1e6
		}
	}
	scaled := n * scale
	return OracleFieldValue{
		Available: true,
		Value:     scaled,
		IntValue:  uint64(math.Round(scaled)),
		Raw:       val,
	}
}

// QueryDCGMDmonOracle runs `dcgmi dmon -i <gpuIndex> -e 150,100,101,155,156,201,200,203,204,310,311,112 -c 1`
// if `dcgmi` is installed and reachable. Returns (nil, nil) when dcgmi is not installed
// or nv-hostengine is not running on the host.
func QueryDCGMDmonOracle(ctx context.Context, gpuIndex int) (*OracleSample, error) {
	dcgmiPath, err := exec.LookPath("dcgmi")
	if err != nil {
		return nil, nil
	}
	cmdCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	cmd := exec.CommandContext(cmdCtx, dcgmiPath, "dmon",
		"-i", strconv.Itoa(gpuIndex),
		"-e", "150,100,101,155,156,201,200,203,204,310,311,112",
		"-c", "1")
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		// If nv-hostengine is not running on this host, return (nil, nil) so
		// the caller falls back to nvidia-smi while logging the dcgmi status.
		return nil, nil
	}
	return ParseDCGMDmonOutput(stdout.String())
}

// ParseDCGMDmonOutput parses the tabular output of
// `dcgmi dmon -e 150,100,101,155,156,201,200,203,204,310,311,112 -c 1`
// and converts DCGM units (e.g. power in Watts -> power_milliwatts in mW) into
// nvtelemetry's canonical units.
func ParseDCGMDmonOutput(out string) (*OracleSample, error) {
	lines := strings.Split(out, "\n")
	var dataFields []string
	for _, raw := range lines {
		line := strings.TrimSpace(raw)
		if strings.HasPrefix(line, "GPU ") {
			dataFields = strings.Fields(line)
		}
	}
	if len(dataFields) < 14 {
		return nil, fmt.Errorf("dcgmi dmon output missing data row (got %q)", out)
	}
	// dataFields[0] = "GPU", dataFields[1] = "<gpuIndex>", followed by 12 field values:
	// [2] 150 (TEMP C)
	// [3] 100 (SMCLK MHz)
	// [4] 101 (MMCLK MHz)
	// [5] 155 (POWER W -> * 1000 mW)
	// [6] 156 (ENERGY mJ)
	// [7] 201 (PCIE RX B/s or KB/s)
	// [8] 200 (PCIE TX B/s or KB/s)
	// [9] 203 (GPUTL %)
	// [10] 204 (MCUTL %)
	// [11] 310 (ECC SBE Vol)
	// [12] 311 (ECC DBE Vol)
	// [13] 112 (Clocks event reasons bitmask)
	vals := dataFields[2:14]
	parseCell := func(raw string, scale float64) OracleFieldValue {
		if raw == "" || raw == "N/A" || raw == "N/S" || strings.HasPrefix(raw, "-") {
			return OracleFieldValue{Available: false, Raw: raw}
		}
		v, err := strconv.ParseFloat(raw, 64)
		if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
			return OracleFieldValue{Available: false, Raw: raw}
		}
		scaled := v * scale
		return OracleFieldValue{
			Available: true,
			Value:     scaled,
			IntValue:  uint64(math.Round(scaled)),
			Raw:       raw,
		}
	}

	s := &OracleSample{
		Source:  "dcgmi",
		Metrics: make(map[string]OracleFieldValue, 12),
	}
	s.Metrics[MetricTemperatureC] = parseCell(vals[0], 1.0)
	s.Metrics[MetricSMClockMHz] = parseCell(vals[1], 1.0)
	s.Metrics[MetricMemoryClockMHz] = parseCell(vals[2], 1.0)
	s.Metrics[MetricPowerUsageMW] = parseCell(vals[3], 1000.0) // Watts -> mW
	s.Metrics[MetricTotalEnergyMJ] = parseCell(vals[4], 1.0)   // mJ
	s.Metrics[MetricPCIeRxBytesPerSec] = parseCell(vals[5], 1.0)
	s.Metrics[MetricPCIeTxBytesPerSec] = parseCell(vals[6], 1.0)
	s.Metrics[MetricGPUUtilization] = parseCell(vals[7], 1.0)
	s.Metrics[MetricMemoryUtilization] = parseCell(vals[8], 1.0)
	s.Metrics["ecc_corrected_errors"] = parseCell(vals[9], 1.0)
	s.Metrics["ecc_uncorrected_errors"] = parseCell(vals[10], 1.0)
	s.Metrics[MetricClocksEventReasons] = parseCell(vals[11], 1.0)
	return s, nil
}

// CompareOracleSamples compares nvtelemetry readings acquired immediately before
// and after the oracle polling window against nvidia-smi and (when available)
// dcgmi dmon, returning per-field comparison rows and failing with
// ErrOracleDivergence if any field diverges beyond tolerance or has a unit error.
func CompareOracleSamples(nvtBefore, nvtAfter []Reading, smi, dcgmSample *OracleSample) ([]OracleFieldComparison, error) {
	beforeMap := make(map[string]Reading, len(nvtBefore))
	for _, r := range nvtBefore {
		beforeMap[r.Name] = r
	}
	afterMap := make(map[string]Reading, len(nvtAfter))
	for _, r := range nvtAfter {
		afterMap[r.Name] = r
	}

	var results []OracleFieldComparison
	var errs []error

	for _, metric := range OracleMetricOrder() {
		unit, _ := LookupMetricUnit(metric)
		rb, okB := beforeMap[metric]
		ra, okA := afterMap[metric]
		if !okB && !okA {
			err := fmt.Errorf("%w: metric %q missing from nvtelemetry sample", ErrOracleDivergence, metric)
			errs = append(errs, err)
			results = append(results, OracleFieldComparison{
				Metric: metric,
				Unit:   unit,
				Passed: false,
				Detail: err.Error(),
			})
			continue
		}
		if !okA {
			ra = rb
		}
		if !okB {
			rb = ra
		}

		// Verify unit matches canonical LookupMetricUnit.
		if unit != "" && rb.Unit != unit {
			err := fmt.Errorf("%w: metric %q has unit %q, want canonical %q", ErrOracleDivergence, metric, rb.Unit, unit)
			errs = append(errs, err)
			results = append(results, OracleFieldComparison{
				Metric: metric,
				Unit:   rb.Unit,
				Passed: false,
				Detail: err.Error(),
			})
			continue
		}

		nvtAvail := rb.IsAvailable() || ra.IsAvailable()
		valBefore := readingFloatValue(rb)
		valAfter := readingFloatValue(ra)
		if !rb.IsAvailable() && ra.IsAvailable() {
			valBefore = valAfter
		}
		if rb.IsAvailable() && !ra.IsAvailable() {
			valAfter = valBefore
		}

		var smiVal OracleFieldValue
		if smi != nil {
			smiVal = smi.Metrics[metric]
			// When nvidia-smi does not directly print cumulative energy in mJ,
			// integrate nvidia-smi's power.draw (converted to mW) across the
			// exact [before, after] monotonic sample window:
			//   E_smi_after (mJ) = E_nvt_before (mJ) + P_smi (mW) * dt (s).
			if metric == MetricTotalEnergyMJ && !smiVal.Available && nvtAvail {
				if pSMI, okP := smi.Metrics[MetricPowerUsageMW]; okP && pSMI.Available {
					dtSec := float64(ra.TimestampMonotonic-rb.TimestampMonotonic) / 1e9
					if dtSec < 0 {
						dtSec = 0
					}
					expectedAfterMJ := valBefore + pSMI.Value*dtSec
					smiVal = OracleFieldValue{
						Available: true,
						Value:     expectedAfterMJ,
						IntValue:  uint64(math.Round(expectedAfterMJ)),
						Raw:       fmt.Sprintf("E0+%.0fmW*%.3fs", pSMI.Value, dtSec),
					}
				}
			}
		}
		var dcgmVal OracleFieldValue
		if dcgmSample != nil {
			dcgmVal = dcgmSample.Metrics[metric]
		}

		tol := fieldPollingTolerance(metric, valBefore, valAfter, smiVal, dcgmVal)
		comp := OracleFieldComparison{
			Metric:                  metric,
			Unit:                    unit,
			NVTelemetryAvailable:    nvtAvail,
			NVTelemetryUnavailCause: rb.UnavailableReason,
			NVTelemetryBefore:       valBefore,
			NVTelemetryAfter:        valAfter,
			SMIOracleAvailable:      smiVal.Available,
			SMIOracleValue:          smiVal.Value,
			DCGMOracleAvailable:     dcgmVal.Available,
			DCGMOracleValue:         dcgmVal.Value,
			Tolerance:               tol,
			Passed:                  true,
		}

		if !nvtAvail {
			// When NVML reports unsupported (e.g., memory_clock_mhz or ecc on GB10,
			// or total_energy on unsupported SKUs), verify that neither SMI nor DCGM
			// contradicts with a conflicting required support claim on core gauges.
			if smiVal.Available && (metric == MetricTemperatureC || metric == MetricSMClockMHz || metric == MetricPowerUsageMW) {
				comp.Passed = false
				comp.Detail = fmt.Sprintf("nvtelemetry unavailable (%s) while nvidia-smi reported %.2f", rb.UnavailableReason, smiVal.Value)
				errs = append(errs, fmt.Errorf("%w: %s: %s", ErrOracleDivergence, metric, comp.Detail))
			} else {
				comp.Detail = fmt.Sprintf("unsupported on hardware (%s)", rb.UnavailableReason)
			}
			results = append(results, comp)
			continue
		}

		// Monotonicity check for cumulative counters (total_energy_millijoules, ecc_*).
		if metric == MetricTotalEnergyMJ || strings.HasPrefix(metric, "ecc_") {
			if rb.IsAvailable() && ra.IsAvailable() && valAfter < valBefore {
				comp.Passed = false
				comp.Detail = fmt.Sprintf("counter decreased across window: before=%.0f after=%.0f", valBefore, valAfter)
				errs = append(errs, fmt.Errorf("%w: %s: %s", ErrOracleDivergence, metric, comp.Detail))
				results = append(results, comp)
				continue
			}
		}

		if smiVal.Available {
			comp.DeltaSMI = windowDistance(metric, valBefore, valAfter, smiVal.Value)
			if comp.DeltaSMI > tol {
				comp.Passed = false
				comp.Detail = fmt.Sprintf("nvidia-smi delta %.2f > tolerance %.2f (nvt=[%.2f, %.2f] %s, smi=%.2f %s)",
					comp.DeltaSMI, tol, valBefore, valAfter, unit, smiVal.Value, unit)
				errs = append(errs, fmt.Errorf("%w: %s: %s", ErrOracleDivergence, metric, comp.Detail))
			}
		}
		if dcgmVal.Available {
			comp.DeltaDCGM = windowDistance(metric, valBefore, valAfter, dcgmVal.Value)
			if comp.DeltaDCGM > tol {
				comp.Passed = false
				comp.Detail = fmt.Sprintf("dcgmi delta %.2f > tolerance %.2f (nvt=[%.2f, %.2f] %s, dcgmi=%.2f %s)",
					comp.DeltaDCGM, tol, valBefore, valAfter, unit, dcgmVal.Value, unit)
				errs = append(errs, fmt.Errorf("%w: %s: %s", ErrOracleDivergence, metric, comp.Detail))
			}
		}
		if comp.Passed {
			switch {
			case smiVal.Available && dcgmVal.Available:
				comp.Detail = fmt.Sprintf("matched nvidia-smi (delta=%.2f) and dcgmi (delta=%.2f)", comp.DeltaSMI, comp.DeltaDCGM)
			case smiVal.Available:
				comp.Detail = fmt.Sprintf("matched nvidia-smi (delta=%.2f <= tol=%.2f)", comp.DeltaSMI, tol)
			case dcgmVal.Available:
				comp.Detail = fmt.Sprintf("matched dcgmi (delta=%.2f <= tol=%.2f)", comp.DeltaDCGM, tol)
			default:
				comp.Detail = fmt.Sprintf("nvtelemetry measured [%.2f, %.2f] %s ( monotonic / self-consistent )", valBefore, valAfter, unit)
			}
		}
		results = append(results, comp)
	}

	if len(errs) > 0 {
		return results, errors.Join(errs...)
	}
	return results, nil
}

func readingFloatValue(r Reading) float64 {
	if r.IsInt {
		return float64(r.IntValue)
	}
	return r.Value
}

func windowDistance(metric string, before, after, oracle float64) float64 {
	if metric == MetricClocksEventReasons {
		// Mask out bit 0x1 (GpuIdle) and bit 0x2 (ApplicationsClocksSetting)
		// Only thermal/power/hw slowdown bits (0x4..0x1fc) must match across subprocess launch boundaries,
		// because spawning nvidia-smi/dcgmi can briefly transition GpuIdle (0x1).
		const nonIdleMask = ^uint64(0x1)
		bMask := uint64(before) & nonIdleMask
		aMask := uint64(after) & nonIdleMask
		oMask := uint64(oracle) & nonIdleMask
		if oMask == bMask || oMask == aMask {
			return 0
		}
		return float64(oMask ^ aMask)
	}
	lo := math.Min(before, after)
	hi := math.Max(before, after)
	if oracle >= lo && oracle <= hi {
		return 0
	}
	if oracle < lo {
		return lo - oracle
	}
	return oracle - hi
}

func fieldPollingTolerance(metric string, before, after float64, smi, dcgmVal OracleFieldValue) float64 {
	span := math.Abs(after - before)
	ref := math.Max(math.Abs(before), math.Abs(after))
	if smi.Available && math.Abs(smi.Value) > ref {
		ref = math.Abs(smi.Value)
	}
	if dcgmVal.Available && math.Abs(dcgmVal.Value) > ref {
		ref = math.Abs(dcgmVal.Value)
	}

	switch metric {
	case MetricTemperatureC:
		return 5.0 + span
	case MetricSMClockMHz, MetricMemoryClockMHz:
		// Clocks can step between idle and boost states during subprocess queries,
		// up to max clock; allow max(350 MHz, 25% of ref + span) while catching unit errors.
		return math.Max(350.0, 0.25*ref+span)
	case MetricPowerUsageMW:
		// Power is in milliwatts (typically 5,000..700,000 mW).
		// A W-vs-mW unit error produces a 99.9% delta (~5,585 mW on a 5.59 W GPU
		// or ~29,000 mW on a 29 W GPU), whereas polling jitter is within
		// max(2,000 mW, 25% of ref + span).
		return math.Max(2000.0, 0.25*ref+span)
	case MetricTotalEnergyMJ:
		// Over a ~1s polling window at up to 200 W, energy advances by at most ~200,000 mJ.
		return math.Max(250000.0, span*3.0)
	case MetricPCIeRxBytesPerSec, MetricPCIeTxBytesPerSec:
		// PCIe throughput counters sample over 20ms hardware windows.
		return math.Max(100*1024*1024, 0.50*ref+span)
	case MetricGPUUtilization, MetricMemoryUtilization:
		return math.Max(30.0, span+15.0)
	case "ecc_corrected_errors", "ecc_uncorrected_errors":
		return 0
	case MetricClocksEventReasons:
		return 0
	default:
		return span
	}
}

// FormatOracleComparisonTable formats the oracle comparison results as a Markdown table.
func FormatOracleComparisonTable(hostLabel string, comps []OracleFieldComparison) string {
	var b strings.Builder
	fmt.Fprintf(&b, "### Telemetry Oracle Comparison (%s)\n", hostLabel)
	b.WriteString("| Metric | Unit | NVTelemetry (Before -> After) | nvidia-smi Oracle | dcgmi Oracle | Delta | Tolerance | Status |\n")
	b.WriteString("|---|---|---|---|---|---|---|---|\n")
	for _, c := range comps {
		nvtStr := fmt.Sprintf("unavailable (%s)", c.NVTelemetryUnavailCause)
		if c.NVTelemetryAvailable {
			if c.Metric == MetricClocksEventReasons {
				nvtStr = fmt.Sprintf("0x%x -> 0x%x", uint64(c.NVTelemetryBefore), uint64(c.NVTelemetryAfter))
			} else {
				nvtStr = fmt.Sprintf("%.2f -> %.2f", c.NVTelemetryBefore, c.NVTelemetryAfter)
			}
		}
		smiStr := "N/A"
		if c.SMIOracleAvailable {
			if c.Metric == MetricClocksEventReasons {
				smiStr = fmt.Sprintf("0x%x", uint64(c.SMIOracleValue))
			} else {
				smiStr = fmt.Sprintf("%.2f", c.SMIOracleValue)
			}
		}
		dcgmStr := "N/A"
		if c.DCGMOracleAvailable {
			if c.Metric == MetricClocksEventReasons {
				dcgmStr = fmt.Sprintf("0x%x", uint64(c.DCGMOracleValue))
			} else {
				dcgmStr = fmt.Sprintf("%.2f", c.DCGMOracleValue)
			}
		}
		status := "PASS"
		if !c.Passed {
			status = "FAIL: " + c.Detail
		}
		fmt.Fprintf(&b, "| `%s` | `%s` | %s | %s | %s | %.2f | %.2f | %s |\n",
			c.Metric, c.Unit, nvtStr, smiStr, dcgmStr, math.Max(c.DeltaSMI, c.DeltaDCGM), c.Tolerance, status)
	}
	return b.String()
}
