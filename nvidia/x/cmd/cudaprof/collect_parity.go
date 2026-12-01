package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/dcgm"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

const parityFileLimit = 32 << 20

var parityFamilies = [...]string{"utilization", "clocks_throttle", "power_energy", "temperature", "memory", "errors", "nvlink", "pcie_c2c", "process"}

type parityComparison struct {
	Series    string   `json:"series"`
	Observed  float64  `json:"observed"`
	Reference float64  `json:"reference"`
	AbsDelta  float64  `json:"abs_delta"`
	RelDelta  *float64 `json:"rel_delta"`
	Within    bool     `json:"within_tolerance"`
}

type parityFamily struct {
	Match       int                `json:"match"`
	Missing     []string           `json:"missing"`
	Extra       []string           `json:"extra"`
	Unsupported []string           `json:"unsupported_on_hw"`
	Comparisons []parityComparison `json:"comparisons"`
}

type parityReceipt struct {
	Verdict           string                   `json:"verdict"`
	ReferenceFormat   string                   `json:"reference_format"`
	RelativeTolerance float64                  `json:"relative_tolerance"`
	AbsoluteTolerance float64                  `json:"absolute_tolerance"`
	Families          map[string]*parityFamily `json:"families"`
	AttributionErrors []string                 `json:"attribution_errors"`
	Overhead          *abbaReceipt             `json:"overhead,omitempty"`
}

func runCollectParity(args []string) error {
	return collectParity(args, os.Stdout, os.Stderr)
}

func collectParity(args []string, out, stderr io.Writer) error {
	flags := flag.NewFlagSet("collect-parity", flag.ContinueOnError)
	flags.SetOutput(stderr)
	otlp := flags.String("otlp", "", "OTLP JSON or JSONL input")
	reference := flags.String("ref", "", "reference input")
	format := flags.String("ref-format", "auto", "auto, datadog-json, or dcgm-prom")
	rel := flags.Float64("rel-tol", 0.05, "relative tolerance")
	abs := flags.Float64("abs-tol", 1, "absolute tolerance for near-zero references")
	manifest := flags.String("abba-manifest", "", "ABBA manifest JSON")
	cap := flags.Float64("max-overhead-pct", 0.5, "maximum median overhead percent")
	markdown := flags.String("markdown", "", "new Markdown receipt path")
	usage := func(err error) error { return &exitCodeError{Code: 2, Err: err} }
	if err := flags.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return usage(err)
	}
	if *otlp == "" || *reference == "" || flags.NArg() != 0 || !parityNonnegative(*rel) || !parityNonnegative(*abs) || !parityNonnegative(*cap) {
		return usage(fmt.Errorf("collect-parity: require -otlp, -ref, and finite nonnegative tolerances"))
	}
	obs, err := readParityFile(*otlp)
	if err != nil {
		return usage(err)
	}
	ref, err := readParityFile(*reference)
	if err != nil {
		return usage(err)
	}
	if *format == "auto" {
		*format = "dcgm-prom"
		trimmed := bytes.TrimSpace(ref)
		if len(trimmed) > 0 && (trimmed[0] == '{' || trimmed[0] == '[') {
			*format = "datadog-json"
		}
	}
	observed, err := parseParityOTLP(obs)
	if err != nil {
		return usage(fmt.Errorf("otlp: %w", err))
	}
	expected, err := parseParityReference(ref, *format)
	if err != nil {
		return usage(fmt.Errorf("reference: %w", err))
	}
	receipt := compareParity(observed, expected, *rel, *abs)
	receipt.ReferenceFormat = *format
	if *manifest != "" {
		b, err := readParityFile(*manifest)
		if err != nil {
			return usage(err)
		}
		overhead, err := evaluateABBA(b, *cap)
		if err != nil {
			return usage(err)
		}
		receipt.Overhead = &overhead
		if overhead.Verdict == "FAIL" || (overhead.Verdict == "HOLD" && receipt.Verdict == "PASS") {
			receipt.Verdict = overhead.Verdict
		}
	}
	b, err := json.MarshalIndent(receipt, "", "  ")
	if err != nil {
		return usage(err)
	}
	if *markdown != "" {
		f, err := os.OpenFile(*markdown, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0644)
		if err != nil {
			return usage(err)
		}
		_, err = fmt.Fprintf(f, "# Collector parity — %s\n\n%sjson\n%s\n%s\n", receipt.Verdict, "```", b, "```")
		if err = errors.Join(err, f.Close()); err != nil {
			return usage(err)
		}
	}
	if _, err = fmt.Fprintln(out, string(b)); err != nil {
		return usage(err)
	}
	switch receipt.Verdict {
	case "FAIL":
		return &exitCodeError{Code: 1}
	case "HOLD":
		return &exitCodeError{Code: 3}
	}
	return nil
}

func readParityFile(path string) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	b, err := io.ReadAll(io.LimitReader(f, parityFileLimit+1))
	if err != nil {
		return nil, err
	}
	if len(b) > parityFileLimit {
		return nil, fmt.Errorf("collect-parity: input too large")
	}
	return b, nil
}

func parityNonnegative(v float64) bool { return v >= 0 && !math.IsInf(v, 0) }

type abbaManifest struct {
	Provenance struct {
		GPUSM    string `json:"gpu_sm"`
		Driver   string `json:"driver"`
		CUDA     string `json:"cuda"`
		Workload string `json:"workload"`
		Metric   string `json:"metric"`
	} `json:"provenance"`
	CUPTI  *bool `json:"cupti_injection_ok"`
	Blocks []struct {
		A1 float64 `json:"a1_ms"`
		B1 float64 `json:"b1_ms"`
		B2 float64 `json:"b2_ms"`
		A2 float64 `json:"a2_ms"`
	} `json:"blocks"`
}

type abbaReceipt struct {
	Verdict  string       `json:"verdict"`
	Reason   string       `json:"reason,omitempty"`
	Median   float64      `json:"median_overhead_pct"`
	Blocks   []float64    `json:"block_overhead_pct"`
	Cap      float64      `json:"max_overhead_pct"`
	Manifest abbaManifest `json:"manifest"`
}

func evaluateABBA(b []byte, cap float64) (abbaReceipt, error) {
	r := abbaReceipt{Verdict: "PASS", Cap: cap}
	keys := json.NewDecoder(bytes.NewReader(b))
	keys.UseNumber()
	if err := ncuJSONKeys(keys, 0); err != nil {
		return r, fmt.Errorf("abba: %w", err)
	}
	d := json.NewDecoder(bytes.NewReader(b))
	d.DisallowUnknownFields()
	if err := d.Decode(&r.Manifest); err != nil {
		return r, fmt.Errorf("abba: %w", err)
	}
	if _, err := d.Token(); err != io.EOF {
		return r, fmt.Errorf("abba: trailing input")
	}
	p := r.Manifest.Provenance
	for _, s := range []string{p.GPUSM, p.Driver, p.CUDA, p.Workload, p.Metric} {
		if strings.TrimSpace(s) == "" {
			return r, fmt.Errorf("abba: incomplete provenance")
		}
	}
	if r.Manifest.CUPTI == nil || len(r.Manifest.Blocks) < 2 {
		return r, fmt.Errorf("abba: require CUPTI status and at least two blocks")
	}
	var baseline []float64
	for _, block := range r.Manifest.Blocks {
		for _, v := range []float64{block.A1, block.A2, block.B1, block.B2} {
			if v <= 0 || !parityNonnegative(v) {
				return r, fmt.Errorf("abba: invalid timing")
			}
		}
		v := 100 * ((block.B1/2+block.B2/2)/(block.A1/2+block.A2/2) - 1)
		if math.IsInf(v, 0) || math.IsNaN(v) {
			return r, fmt.Errorf("abba: unrepresentable overhead")
		}
		r.Blocks = append(r.Blocks, v)
		baseline = append(baseline, block.A1, block.A2)
	}
	ratios := slices.Clone(r.Blocks)
	slices.Sort(ratios)
	n := len(ratios)
	r.Median = ratios[n/2]
	if n%2 == 0 {
		r.Median = ratios[n/2-1]/2 + ratios[n/2]/2
	}
	switch {
	case !*r.Manifest.CUPTI:
		r.Verdict, r.Reason = "FAIL", "CUPTI injection failed"
	case abbaBimodal(baseline):
		r.Verdict, r.Reason = "HOLD", "bimodal baseline"
	case r.Median > cap:
		r.Verdict, r.Reason = "FAIL", "median overhead exceeds cap"
	}
	return r, nil
}

func abbaBimodal(a []float64) bool {
	slices.Sort(a)
	for i := 2; i <= len(a)-2; i++ {
		gap := a[i] - a[i-1]
		if gap > 2*max(a[i-1]-a[0], a[len(a)-1]-a[i]) && gap > 0.02*a[i] {
			return true
		}
	}
	return false
}

type parityKey struct{ gpu, name, dimension string }

func (k parityKey) String() string {
	s := k.gpu + "/" + k.name
	if k.dimension != "" {
		s += "/" + k.dimension
	}
	return s
}

type parityValue struct {
	value     float64
	timestamp uint64
}

type parityData struct {
	values      map[parityKey]parityValue
	unsupported map[parityKey]bool
	attribution []string
}

func newParityData() parityData {
	return parityData{values: make(map[parityKey]parityValue), unsupported: make(map[parityKey]bool)}
}

func (d parityData) add(k parityKey, v float64, t uint64) error {
	if k.gpu == "" || math.IsNaN(v) || math.IsInf(v, 0) {
		return fmt.Errorf("invalid series %q", k)
	}
	old, ok := d.values[k]
	if ok && old.timestamp == t && old.value != v {
		return fmt.Errorf("conflicting values for %s", k)
	}
	if !ok || t >= old.timestamp {
		d.values[k] = parityValue{v, t}
	}
	return nil
}

func parityFamilyName(name string) string {
	switch {
	case strings.HasPrefix(name, "process_"):
		return "process"
	case strings.Contains(name, "temperature"):
		return "temperature"
	case strings.HasPrefix(name, "nvlink_"):
		return "nvlink"
	case strings.HasPrefix(name, "pcie_"), strings.HasPrefix(name, "c2c_"):
		return "pcie_c2c"
	case strings.HasPrefix(name, "xid"), strings.HasPrefix(name, "ecc_"), strings.HasPrefix(name, "retired_"), strings.HasPrefix(name, "remapped_"):
		return "errors"
	case strings.Contains(name, "clock"), strings.HasPrefix(name, "throttle"):
		return "clocks_throttle"
	case strings.Contains(name, "power"), strings.Contains(name, "energy"):
		return "power_energy"
	case strings.HasPrefix(name, "memory_"), strings.HasPrefix(name, "bar1_"):
		return "memory"
	default:
		return "utilization"
	}
}

// Device used/free values in some references are complementary views of one
// snapshot. Derive the missing view only from coincident, valid observations.
func deriveParityMemory(d parityData) {
	for k, total := range d.values {
		if k.name != "memory_total_bytes" || k.dimension != "" {
			continue
		}
		used := parityKey{k.gpu, "memory_used_bytes", ""}
		free := parityKey{k.gpu, "memory_free_bytes", ""}
		for _, pair := range [][2]parityKey{{used, free}, {free, used}} {
			v, ok := d.values[pair[0]]
			if _, exists := d.values[pair[1]]; !exists && ok && !d.unsupported[pair[1]] && v.timestamp == total.timestamp && v.value >= 0 && v.value <= total.value {
				d.values[pair[1]] = parityValue{total.value - v.value, total.timestamp}
			}
		}
	}
}

func compareParity(o, r parityData, rel, abs float64) parityReceipt {
	deriveParityMemory(o)
	deriveParityMemory(r)
	result := parityReceipt{Verdict: "PASS", RelativeTolerance: rel, AbsoluteTolerance: abs, Families: make(map[string]*parityFamily), AttributionErrors: append([]string{}, o.attribution...)}
	if len(o.attribution) > 0 {
		result.Verdict = "FAIL"
	}
	slices.Sort(result.AttributionErrors)
	result.AttributionErrors = slices.Compact(result.AttributionErrors)
	for _, family := range parityFamilies {
		result.Families[family] = &parityFamily{Missing: []string{}, Extra: []string{}, Unsupported: []string{}, Comparisons: []parityComparison{}}
	}
	keys := make(map[parityKey]bool)
	for k := range o.values {
		keys[k] = true
	}
	for k := range r.values {
		keys[k] = true
	}
	for k := range o.unsupported {
		keys[k] = true
	}
	ordered := make([]parityKey, 0, len(keys))
	for k := range keys {
		ordered = append(ordered, k)
	}
	slices.SortFunc(ordered, func(a, b parityKey) int { return strings.Compare(a.String(), b.String()) })
	for _, k := range ordered {
		f := result.Families[parityFamilyName(k.name)]
		ov, hasO := o.values[k]
		rv, hasR := r.values[k]
		exact := parityExact(k.name)
		switch {
		case !hasO && !exact && (o.unsupported[k] || o.unsupported[parityKey{k.gpu, k.name, ""}]):
			label := k.String()
			if !slices.Contains(f.Unsupported, label) {
				f.Unsupported = append(f.Unsupported, label)
			}
		case !hasO && hasR:
			f.Missing = append(f.Missing, k.String())
			result.Verdict = "FAIL"
		case !hasR && hasO:
			f.Extra = append(f.Extra, k.String())
			if exact {
				result.Verdict = "FAIL"
			}
		case hasO && hasR:
			delta := math.Abs(ov.value - rv.value)
			// A nonrepresentable difference is a mismatch, with a saturated absolute delta.
			within := delta <= abs || delta/math.Abs(rv.value) <= rel
			if exact {
				within = ov.value == rv.value
			}
			var relative *float64
			if v := delta / math.Abs(rv.value); !math.IsNaN(v) && !math.IsInf(v, 0) {
				relative = &v
			}
			if ov.value == rv.value && rv.value == 0 {
				zero := 0.0
				relative = &zero
			}
			f.Comparisons = append(f.Comparisons, parityComparison{k.String(), ov.value, rv.value, min(delta, math.MaxFloat64), relative, within})
			if within {
				f.Match++
			} else {
				result.Verdict = "FAIL"
			}
		}
	}
	return result
}

type parityAlias struct {
	name  string
	scale float64
}

var parityReferenceAliases = map[string]parityAlias{
	"SM_CLOCK_HERTZ": {"sm_clock_mhz", 1e-6}, "MEMORY_CLOCK_HERTZ": {"memory_clock_mhz", 1e-6}, "GRAPHICS_CLOCK_HERTZ": {"graphics_clock_mhz", 1e-6},
	"GPU_TEMP_CELSIUS": {"temperature_celsius", 1}, "MEMORY_TEMP_CELSIUS": {"memory_temperature_celsius", 1},
	"BOARD_POWER_WATTS": {"power_milliwatts", 1000}, "BOARD_POWER_LIMIT_ENFORCED_WATTS": {"power_limit_milliwatts", 1000}, "GPU_ENERGY_JOULES_TOTAL": {"total_energy_millijoules", 1000},
	"GPU_UTIL_RATIO": {"gpu_utilization_pct", 100}, "MEMORY_UTIL_RATIO": {"memory_utilization_pct", 100}, "GR_ENGINE_UTIL_RATIO": {"gpu_engine_activity_pct", 100},
	"FB_USED_BYTES": {"memory_used_bytes", 1}, "FB_FREE_BYTES": {"memory_free_bytes", 1}, "FB_CAPACITY_BYTES": {"memory_total_bytes", 1}, "FB_RESERVED_BYTES": {"memory_reserved_bytes", 1},
	"BAR1_USED_BYTES": {"bar1_used_bytes", 1}, "BAR1_CAPACITY_BYTES": {"bar1_total_bytes", 1}, "BAR1_FREE_BYTES": {"bar1_free_bytes", 1},
	"XID_ERROR": {"xid_code", 1}, "ROW_REMAP_CORRECTABLE_TOTAL": {"remapped_correctable_rows", 1}, "ROW_REMAP_UNCORRECTABLE_TOTAL": {"remapped_uncorrectable_rows", 1}, "ROW_REMAP_FAILED": {"remapped_rows_failed", 1},
	"NVLINK_REPLAY_ERROR_TOTAL": {"nvlink_dl_replay_errors", 1}, "NVLINK_RECOVERY_ERROR_TOTAL": {"nvlink_dl_recovery_errors", 1},
	"NVLINK_CRC_FLIT_ERROR_TOTAL": {"nvlink_dl_crc_flit_errors", 1}, "NVLINK_CRC_DATA_ERROR_TOTAL": {"nvlink_dl_crc_data_errors", 1},
	"NVLINK_THROUGHPUT_BYTES_PER_SECOND": {"nvlink_total_bytes_per_sec", 1},
	"PCIE_REPLAY_TOTAL":                  {"pcie_replays", 1}, "PCIE_LINK_GEN": {"pcie_link_generation", 1}, "PCIE_LINK_WIDTH": {"pcie_link_width", 1},
	"PCIE_TX_BYTES_PER_SECOND": {"pcie_tx_bytes_per_sec", 1}, "PCIE_RX_BYTES_PER_SECOND": {"pcie_rx_bytes_per_sec", 1},
	"NVLINK_TX_BYTES_PER_SECOND": {"nvlink_tx_bytes_per_sec", 1}, "NVLINK_RX_BYTES_PER_SECOND": {"nvlink_rx_bytes_per_sec", 1},
	"PCIE_TX_BYTES_TOTAL": {"pcie_tx_bytes", 1}, "PCIE_RX_BYTES_TOTAL": {"pcie_rx_bytes", 1},
	"NVLINK_TX_BYTES_TOTAL": {"nvlink_tx_bytes", 1}, "NVLINK_RX_BYTES_TOTAL": {"nvlink_rx_bytes", 1},

	"GR_ENGINE_ACTIVE": {"gpu_engine_activity_pct", 100},
	"GPU_UTIL":         {"gpu_utilization_pct", 1}, "MEM_COPY_UTIL": {"memory_utilization_pct", 1},
	"SM_CLOCK": {"sm_clock_mhz", 1}, "MEM_CLOCK": {"memory_clock_mhz", 1}, "GRAPHICS_CLOCK": {"graphics_clock_mhz", 1},
	"GPU_TEMP": {"temperature_celsius", 1}, "MEM_TEMP": {"memory_temperature_celsius", 1},
	"POWER_USAGE": {"power_milliwatts", 1000}, "POWER_MGMT_LIMIT": {"power_limit_milliwatts", 1000},
	"TOTAL_ENERGY_CONSUMPTION": {"total_energy_millijoules", 1},
	"FB_USED":                  {"memory_used_bytes", 1048576}, "FB_FREE": {"memory_free_bytes", 1048576}, "FB_TOTAL": {"memory_total_bytes", 1048576}, "FB_RESERVED": {"memory_reserved_bytes", 1048576},
	"BAR1_USED": {"bar1_used_bytes", 1048576}, "BAR1_FREE": {"bar1_free_bytes", 1048576}, "BAR1_TOTAL": {"bar1_total_bytes", 1048576},
	"SM_ACTIVE": {"sm_activity_pct", 100}, "SM_OCCUPANCY": {"sm_occupancy_pct", 100}, "PIPE_TENSOR_ACTIVE": {"tensor_activity_pct", 100}, "DRAM_ACTIVE": {"dram_activity_pct", 100},
	"CLOCKS_EVENT_REASONS": {"throttle_mask", 1}, "CLOCK_THROTTLE_REASONS": {"throttle_mask", 1}, "XID_ERRORS": {"xid_code", 1},
	"ECC_SBE_AGG_TOTAL": {"ecc_corrected_errors", 1}, "ECC_DBE_AGG_TOTAL": {"ecc_uncorrected_errors", 1},
	"ECC_SBE_VOL_TOTAL": {"ecc_corrected_volatile_errors", 1}, "ECC_DBE_VOL_TOTAL": {"ecc_uncorrected_volatile_errors", 1},
	"CORRECTABLE_REMAPPED_ROWS": {"remapped_correctable_rows", 1}, "UNCORRECTABLE_REMAPPED_ROWS": {"remapped_uncorrectable_rows", 1},
	"ROW_REMAP_FAILURE": {"remapped_rows_failed", 1}, "ROW_REMAP_PENDING": {"remapped_rows_pending", 1},
	"NVLINK_REPLAY_ERROR_COUNT_TOTAL": {"nvlink_dl_replay_errors", 1}, "NVLINK_RECOVERY_ERROR_COUNT_TOTAL": {"nvlink_dl_recovery_errors", 1},
	"NVLINK_CRC_FLIT_ERROR_COUNT_TOTAL": {"nvlink_dl_crc_flit_errors", 1}, "NVLINK_CRC_DATA_ERROR_COUNT_TOTAL": {"nvlink_dl_crc_data_errors", 1},
	"NVLINK_BANDWIDTH_TOTAL": {"nvlink_link_bytes_total", 1}, "NVLINK_TX_BYTES": {"nvlink_tx_bytes", 1}, "NVLINK_RX_BYTES": {"nvlink_rx_bytes", 1},
	"PCIE_REPLAY_COUNTER": {"pcie_replays", 1}, "PCIE_TX_THROUGHPUT": {"pcie_tx_bytes_per_sec", 1024}, "PCIE_RX_THROUGHPUT": {"pcie_rx_bytes_per_sec", 1024},
	"PCIE_TX_BYTES": {"pcie_tx_bytes", 1}, "PCIE_RX_BYTES": {"pcie_rx_bytes", 1},
}

var parityDDNative = map[string]parityAlias{
	"sm_utilization": {"gpu_utilization_pct", 1}, "gr_engine_active": {"gpu_engine_activity_pct", 1},
	"sm_active": {"sm_activity_pct", 1}, "sm_occupancy": {"sm_occupancy_pct", 1}, "tensor_active": {"tensor_activity_pct", 1}, "dram_active": {"dram_activity_pct", 1},
	"clock.speed.sm": {"sm_clock_mhz", 1}, "clock.speed.sm.max": {"sm_clock_max_mhz", 1}, "clock.speed.memory": {"memory_clock_mhz", 1}, "clock.speed.graphics": {"graphics_clock_mhz", 1},
	"clock.throttled_while_active": {"throttle_active", 1}, "power.usage": {"power_milliwatts", 1}, "power.management_limit": {"power_limit_milliwatts", 1},
	"total_energy_consumption": {"total_energy_millijoules", 1}, "temperature": {"temperature_celsius", 1}, "memory.temperature": {"memory_temperature_celsius", 1},
	"memory.free": {"memory_free_bytes", 1}, "memory.used": {"memory_used_bytes", 1}, "memory.limit": {"memory_total_bytes", 1}, "memory.reserved": {"memory_reserved_bytes", 1},
	"memory.utilization": {"memory_utilization_pct", 100}, "memory.bar1.used": {"bar1_used_bytes", 1}, "memory.bar1.free": {"bar1_free_bytes", 1}, "memory.bar1.total": {"bar1_total_bytes", 1},
	"errors.xid.total": {"xid_count", 1}, "errors.xid": {"xid_code", 1},
	"errors.ecc.uncorrected.total": {"ecc_uncorrected_errors", 1}, "errors.ecc.corrected.total": {"ecc_corrected_errors", 1},
	"errors.ecc.uncorrected.volatile": {"ecc_uncorrected_volatile_errors", 1}, "errors.ecc.corrected.volatile": {"ecc_corrected_volatile_errors", 1},
	"remapped_rows.correctable": {"remapped_correctable_rows", 1}, "remapped_rows.uncorrectable": {"remapped_uncorrectable_rows", 1},
	"remapped_rows.failed": {"remapped_rows_failed", 1}, "remapped_rows.pending": {"remapped_rows_pending", 1}, "ecc.repair_pending.channel": {"ecc_repair_pending_channel", 1},
	"nvlink.throughput.raw.rx.total": {"nvlink_rx_bytes_per_sec", 1000}, "nvlink.throughput.raw.tx.total": {"nvlink_tx_bytes_per_sec", 1000},
	"nvlink.count.active": {"nvlink_active_links", 1}, "nvlink.errors.replay": {"nvlink_dl_replay_errors", 1}, "nvlink.errors.symbol": {"nvlink_symbol_errors", 1},
	"pci.throughput.rx": {"pcie_rx_bytes_per_sec", 1}, "pci.throughput.tx": {"pcie_tx_bytes_per_sec", 1}, "pci.replay_counter": {"pcie_replays", 1},
	"pci.link.width.current": {"pcie_link_width", 1}, "pci.link.speed.degraded": {"pcie_link_degraded", 1}, "pci.link.speed.current": {"pcie_link_rate", 1},
	"c2c.errors.interrupt": {"c2c_interrupt_errors", 1}, "c2c.errors.replay": {"c2c_replay_errors", 1}, "c2c.errors.replay.b2b": {"c2c_back_to_back_replay_errors", 1},
	"process.sm_active": {"process_sm_activity_pct", 1}, "process.memory.usage": {"process_memory_used_bytes", 1},
}

func parityMetric(name, unit string, attrs map[string]string, format string) (parityAlias, bool) {
	switch format {
	case "dcgm-prom":
		if name == "DCGM_EXP_XID_ERRORS_COUNT" || name == "DCGM_EXP_XID_ERRORS_TOTAL" {
			return parityAlias{"xid_code", 1}, true
		}
		suffix, ok := strings.CutPrefix(name, "DCGM_FI_DEV_")
		if !ok {
			suffix, ok = strings.CutPrefix(name, "DCGM_FI_PROF_")
			switch suffix {
			case "PCIE_RX_BYTES", "PCIE_TX_BYTES", "NVLINK_RX_BYTES", "NVLINK_TX_BYTES":
				suffix += "_PER_SECOND"
			}
		}
		if a, found := parityReferenceAliases[suffix]; ok && found {
			return a, true
		}
	case "datadog-json":
		suffix, ok := strings.CutPrefix(name, "gpu.")
		if a, found := parityDDNative[suffix]; ok && found {
			return a, true
		}
		if strings.HasPrefix(suffix, "clock.throttle_reasons.") {
			return parityAlias{"throttle_reason", 1}, true
		}
	default:
		if name == "hw.gpu.clock.throttle.bitmask" && unit == "1" {
			return parityAlias{"throttle_mask", 1}, true
		}
		if name == "hw.gpu.memory.usage" && unit == "By" {
			return parityAlias{"memory_used_bytes", 1}, true
		}
		// A byte counter and a throughput gauge are distinct series.
		dir := parityAttr(attrs, "network.io.direction", "direction")
		if dir == "receive" {
			dir = "rx"
		}
		if dir == "transmit" {
			dir = "tx"
		}
		if (name == "hw.gpu.io" || name == "hw.gpu.nvlink.io") && (dir == "rx" || dir == "tx") {
			bus := "pcie"
			if name == "hw.gpu.nvlink.io" {
				bus = "nvlink"
			}
			suffix := "_bytes"
			if unit == "By/s" {
				suffix += "_per_sec"
			}
			if unit == "By" || unit == "By/s" {
				return parityAlias{bus + "_" + dir + suffix, 1}, true
			}
		}
		for _, m := range telemetry.DDMetricMappings {
			if name != m.OTLP || m.Unit != unit {
				continue
			}
			suffix := strings.TrimPrefix(m.Datadog, "gpu.")
			if suffix == "memory.free" || suffix == "pci.link.speed.current" || strings.HasPrefix(suffix, "c2c.") || strings.Contains(suffix, "throughput") {
				continue
			}
			if a, ok := parityDDNative[suffix]; ok {
				a.scale = 1
				switch m.Unit {
				case "1":
					if strings.HasSuffix(a.name, "_pct") {
						a.scale = 100
					}
				case "W", "J":
					a.scale = 1000
				}
				return a, true
			}
		}
		name = strings.TrimPrefix(strings.TrimPrefix(name, "nvtelemetry."), "gpu.")
		switch name {
		case "xid_event", "xid_errors":
			name = "xid_code"
		case "clocks_event_reasons", "throttle_reasons":
			name = "throttle_mask"
		case "corrected_remapped_rows":
			name = "remapped_correctable_rows"
		case "uncorrected_remapped_rows":
			name = "remapped_uncorrectable_rows"
		case "remap_failure":
			name = "remapped_rows_failed"
		}
		if native, ok := telemetry.LookupMetricUnit(name); ok {
			ucum := map[string]string{"percent": "%", "bytes": "By", "bytes_per_sec": "By/s", "milliwatts": "mW", "millijoules": "mJ", "celsius": "Cel", "mhz": "MHz", "joules": "J", "count": "1"}[native]
			if unit == "" || unit == native || unit == ucum {
				return parityAlias{name, 1}, true
			}
			return parityAlias{}, false
		}
		for _, m := range parityDDNative {
			if m.name == name {
				return parityAlias{name, 1}, true
			}
		}
		for _, m := range parityReferenceAliases {
			if m.name == name {
				return parityAlias{name, 1}, true
			}
		}
		if name == "throttle_mask" || name == "xid_code" || name == "throttle_reason" {
			return parityAlias{name, 1}, true
		}
	}
	return parityAlias{}, false
}

func parityExact(name string) bool {
	return strings.HasPrefix(name, "throttle_") || name == "xid_code"
}

func parityAttr(a map[string]string, keys ...string) string {
	for _, key := range keys {
		if s := a[key]; s != "" {
			return s
		}
	}
	return ""
}

var parityThrottleBits = map[string]uint64{
	"gpu_idle":                    dcgm.ClocksEventReasonGpuIdle,
	"applications_clocks_setting": dcgm.ClocksEventReasonClocksSetting,
	"sw_power_cap":                dcgm.ClocksEventReasonSwPowerCap,
	"hw_slowdown":                 dcgm.ClocksEventReasonHwSlowdown,
	"sync_boost":                  dcgm.ClocksEventReasonSyncBoost,
	"sw_thermal_slowdown":         dcgm.ClocksEventReasonSwThermal,
	"hw_thermal_slowdown":         dcgm.ClocksEventReasonHwThermal,
	"hw_power_brake_slowdown":     dcgm.ClocksEventReasonHwPowerBrake,
	"display_clock_setting":       dcgm.ClocksEventReasonDisplayClocks,
}

func addParityMetric(d parityData, name, unit, raw, format string, a map[string]string, t uint64, unsupported bool) error {
	alias, ok := parityMetric(name, unit, a, format)
	if !ok {
		if unsupported {
			return fmt.Errorf("unknown capability metric %q", name)
		}
		return nil
	}
	gpu := parityAttr(a, "gpu.uuid", "nvtelemetry.device.uuid", "UUID", "uuid", "gpu_uuid", "device_uuid")
	k := parityKey{gpu: gpu, name: alias.name}
	if strings.HasPrefix(k.name, "process_") {
		k.dimension = parityAttr(a, "process.pid", "nvtelemetry.process.pid", "pid", "process_id")
	}
	if strings.HasPrefix(k.name, "nvlink_") {
		k.dimension = parityAttr(a, "link", "link_id", "nvlink.link.id")
	}
	if gpu == "" || (strings.HasPrefix(k.name, "process_") && k.dimension == "" && !unsupported) {
		return fmt.Errorf("missing identity for %s", name)
	}
	if unsupported {
		d.unsupported[k] = true
		return nil
	}
	v, err := strconv.ParseFloat(raw, 64)
	if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
		return fmt.Errorf("invalid value for %s", name)
	}
	switch k.name {
	case "throttle_reason":
		if v != 0 && v != 1 {
			return fmt.Errorf("invalid throttle reason state")
		}
		if v == 0 {
			return nil
		}
		reason := parityAttr(a, "reason", "throttle.reason")
		if reason == "" {
			reason = strings.TrimPrefix(name, "gpu.clock.throttle_reasons.")
		}
		if reason == name && name == "throttle_reason" {
			return fmt.Errorf("missing throttle reason")
		}
		if reason == "none" {
			return nil
		}
		k.dimension = reason
		if bit, ok := parityThrottleBits[reason]; ok {
			k.dimension = strconv.FormatUint(bit, 10)
		}
		return d.add(k, 1, 0)
	case "throttle_mask":
		mask, err := strconv.ParseUint(raw, 10, 64)
		if err != nil {
			return fmt.Errorf("invalid throttle bitmask")
		}
		k.name = "throttle_reason"
		for i := 0; i < 64; i++ {
			bit := uint64(1) << i
			if mask&bit != 0 {
				k.dimension = strconv.FormatUint(bit, 10)
				if err := d.add(k, 1, 0); err != nil {
					return err
				}
			}
		}
		return nil
	case "xid_code":
		if labeled := parityAttr(a, "xid_code", "gpu.xid.code", "xid"); labeled != "" {
			if v == 0 {
				return nil
			}
			raw = labeled
		}
		code, err := strconv.ParseUint(raw, 10, 32)
		if err != nil {
			return fmt.Errorf("invalid XID code")
		}
		if code == 0 {
			return nil
		}
		k.dimension = strconv.FormatUint(code, 10)
		return d.add(k, 1, 0)
	}
	return d.add(k, v*alias.scale, t)
}

type parityAttribute struct {
	Key   string `json:"key"`
	Value struct {
		String  string          `json:"stringValue"`
		Integer json.RawMessage `json:"intValue"`
		List    *struct {
			Values []parityAttribute `json:"values"`
		} `json:"kvlistValue"`
	} `json:"value"`
}

func parityAttributes(base map[string]string, attrs []parityAttribute) (map[string]string, error) {
	a := make(map[string]string, len(base)+len(attrs))
	for k, v := range base {
		a[k] = v
	}
	seen := make(map[string]bool)
	for _, attr := range attrs {
		if attr.Key == "" || seen[attr.Key] {
			return nil, fmt.Errorf("missing or duplicate OTLP attribute")
		}
		seen[attr.Key] = true
		s := attr.Value.String
		if len(attr.Value.Integer) > 0 {
			s = strings.Trim(string(attr.Value.Integer), "\"")
		}
		if prior, ok := a[attr.Key]; ok && prior != s {
			return nil, fmt.Errorf("conflicting OTLP attribute %s", attr.Key)
		}
		a[attr.Key] = s
	}
	return a, nil
}

type parityPoint struct {
	Attributes []parityAttribute `json:"attributes"`
	Double     json.RawMessage   `json:"asDouble"`
	Integer    json.RawMessage   `json:"asInt"`
	Timestamp  json.RawMessage   `json:"timeUnixNano"`
}
type parityPoints struct {
	Points []parityPoint `json:"dataPoints"`
}
type parityMetricRecord struct {
	Name  string        `json:"name"`
	Unit  string        `json:"unit"`
	Gauge *parityPoints `json:"gauge"`
	Sum   *parityPoints `json:"sum"`
}
type parityLogRecord struct {
	Attributes []parityAttribute    `json:"attributes"`
	Body       parityAttributeValue `json:"body"`
	Timestamp  json.RawMessage      `json:"timeUnixNano"`
}
type parityAttributeValue struct {
	List *struct {
		Values []parityAttribute `json:"values"`
	} `json:"kvlistValue"`
}
type parityResource struct {
	Resource struct {
		Attributes []parityAttribute `json:"attributes"`
	} `json:"resource"`
	Metrics []struct {
		Metrics []parityMetricRecord `json:"metrics"`
	} `json:"scopeMetrics"`
	Logs []struct {
		Logs []parityLogRecord `json:"logRecords"`
	} `json:"scopeLogs"`
}
type parityCapability struct {
	GPU    string `json:"gpu_uuid"`
	Metric string `json:"metric"`
	Unit   string `json:"unit,omitempty"`
	State  string `json:"status"`
}

func parseParityOTLP(b []byte) (parityData, error) {
	d := newParityData()
	decoder := json.NewDecoder(bytes.NewReader(b))
	for {
		var envelope struct {
			Metrics      []parityResource   `json:"resourceMetrics"`
			Logs         []parityResource   `json:"resourceLogs"`
			Capabilities []parityCapability `json:"capabilities"`
		}
		if err := decoder.Decode(&envelope); err != nil {
			if err == io.EOF {
				break
			}
			return d, err
		}
		if envelope.Metrics == nil && envelope.Logs == nil && envelope.Capabilities == nil {
			return d, fmt.Errorf("missing OTLP envelope")
		}
		for _, c := range envelope.Capabilities {
			if c.GPU == "" || c.Metric == "" || c.State != "unsupported_on_hw" {
				return d, fmt.Errorf("invalid capability")
			}
			if err := addParityMetric(d, c.Metric, c.Unit, "", "", map[string]string{"gpu.uuid": c.GPU}, 0, true); err != nil {
				return d, err
			}
		}
		for _, r := range append(envelope.Metrics, envelope.Logs...) {
			base, err := parityAttributes(nil, r.Resource.Attributes)
			if err != nil {
				return d, err
			}
			for _, scope := range r.Metrics {
				for _, m := range scope.Metrics {
					p := m.Gauge
					if m.Sum != nil {
						if p != nil {
							return d, fmt.Errorf("multiple OTLP metric data types")
						}
						p = m.Sum
					}
					if p == nil {
						continue
					}
					if m.Name == "" || len(p.Points) == 0 {
						return d, fmt.Errorf("empty OTLP metric")
					}
					for _, point := range p.Points {
						a, err := parityAttributes(base, point.Attributes)
						if err != nil {
							return d, err
						}
						auditParityAttribution(&d, m.Name, a)
						raw := point.Integer
						if len(point.Double) > 0 {
							if len(raw) > 0 {
								return d, fmt.Errorf("multiple OTLP point values")
							}
							raw = point.Double
						}
						if len(raw) == 0 {
							return d, fmt.Errorf("missing OTLP point value")
						}
						t, err := parityTimestamp(point.Timestamp)
						if err != nil {
							return d, err
						}
						if err := addParityMetric(d, m.Name, m.Unit, strings.Trim(string(raw), "\""), "", a, t, false); err != nil {
							return d, err
						}
					}
				}
			}
			for _, scope := range r.Logs {
				for _, record := range scope.Logs {
					a, err := parityAttributes(base, record.Attributes)
					if err != nil {
						return d, err
					}
					auditParityAttribution(&d, "log", a)
					if record.Body.List == nil {
						continue
					}
					v, err := parityAttributes(nil, record.Body.List.Values)
					if err != nil {
						return d, err
					}
					name := v["name"]
					unsupported := v["status"] == "unsupported_on_hw" || v["status"] == "unavailable" && v["unavailable_reason"] == "unsupported"
					raw := parityAttr(v, "value_uint64", "value_int64", "value_float64")
					if !unsupported && raw == "" {
						continue
					}
					if _, ok := parityMetric(name, v["unit"], a, ""); !ok {
						continue
					}
					if err := addParityMetric(d, name, v["unit"], raw, "", a, 0, unsupported); err != nil {
						return d, err
					}
				}
			}
		}
	}
	if len(d.values) == 0 && len(d.unsupported) == 0 {
		return d, fmt.Errorf("empty OTLP dump")
	}
	return d, nil
}

func parityTimestamp(b json.RawMessage) (uint64, error) {
	if len(b) == 0 {
		return 0, nil
	}
	t, err := strconv.ParseUint(strings.Trim(string(b), "\""), 10, 64)
	if err != nil {
		return 0, fmt.Errorf("invalid timestamp: %w", err)
	}
	return t, nil
}

func auditParityAttribution(d *parityData, name string, a map[string]string) {
	keys := []string{"k8s.pod.uid", "k8s.pod.name", "k8s.namespace.name", "k8s.container.name", "k8s.node.name", "gpu.uuid"}
	state := a["gpu.allocation.state"]
	process := strings.Contains(name, "process") || a["nvtelemetry.observation.scope"] == "process" || parityAttr(a, "process.pid", "nvtelemetry.process.pid") != ""
	pod := parityAttr(a, keys[:4]...) != "" || parityAttr(a, "nvtelemetry.owner.pod_uid", "nvtelemetry.owner.container_id") != ""
	attributed := process || pod || state == "allocated" || state == "attributed"
	if state == "unallocated" {
		if process || pod {
			d.attribution = append(d.attribution, name+": unallocated series carries pod or process attribution")
		}
		return
	}
	if !attributed {
		return
	}
	for _, k := range keys {
		if strings.TrimSpace(a[k]) == "" {
			d.attribution = append(d.attribution, parityAttr(a, "gpu.uuid", "nvtelemetry.device.uuid")+"/"+name+": missing "+k)
		}
	}
}

func parseParityReference(b []byte, format string) (parityData, error) {
	d := newParityData()
	switch format {
	case "dcgm-prom":
		samples, err := telemetry.ReadExposition(context.Background(), bytes.NewReader(b), telemetry.ExpositionOptions{MaxBytes: parityFileLimit, MaxSamples: 32768, MaxLabels: 64, MaxLineBytes: 32768})
		if err != nil {
			return d, err
		}
		recognized := false
		for _, s := range samples {
			if _, ok := parityMetric(s.Name, s.Unit, s.Labels, format); ok {
				recognized = true
			}
			if err := addParityMetric(d, s.Name, s.Unit, s.RawValue, format, s.Labels, uint64(max(s.TimestampUnix, 0)), false); err != nil {
				return d, err
			}
		}
		if !recognized {
			return d, fmt.Errorf("no recognized DCGM samples")
		}
	case "datadog-json":
		type series struct {
			Metric    string            `json:"metric"`
			Value     json.RawMessage   `json:"value"`
			Points    []json.RawMessage `json:"points"`
			PointList []json.RawMessage `json:"pointlist"`
			Scope     string            `json:"scope"`
			Tags      []string          `json:"tags"`
			GPU       string            `json:"gpu_uuid"`
		}
		var rows []series
		b = bytes.TrimSpace(b)
		if len(b) > 0 && b[0] == '[' {
			if err := json.Unmarshal(b, &rows); err != nil {
				return d, err
			}
		} else {
			var doc struct {
				Series []series `json:"series"`
			}
			if err := json.Unmarshal(b, &doc); err != nil {
				return d, err
			}
			rows = doc.Series
		}
		recognized := false
		for _, s := range rows {
			if _, ok := parityMetric(s.Metric, "", nil, format); !ok {
				continue
			}
			recognized = true
			a := map[string]string{"gpu_uuid": s.GPU}
			if len(s.PointList) > 0 {
				if len(s.Points) > 0 {
					return d, fmt.Errorf("ambiguous Datadog point lists")
				}
				s.Points = s.PointList
			}
			for _, tag := range append(s.Tags, strings.Split(s.Scope, ",")...) {
				k, v, ok := strings.Cut(tag, ":")
				if !ok {
					continue
				}
				if prior := a[k]; prior != "" && prior != v {
					return d, fmt.Errorf("conflicting Datadog tag %s", k)
				}
				a[k] = v
			}
			if len(s.Value) > 0 {
				if len(s.Points) > 0 {
					return d, fmt.Errorf("ambiguous Datadog points")
				}
				if err := addParityMetric(d, s.Metric, "", strings.Trim(string(s.Value), "\""), format, a, 0, false); err != nil {
					return d, err
				}
				continue
			}
			if len(s.Points) == 0 {
				return d, fmt.Errorf("missing points for %s", s.Metric)
			}
			for _, raw := range s.Points {
				var point []json.RawMessage
				if err := json.Unmarshal(raw, &point); err != nil || len(point) != 2 {
					return d, fmt.Errorf("invalid Datadog point")
				}
				t, err := parityTimestamp(point[0])
				if err != nil {
					return d, err
				}
				if err := addParityMetric(d, s.Metric, "", strings.Trim(string(point[1]), "\""), format, a, t, false); err != nil {
					return d, err
				}
			}
		}
		if !recognized {
			return d, fmt.Errorf("no recognized Datadog samples")
		}
	default:
		return d, fmt.Errorf("unknown format %q", format)
	}
	return d, nil
}
