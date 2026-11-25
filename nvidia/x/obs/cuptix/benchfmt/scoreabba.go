package benchfmt

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"
)

// ScoreABBANVML captures the optional NVML telemetry summary recorded alongside
// a ScoreABBA benchmark metadata receipt.
type ScoreABBANVML struct {
	Available     bool     `json:"available"`
	DriverVersion string   `json:"driver_version,omitempty"`
	DeviceName    string   `json:"device_name,omitempty"`
	Samples       int      `json:"samples,omitempty"`
	SMClockMHzMin int      `json:"sm_clock_mhz_min,omitempty"`
	SMClockMHzMax int      `json:"sm_clock_mhz_max,omitempty"`
	MaxPowerW     *float64 `json:"max_power_w,omitempty"`
	ThrottleHits  int      `json:"throttle_hits,omitempty"`
}

// ScoreABBAVerdictResult mirrors the JSON output of hotreload.ScoreABBA without
// importing or forking nvidia/x/cuda/hotreload.
type ScoreABBAVerdictResult struct {
	Verdict          string   `json:"verdict"`
	Outcome          string   `json:"outcome"`
	ParityPassed     *bool    `json:"parity_passed,omitempty"`
	HeldOutPassed    *bool    `json:"held_out_passed,omitempty"`
	MeanSpeedupPct   *float64 `json:"mean_speedup_pct,omitempty"`
	MedianSpeedupPct *float64 `json:"median_speedup_pct,omitempty"`
	MeanDeltaNS      *float64 `json:"mean_delta_ns,omitempty"`
	MedianDeltaNS    *float64 `json:"median_delta_ns,omitempty"`
	StdErrNS         *float64 `json:"std_err_ns,omitempty"`
	TStat            *float64 `json:"t_stat,omitempty"`
	ValidBlocks      int64    `json:"valid_blocks,omitempty"`
	RejectedBlocks   int64    `json:"rejected_blocks,omitempty"`
	ThrottledSamples int64    `json:"throttled_samples,omitempty"`
	ScorerDigest     string   `json:"scorer_digest,omitempty"`
	ProbeDigest      string   `json:"probe_digest,omitempty"`
	ReferenceDigest  string   `json:"reference_digest,omitempty"`
	DeviceArch       string   `json:"device_arch,omitempty"`
	Reason           string   `json:"reason,omitempty"`
}

// ScoreABBAVerdictReceipt mirrors a wrapped ScoreABBA verdict receipt file
// (such as slot*_verdict.json) or a standalone ScoreABBAVerdictResult JSON.
type ScoreABBAVerdictReceipt struct {
	OSScorerUID        int                     `json:"os_scorer_uid,omitempty"`
	OSEUID             int                     `json:"os_euid,omitempty"`
	WorkerUID          int                     `json:"worker_uid,omitempty"`
	GPULockHeld        string                  `json:"gpu_lock_held,omitempty"`
	NVMLDriver         string                  `json:"nvml_driver,omitempty"`
	NVMLDevice         string                  `json:"nvml_device,omitempty"`
	ForeignApps        *int                    `json:"foreign_apps,omitempty"`
	ScorerBinarySHA256 string                  `json:"scorer_binary_sha256,omitempty"`
	Result             *ScoreABBAVerdictResult `json:"result,omitempty"`
	AllUIDChecksOK     *bool                   `json:"all_uid_checks_ok,omitempty"`
}

// ScoreABBAShapeStat is one per-shape ABBA comparison entry from a kernel
// benchmark metadata receipt (such as tileir_benchmark_meta.json).
type ScoreABBAShapeStat struct {
	ShapeName      string         `json:"shape_name"`
	HeldOut        *bool          `json:"held_out,omitempty"`
	ParityPassed   *bool          `json:"parity_passed,omitempty"`
	Operations     int64          `json:"operations,omitempty"`
	MaxErr         *float64       `json:"max_err,omitempty"`
	MedAUS         *float64       `json:"med_a_us,omitempty"`
	MedBUS         *float64       `json:"med_b_us,omitempty"`
	MedANS         *float64       `json:"med_a_ns,omitempty"`
	MedBNS         *float64       `json:"med_b_ns,omitempty"`
	DeltaUS        *float64       `json:"delta_us,omitempty"`
	SpeedupRatio   *float64       `json:"speedup_ratio,omitempty"`
	SpeedupPct     *float64       `json:"speedup_pct,omitempty"`
	ATFLOPS        *float64       `json:"a_tflops,omitempty"`
	BTFLOPS        *float64       `json:"b_tflops,omitempty"`
	AGBPerS        *float64       `json:"a_gb_per_s,omitempty"`
	BGBPerS        *float64       `json:"b_gb_per_s,omitempty"`
	APctRoofline   *float64       `json:"a_pct_roofline,omitempty"`
	BPctRoofline   *float64       `json:"b_pct_roofline,omitempty"`
	BaseMetrics    *KernelMetrics `json:"a_resources,omitempty"`
	CandMetrics    *KernelMetrics `json:"b_resources,omitempty"`
	ErrVsFP32Ref   *float64       `json:"err_vs_fp32_ref,omitempty"`
	ErrVsCuBLASLt  *float64       `json:"err_vs_cublaslt,omitempty"`
}

// ScoreABBAReceipt holds decoded ScoreABBA metadata, shape statistics across
// one or more slots, and an optional verdict result.
type ScoreABBAReceipt struct {
	DeviceName         string                          `json:"device_name,omitempty"`
	Arch               string                          `json:"arch,omitempty"`
	TorchVersion       string                          `json:"torch_version,omitempty"`
	NVRTCVersion       string                          `json:"nvrtc_version,omitempty"`
	GPULockHeld        string                          `json:"gpu_lock_held,omitempty"`
	NVMLDriver         string                          `json:"nvml_driver,omitempty"`
	NVMLDevice         string                          `json:"nvml_device,omitempty"`
	ScorerBinarySHA256 string                          `json:"scorer_binary_sha256,omitempty"`
	NVML               *ScoreABBANVML                  `json:"nvml,omitempty"`
	Verdict            *ScoreABBAVerdictResult         `json:"result,omitempty"`
	Slots              map[string][]ScoreABBAShapeStat `json:"slots,omitempty"`
}

// ScoreABBAOptions controls conversion of a ScoreABBAReceipt into a canonical
// benchfmt.Run.
type ScoreABBAOptions struct {
	// Source identifies the input artifact in Sample.Source (default "scoreabba.json").
	Source string
	// BenchmarkPrefix is the Go benchmark name prefix (default "BenchmarkScoreABBA").
	BenchmarkPrefix string
	// Package sets the optional "pkg" config header.
	Package string
	// SlotFilter, when non-empty, restricts output to the named slot.
	SlotFilter string
	// Verdict optionally merges a standalone ScoreABBA verdict receipt (such as
	// slot*_verdict.json) into the converted run's config headers and provenance.
	Verdict *ScoreABBAVerdictReceipt
	// Resources optionally joins occupancy, SM resource, roofline, and hardware
	// counter metrics onto matching rows. Keys are merged in precedence order
	// (more specific keys fill unset fields first):
	//   "<slot>/<shape>:<arm>", "<slot>/<shape>", "<shape>:<arm>", "<shape>", "<slot>:<arm>", "<slot>", "<arm>"
	// where <arm> is "base" or "cand".
	Resources map[string]KernelMetrics
}

// DetectJSONFormat inspects a JSON document and reports whether it is a
// canonical "benchfmt" run or a "scoreabba" receipt.
func DetectJSONFormat(data []byte) (string, error) {
	var top map[string]json.RawMessage
	if err := decodeSingleJSON(bytes.NewReader(data), &top, maxInputBytes); err != nil {
		return "", err
	}
	if _, hasVersion := top["version"]; hasVersion {
		return "benchfmt", nil
	}
	if _, hasSamples := top["samples"]; hasSamples {
		return "benchfmt", nil
	}
	if _, hasResult := top["result"]; hasResult {
		return "scoreabba", nil
	}
	if _, hasVerdict := top["verdict"]; hasVerdict {
		if _, hasOutcome := top["outcome"]; hasOutcome {
			return "scoreabba", nil
		}
	}
	if _, hasShapes := top["shapes"]; hasShapes {
		return "scoreabba", nil
	}
	if _, hasShapeStats := top["shape_stats"]; hasShapeStats {
		return "scoreabba", nil
	}
	if _, hasSlots := top["slots"]; hasSlots {
		return "scoreabba", nil
	}
	for k := range top {
		if strings.HasSuffix(k, "_stats") {
			return "scoreabba", nil
		}
	}
	return "", fmt.Errorf("benchfmt: unrecognized JSON format (expected benchfmt Run or ScoreABBA receipt)")
}

// DecodeScoreABBA reads a ScoreABBA metadata receipt (such as
// tileir_benchmark_meta.json), a wrapped verdict receipt (such as
// slot*_verdict.json), or a standalone ScoreABBAVerdictResult JSON.
func DecodeScoreABBA(r io.Reader) (ScoreABBAReceipt, error) {
	var raw map[string]json.RawMessage
	if err := decodeSingleJSON(r, &raw, maxInputBytes); err != nil {
		return ScoreABBAReceipt{}, fmt.Errorf("benchfmt: decode scoreabba: %w", err)
	}
	var rec ScoreABBAReceipt
	rec.Slots = make(map[string][]ScoreABBAShapeStat)

	unmarshalString := func(key string, dst *string) error {
		b, ok := raw[key]
		if !ok || string(bytes.TrimSpace(b)) == "null" {
			return nil
		}
		if err := json.Unmarshal(b, dst); err != nil {
			return fmt.Errorf("field %q: %w", key, err)
		}
		return nil
	}
	for _, f := range []struct {
		key string
		dst *string
	}{
		{"device_name", &rec.DeviceName},
		{"arch", &rec.Arch},
		{"torch_version", &rec.TorchVersion},
		{"nvrtc_version", &rec.NVRTCVersion},
		{"gpu_lock_held", &rec.GPULockHeld},
		{"nvml_driver", &rec.NVMLDriver},
		{"nvml_device", &rec.NVMLDevice},
		{"scorer_binary_sha256", &rec.ScorerBinarySHA256},
	} {
		if err := unmarshalString(f.key, f.dst); err != nil {
			return ScoreABBAReceipt{}, fmt.Errorf("benchfmt: decode scoreabba: %w", err)
		}
	}
	if b, ok := raw["nvml"]; ok && string(bytes.TrimSpace(b)) != "null" {
		var nvml ScoreABBANVML
		if err := json.Unmarshal(b, &nvml); err != nil {
			return ScoreABBAReceipt{}, fmt.Errorf("benchfmt: decode scoreabba: field %q: %w", "nvml", err)
		}
		rec.NVML = &nvml
	}
	if b, ok := raw["result"]; ok && string(bytes.TrimSpace(b)) != "null" {
		var v ScoreABBAVerdictResult
		if err := json.Unmarshal(b, &v); err != nil {
			return ScoreABBAReceipt{}, fmt.Errorf("benchfmt: decode scoreabba: field %q: %w", "result", err)
		}
		if v.Verdict != "" || v.Outcome != "" {
			rec.Verdict = &v
		}
	} else if _, hasVerdict := raw["verdict"]; hasVerdict {
		if _, hasOutcome := raw["outcome"]; hasOutcome {
			reencoded, err := json.Marshal(raw)
			if err != nil {
				return ScoreABBAReceipt{}, fmt.Errorf("benchfmt: decode scoreabba: %w", err)
			}
			var v ScoreABBAVerdictResult
			if err := json.Unmarshal(reencoded, &v); err != nil {
				return ScoreABBAReceipt{}, fmt.Errorf("benchfmt: decode scoreabba: %w", err)
			}
			rec.Verdict = &v
		}
	}

	if b, ok := raw["slots"]; ok && string(bytes.TrimSpace(b)) != "null" {
		var slots map[string][]ScoreABBAShapeStat
		if err := json.Unmarshal(b, &slots); err != nil {
			return ScoreABBAReceipt{}, fmt.Errorf("benchfmt: decode scoreabba: field %q: %w", "slots", err)
		}
		for slotName, stats := range slots {
			rec.Slots[slotName] = stats
		}
	}

	for _, key := range slices.Sorted(maps.Keys(raw)) {
		if !strings.HasSuffix(key, "_stats") && key != "shapes" && key != "shape_stats" {
			continue
		}
		trimmed := bytes.TrimSpace(raw[key])
		if len(trimmed) == 0 || trimmed[0] != '[' {
			continue
		}
		var stats []ScoreABBAShapeStat
		if err := json.Unmarshal(trimmed, &stats); err != nil {
			return ScoreABBAReceipt{}, fmt.Errorf("benchfmt: decode scoreabba: field %q: %w", key, err)
		}
		slotName := strings.TrimSuffix(key, "_stats")
		if key == "shapes" || key == "shape_stats" {
			slotName = "default"
		}
		rec.Slots[slotName] = stats
	}

	if len(rec.Slots) == 0 && rec.Verdict == nil {
		return ScoreABBAReceipt{}, fmt.Errorf("benchfmt: decode scoreabba: no shape stats or verdict found")
	}
	return rec, nil
}

// DecodeScoreABBAVerdict reads a standalone ScoreABBA verdict receipt JSON
// (either wrapped in {"result": {...}} or a flat ScoreABBAVerdictResult).
func DecodeScoreABBAVerdict(r io.Reader) (ScoreABBAVerdictReceipt, error) {
	var raw map[string]json.RawMessage
	if err := decodeSingleJSON(r, &raw, maxInputBytes); err != nil {
		return ScoreABBAVerdictReceipt{}, fmt.Errorf("benchfmt: decode scoreabba verdict: %w", err)
	}
	reencoded, err := json.Marshal(raw)
	if err != nil {
		return ScoreABBAVerdictReceipt{}, fmt.Errorf("benchfmt: decode scoreabba verdict: %w", err)
	}
	var receipt ScoreABBAVerdictReceipt
	if err := json.Unmarshal(reencoded, &receipt); err != nil {
		return ScoreABBAVerdictReceipt{}, fmt.Errorf("benchfmt: decode scoreabba verdict: %w", err)
	}
	if receipt.Result == nil {
		var flat ScoreABBAVerdictResult
		if err := json.Unmarshal(reencoded, &flat); err != nil {
			return ScoreABBAVerdictReceipt{}, fmt.Errorf("benchfmt: decode scoreabba verdict: %w", err)
		}
		if flat.Verdict != "" || flat.Outcome != "" {
			receipt.Result = &flat
		}
	}
	if receipt.Result == nil || (receipt.Result.Verdict == "" && receipt.Result.Outcome == "") {
		return ScoreABBAVerdictReceipt{}, fmt.Errorf("benchfmt: decode scoreabba verdict: missing verdict result")
	}
	return receipt, nil
}

// cudaprofResourceJSON mirrors cudaprof.Resource from cudaprof kernels -json.
type cudaprofResourceJSON struct {
	Value  uint32 `json:"value"`
	Known  bool   `json:"known"`
	Varies bool   `json:"varies"`
}

// cudaprofKernelResourcesJSON mirrors cudaprof KernelResources from kernels -json.
type cudaprofKernelResourcesJSON struct {
	RegistersPerThread cudaprofResourceJSON `json:"registers_per_thread"`
	StaticSharedBytes  cudaprofResourceJSON `json:"static_shared_bytes"`
	DynamicSharedBytes cudaprofResourceJSON `json:"dynamic_shared_bytes"`
	ThreadsPerBlock    cudaprofResourceJSON `json:"threads_per_block"`
	BlocksPerSM        *int                 `json:"blocks_per_sm"`
	OccupancyPct       *float64             `json:"occ_pct,omitempty"`
	WaveEffPct         *float64             `json:"wave_eff_pct,omitempty"`
	TMEMCols           *float64             `json:"tmem_cols,omitempty"`
	TFLOPS             *float64             `json:"tflops,omitempty"`
	GBPerSec           *float64             `json:"gb_per_s,omitempty"`
	PctRoofline        *float64             `json:"pct_roofline,omitempty"`
	SMBusyPct          *float64             `json:"sm_busy_pct,omitempty"`
	DRAMPct            *float64             `json:"dram_pct,omitempty"`
	L2HitPct           *float64             `json:"l2_hit_pct,omitempty"`
}

// DecodeKernelResources reads optional kernel occupancy/resource/roofline JSON
// in either of two layouts:
//  1. A direct map of key -> KernelMetrics (e.g. "shape:cand": {"blocks_per_sm": 2, ...}).
//  2. A cudaprof "kernels -json" report containing a "kernels" array with per-kernel
//     "resources" objects. When maxThreadsPerSM > 0 and both blocks_per_sm and
//     non-varying threads_per_block are known (and occ_pct is not already set),
//     occ-pct is derived as (blocks_per_sm * threads_per_block) / maxThreadsPerSM * 100.
func DecodeKernelResources(r io.Reader, maxThreadsPerSM int) (map[string]KernelMetrics, error) {
	if maxThreadsPerSM < 0 {
		return nil, fmt.Errorf("benchfmt: decode kernel resources: negative maxThreadsPerSM %d", maxThreadsPerSM)
	}
	var raw map[string]json.RawMessage
	if err := decodeSingleJSON(r, &raw, maxInputBytes); err != nil {
		return nil, fmt.Errorf("benchfmt: decode kernel resources: %w", err)
	}
	if b, ok := raw["kernels"]; ok && len(bytes.TrimSpace(b)) > 0 && bytes.TrimSpace(b)[0] == '[' {
		var kernels []struct {
			Kernel    string                      `json:"kernel"`
			Resources cudaprofKernelResourcesJSON `json:"resources"`
		}
		if err := json.Unmarshal(b, &kernels); err != nil {
			return nil, fmt.Errorf("benchfmt: decode kernel resources: kernels: %w", err)
		}
		out := make(map[string]KernelMetrics, len(kernels))
		for _, k := range kernels {
			if strings.TrimSpace(k.Kernel) == "" {
				continue
			}
			km := kernelMetricsFromCudaprof(k.Resources, maxThreadsPerSM)
			if !km.IsEmpty() {
				out[k.Kernel] = km
			}
		}
		return out, nil
	}

	out := make(map[string]KernelMetrics, len(raw))
	for _, k := range slices.Sorted(maps.Keys(raw)) {
		var km KernelMetrics
		dec := json.NewDecoder(bytes.NewReader(raw[k]))
		dec.DisallowUnknownFields()
		if err := dec.Decode(&km); err != nil {
			return nil, fmt.Errorf("benchfmt: decode kernel resources: key %q: %w", k, err)
		}
		out[k] = km
	}
	return out, nil
}

func kernelMetricsFromCudaprof(res cudaprofKernelResourcesJSON, maxThreadsPerSM int) KernelMetrics {
	var km KernelMetrics
	km.TFLOPS = cloneFloatPtr(res.TFLOPS)
	km.GBPerSec = cloneFloatPtr(res.GBPerSec)
	km.PctRoofline = cloneFloatPtr(res.PctRoofline)
	km.OccupancyPct = cloneFloatPtr(res.OccupancyPct)
	km.WaveEffPct = cloneFloatPtr(res.WaveEffPct)
	km.TMEMCols = cloneFloatPtr(res.TMEMCols)
	km.SMBusyPct = cloneFloatPtr(res.SMBusyPct)
	km.DRAMPct = cloneFloatPtr(res.DRAMPct)
	km.L2HitPct = cloneFloatPtr(res.L2HitPct)

	if res.BlocksPerSM != nil {
		km.BlocksPerSM = Float64(float64(*res.BlocksPerSM))
	}
	if res.RegistersPerThread.Known && !res.RegistersPerThread.Varies {
		km.RegsPerThread = Float64(float64(res.RegistersPerThread.Value))
	}
	if res.StaticSharedBytes.Known && !res.StaticSharedBytes.Varies &&
		res.DynamicSharedBytes.Known && !res.DynamicSharedBytes.Varies {
		total := float64(res.StaticSharedBytes.Value) + float64(res.DynamicSharedBytes.Value)
		km.SmemBytes = Float64(total)
	}
	if km.OccupancyPct == nil && maxThreadsPerSM > 0 && res.BlocksPerSM != nil &&
		res.ThreadsPerBlock.Known && !res.ThreadsPerBlock.Varies {
		occ := (float64(*res.BlocksPerSM) * float64(res.ThreadsPerBlock.Value) / float64(maxThreadsPerSM)) * 100
		km.OccupancyPct = Float64(occ)
	}
	return km
}

// ConvertScoreABBA converts a decoded ScoreABBAReceipt (plus optional verdict
// receipt and joined kernel resource metrics) into a canonical benchfmt.Run.
//
// Each shape stat emits two Go benchmark rows: baseline (arm=base) and
// candidate (arm=cand), suitable for direct comparison with
// `benchstat -col /arm`. Missing fields (nil pointers) are omitted and never
// fabricated as zero.
func ConvertScoreABBA(receipt ScoreABBAReceipt, opts ScoreABBAOptions) (Run, error) {
	source := opts.Source
	if source == "" {
		source = "scoreabba.json"
	}
	prefix := opts.BenchmarkPrefix
	if prefix == "" {
		prefix = "BenchmarkScoreABBA"
	}
	if !strings.HasPrefix(prefix, "Benchmark") || len(prefix) == len("Benchmark") || !token(prefix) {
		return Run{}, fmt.Errorf("benchfmt: invalid benchmark prefix %q", prefix)
	}

	verdict := receipt.Verdict
	if opts.Verdict != nil && opts.Verdict.Result != nil {
		verdict = opts.Verdict.Result
	}

	cfg := make(map[string]string)
	if opts.Package != "" {
		cfg["pkg"] = opts.Package
	}
	arch := firstNonEmpty(receipt.Arch, verdictArch(verdict))
	if arch != "" {
		cfg["arch"] = arch
	}
	gpu := firstNonEmpty(receipt.DeviceName, nvmlDeviceName(receipt.NVML), receipt.NVMLDevice, verdictDevice(opts.Verdict))
	if gpu != "" {
		cfg["gpu"] = gpu
	}
	driver := firstNonEmpty(nvmlDriver(receipt.NVML), receipt.NVMLDriver, verdictDriver(opts.Verdict))
	if driver != "" {
		cfg["driver"] = driver
	}

	baseProv := make(map[string]string)
	if receipt.TorchVersion != "" {
		baseProv["torch_version"] = receipt.TorchVersion
	}
	if receipt.NVRTCVersion != "" {
		baseProv["nvrtc_version"] = receipt.NVRTCVersion
	}
	if receipt.GPULockHeld != "" {
		baseProv["gpu_lock_held"] = receipt.GPULockHeld
	}
	if bin := firstNonEmpty(receipt.ScorerBinarySHA256, verdictScorerBin(opts.Verdict)); bin != "" {
		baseProv["scorer_binary_sha256"] = bin
	}
	if verdict != nil {
		addVerdictProvenance(baseProv, verdict)
	}

	var samples []Sample
	slotNames := slices.Sorted(maps.Keys(receipt.Slots))
	if len(slotNames) > 0 {
		matchedSlot := false
		for _, slot := range slotNames {
			if opts.SlotFilter != "" && slot != opts.SlotFilter {
				continue
			}
			matchedSlot = true
			if !token(slot) {
				return Run{}, fmt.Errorf("benchfmt: invalid slot name %q", slot)
			}
			stats := receipt.Slots[slot]
			for _, st := range stats {
				if !token(st.ShapeName) {
					return Run{}, fmt.Errorf("benchfmt: invalid shape_name %q in slot %q", st.ShapeName, slot)
				}
				ops := st.Operations
				if ops == 0 {
					ops = 1
				}
				if ops < 0 {
					return Run{}, fmt.Errorf("benchfmt: negative operations %d for shape %q", ops, st.ShapeName)
				}
				baseNS, err := resolveDurationNS(st.MedANS, st.MedAUS)
				if err != nil {
					return Run{}, fmt.Errorf("benchfmt: %s/%s base timing: %w", slot, st.ShapeName, err)
				}
				candNS, err := resolveDurationNS(st.MedBNS, st.MedBUS)
				if err != nil {
					return Run{}, fmt.Errorf("benchfmt: %s/%s cand timing: %w", slot, st.ShapeName, err)
				}

				baseName := formatScoreABBAName(prefix, slot, st.ShapeName, "base")
				candName := formatScoreABBAName(prefix, slot, st.ShapeName, "cand")

				shapeProv := maps.Clone(baseProv)
				shapeProv["slot"] = slot
				shapeProv["shape"] = st.ShapeName
				if st.HeldOut != nil {
					shapeProv["held_out"] = strconv.FormatBool(*st.HeldOut)
				}
				if st.ParityPassed != nil {
					shapeProv["parity_passed"] = strconv.FormatBool(*st.ParityPassed)
				}

				baseKM := buildArmKernelMetrics(st.ATFLOPS, st.AGBPerS, st.APctRoofline, st.BaseMetrics, lookupKernelMetrics(opts.Resources, slot, st.ShapeName, "base"))
				candKM := buildArmKernelMetrics(st.BTFLOPS, st.BGBPerS, st.BPctRoofline, st.CandMetrics, lookupKernelMetrics(opts.Resources, slot, st.ShapeName, "cand"))

				var baseMeas []Measurement
				if baseNS != nil {
					baseMeas = append(baseMeas, DeviceNS(*baseNS, BasisPerOperation))
				}
				baseMeas = append(baseMeas, baseKM.Measurements()...)
				if len(baseMeas) == 0 {
					return Run{}, fmt.Errorf("benchfmt: %s/%s base arm has no measurements", slot, st.ShapeName)
				}

				var candMeas []Measurement
				if candNS != nil {
					candMeas = append(candMeas, DeviceNS(*candNS, BasisPerOperation))
				}
				candMeas = append(candMeas, candKM.Measurements()...)
				if st.MaxErr != nil {
					candMeas = append(candMeas, MaxErr(*st.MaxErr))
				}
				if st.SpeedupPct != nil {
					candMeas = append(candMeas, SpeedupPct(*st.SpeedupPct))
				}
				if len(candMeas) == 0 {
					return Run{}, fmt.Errorf("benchfmt: %s/%s cand arm has no measurements", slot, st.ShapeName)
				}

				baseSampleProv := maps.Clone(shapeProv)
				baseSampleProv["arm"] = "base"
				candSampleProv := maps.Clone(shapeProv)
				candSampleProv["arm"] = "cand"

				samples = append(samples,
					Sample{
						Name:         baseName,
						ID:           slot + "/" + st.ShapeName + "/base",
						Source:       source,
						Operations:   ops,
						Scope:        "isolated",
						Provenance:   baseSampleProv,
						Measurements: SortMeasurements(baseMeas),
					},
					Sample{
						Name:         candName,
						ID:           slot + "/" + st.ShapeName + "/cand",
						Source:       source,
						Operations:   ops,
						Scope:        "isolated",
						Provenance:   candSampleProv,
						Measurements: SortMeasurements(candMeas),
					},
				)
			}
		}
		if opts.SlotFilter != "" && !matchedSlot {
			return Run{}, fmt.Errorf("benchfmt: slot %q not found", opts.SlotFilter)
		}
	} else if verdict != nil {
		// Verdict-only receipt (no per-shape timing stats).
		ops := verdict.ValidBlocks
		if ops <= 0 {
			ops = 1
		}
		var meas []Measurement
		if verdict.MedianSpeedupPct != nil {
			meas = append(meas, SpeedupPct(*verdict.MedianSpeedupPct))
		} else if verdict.MeanSpeedupPct != nil {
			meas = append(meas, SpeedupPct(*verdict.MeanSpeedupPct))
		}
		if km := lookupKernelMetrics(opts.Resources, opts.SlotFilter, "", "cand"); !km.IsEmpty() {
			meas = append(meas, km.Measurements()...)
		}
		if len(meas) == 0 {
			return Run{}, fmt.Errorf("benchfmt: verdict receipt has no numeric measurements")
		}
		name := prefix
		if opts.SlotFilter != "" {
			if !token(opts.SlotFilter) {
				return Run{}, fmt.Errorf("benchfmt: invalid slot filter %q", opts.SlotFilter)
			}
			name += "/slot=" + opts.SlotFilter
		}
		if verdict.Verdict != "" && token(verdict.Verdict) {
			name += "/verdict=" + verdict.Verdict
		}
		name += "/arm=cand"

		prov := maps.Clone(baseProv)
		prov["arm"] = "cand"
		samples = append(samples, Sample{
			Name:         name,
			ID:           "verdict/cand",
			Source:       source,
			Operations:   ops,
			Scope:        "isolated",
			Provenance:   prov,
			Measurements: SortMeasurements(meas),
		})
	}

	if len(samples) == 0 {
		return Run{}, fmt.Errorf("benchfmt: scoreabba receipt produced no samples")
	}
	return Run{
		Version: 1,
		Config:  cfg,
		Samples: samples,
	}, nil
}

func formatScoreABBAName(prefix, slot, shape, arm string) string {
	var b strings.Builder
	b.WriteString(prefix)
	if slot != "" && slot != "default" {
		b.WriteString("/slot=")
		b.WriteString(slot)
	}
	b.WriteString("/shape=")
	b.WriteString(shape)
	b.WriteString("/arm=")
	b.WriteString(arm)
	return b.String()
}

func resolveDurationNS(ns, us *float64) (*float64, error) {
	if ns != nil {
		v := *ns
		if math.IsNaN(v) || math.IsInf(v, 0) || v <= 0 {
			return nil, fmt.Errorf("invalid duration %v ns", v)
		}
		return Float64(v), nil
	}
	if us != nil {
		v := *us
		if math.IsNaN(v) || math.IsInf(v, 0) || v <= 0 {
			return nil, fmt.Errorf("invalid duration %v us", v)
		}
		converted := v * 1000
		if v >= 1e-3 && v < 1e9 {
			converted = math.Round(v*1e6) / 1e3
		}
		return Float64(converted), nil
	}
	return nil, nil
}

func buildArmKernelMetrics(tflops, gbPerS, pctRoofline *float64, inline *KernelMetrics, joined KernelMetrics) KernelMetrics {
	var km KernelMetrics
	km.TFLOPS = cloneFloatPtr(tflops)
	km.GBPerSec = cloneFloatPtr(gbPerS)
	km.PctRoofline = cloneFloatPtr(pctRoofline)
	if inline != nil {
		km = km.Merge(*inline)
	}
	if !joined.IsEmpty() {
		km = km.Merge(joined)
	}
	return km
}

func lookupKernelMetrics(res map[string]KernelMetrics, slot, shape, arm string) KernelMetrics {
	if len(res) == 0 {
		return KernelMetrics{}
	}
	var out KernelMetrics
	var keys []string
	if slot != "" && shape != "" {
		keys = append(keys, slot+"/"+shape+":"+arm, slot+"/"+shape)
	}
	if shape != "" {
		keys = append(keys, shape+":"+arm, shape)
	}
	if slot != "" {
		keys = append(keys, slot+":"+arm, slot)
	}
	keys = append(keys, arm)
	for _, k := range keys {
		if km, ok := res[k]; ok {
			out = out.Merge(km)
		}
	}
	return out
}

func addVerdictProvenance(prov map[string]string, v *ScoreABBAVerdictResult) {
	if v.Verdict != "" {
		prov["verdict"] = v.Verdict
	}
	if v.Outcome != "" {
		prov["outcome"] = v.Outcome
	}
	if v.ParityPassed != nil {
		prov["verdict_parity_passed"] = strconv.FormatBool(*v.ParityPassed)
	}
	if v.HeldOutPassed != nil {
		prov["held_out_passed"] = strconv.FormatBool(*v.HeldOutPassed)
	}
	if v.ValidBlocks > 0 {
		prov["valid_blocks"] = strconv.FormatInt(v.ValidBlocks, 10)
	}
	if v.RejectedBlocks > 0 {
		prov["rejected_blocks"] = strconv.FormatInt(v.RejectedBlocks, 10)
	}
	if v.ThrottledSamples > 0 {
		prov["throttled_samples"] = strconv.FormatInt(v.ThrottledSamples, 10)
	}
	if v.TStat != nil && !math.IsNaN(*v.TStat) && !math.IsInf(*v.TStat, 0) {
		prov["t_stat"] = strconv.FormatFloat(*v.TStat, 'g', -1, 64)
	}
	if v.ScorerDigest != "" {
		prov["scorer_digest"] = v.ScorerDigest
	}
	if v.ProbeDigest != "" {
		prov["probe_digest"] = v.ProbeDigest
	}
	if v.ReferenceDigest != "" {
		prov["reference_digest"] = v.ReferenceDigest
	}
}

func decodeSingleJSON(r io.Reader, dst any, limit int64) error {
	input := &io.LimitedReader{R: r, N: limit + 1}
	d := json.NewDecoder(input)
	err := d.Decode(dst)
	if input.N == 0 {
		return fmt.Errorf("input exceeds %d bytes", limit)
	}
	if err != nil {
		return err
	}
	var extra any
	err = d.Decode(&extra)
	if input.N == 0 {
		return fmt.Errorf("input exceeds %d bytes", limit)
	}
	if err != io.EOF {
		if err == nil {
			err = fmt.Errorf("trailing JSON document")
		}
		return err
	}
	return nil
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if strings.TrimSpace(v) != "" {
			return v
		}
	}
	return ""
}

func verdictArch(v *ScoreABBAVerdictResult) string {
	if v == nil {
		return ""
	}
	return v.DeviceArch
}

func nvmlDeviceName(n *ScoreABBANVML) string {
	if n == nil {
		return ""
	}
	return n.DeviceName
}

func nvmlDriver(n *ScoreABBANVML) string {
	if n == nil {
		return ""
	}
	return n.DriverVersion
}

func verdictDevice(v *ScoreABBAVerdictReceipt) string {
	if v == nil {
		return ""
	}
	return v.NVMLDevice
}

func verdictDriver(v *ScoreABBAVerdictReceipt) string {
	if v == nil {
		return ""
	}
	return v.NVMLDriver
}

func verdictScorerBin(v *ScoreABBAVerdictReceipt) string {
	if v == nil {
		return ""
	}
	return v.ScorerBinarySHA256
}
