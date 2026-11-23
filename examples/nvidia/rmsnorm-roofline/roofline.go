package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/nn/attn"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsmodel"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

const (
	// EvidenceMeasured marks numbers read directly from hardware counters or
	// CUDA device events.
	EvidenceMeasured = "MEASURED"
	// EvidenceDerived marks ratios, rates, and floors derived algebraically
	// from measured inputs and analytical traffic/roofline models.
	EvidenceDerived = "DERIVED"
	// EvidenceGenerated marks report structure and labels emitted by this tool.
	EvidenceGenerated = "GENERATED"
)

var ncuDurationUnitNS = map[string]float64{
	"ns":      1,
	"nsecond": 1,
	"us":      1e3,
	"usecond": 1e3,
	"ms":      1e6,
	"msecond": 1e6,
	"s":       1e9,
	"second":  1e9,
}

var ncuByteUnitScale = map[string]float64{
	"":      1,
	"B":     1,
	"byte":  1,
	"bytes": 1,
	"Kbyte": 1e3,
	"Mbyte": 1e6,
	"Gbyte": 1e9,
	"KiB":   1024,
	"MiB":   1024 * 1024,
	"GiB":   1024 * 1024 * 1024,
}

// NCULaunchSummary records the parsed duration and DRAM byte accounting for one
// launch row from an ncu --csv --page raw export.
type NCULaunchSummary struct {
	ID              string   `json:"id"`
	Kernel          string   `json:"kernel"`
	Grid            string   `json:"grid,omitempty"`
	Block           string   `json:"block,omitempty"`
	DurationNs      float64  `json:"duration_ns"`
	Bytes           float64  `json:"bytes"`
	BytesSource     string   `json:"bytes_source"`
	SMThroughputPct *float64 `json:"sm_throughput_pct,omitempty"`
	WarpsActivePct  *float64 `json:"warps_active_pct,omitempty"`
	InstExecuted    *float64 `json:"inst_executed,omitempty"`
}

// NCUArmMeasurement holds the aggregated Nsight Compute raw-CSV measurement
// for one benchmark arm (unfused-cuda, fused-cuda, or pytorch).
type NCUArmMeasurement struct {
	ArmName           string             `json:"arm_name"`
	Evidence          string             `json:"evidence"`
	DeviceName        string             `json:"device_name,omitempty"`
	Iterations        int                `json:"iterations"`
	LaunchCount       int                `json:"launch_count"`
	TotalDurationNs   float64            `json:"total_duration_ns"`
	DurationNsPerIter float64            `json:"duration_ns_per_iter"`
	TotalBytes        float64            `json:"total_bytes"`
	BytesPerIter      float64            `json:"bytes_per_iter"`
	BytesSource       string             `json:"bytes_source"`
	SMThroughputPct   *float64           `json:"sm_throughput_pct,omitempty"`
	WarpsActivePct    *float64           `json:"warps_active_pct,omitempty"`
	Launches          []NCULaunchSummary `json:"launches"`
}

// ParseNCUArmFile opens path and parses it via [ParseNCUArm].
func ParseNCUArmFile(path, armName string, kernelFilters []string, iters int) (*NCUArmMeasurement, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open %s ncu csv %q: %w", armName, path, err)
	}
	defer func() { _ = f.Close() }()
	return ParseNCUArm(f, armName, kernelFilters, iters)
}

// ParseNCUArm parses an ncu --csv --page raw stream via [telemetry.ReadRaw] and
// extracts per-launch duration and off-chip memory bytes.
//
// It fails loudly on ==ERROR== / ERR_NVGPUCTRPERM lines, empty tables, zero or
// missing durations, or missing/zero DRAM and L2-miss byte counters so a failed
// or permission-denied profile is never silently reported as 0 GB/s.
//
// For coherent unified-memory SoC chips such as GB10 (GB20B / sm_121a) that
// lack dedicated dram__* counters, it falls back automatically to
// lts__t_sectors_srcunit_tex_lookup_miss.sum * 32 and records that provenance
// in BytesSource.
func ParseNCUArm(r io.Reader, armName string, kernelFilters []string, iters int) (*NCUArmMeasurement, error) {
	if strings.TrimSpace(armName) == "" {
		return nil, errors.New("rmsnorm-roofline: arm name is required")
	}
	if iters <= 0 {
		return nil, fmt.Errorf("rmsnorm-roofline: %s: iterations %d must be positive", armName, iters)
	}
	tbl, err := telemetry.ReadRaw(r, telemetry.MaxNCUBytes)
	if err != nil {
		return nil, fmt.Errorf("rmsnorm-roofline: %s: %w", armName, err)
	}
	if len(tbl.Launches) == 0 {
		return nil, fmt.Errorf("rmsnorm-roofline: %s: ncu raw csv contains 0 launches", armName)
	}

	var selected []*telemetry.RawLaunch
	for i := range tbl.Launches {
		l := &tbl.Launches[i]
		if matchesAnyFilter(l.Kernel, kernelFilters) {
			selected = append(selected, l)
		}
	}
	if len(selected) == 0 {
		return nil, fmt.Errorf("rmsnorm-roofline: %s: no launches matched filters %q (had %d launches)", armName, kernelFilters, len(tbl.Launches))
	}

	arm := &NCUArmMeasurement{
		ArmName:    armName,
		Evidence:   EvidenceMeasured,
		Iterations: iters,
		Launches:   make([]NCULaunchSummary, 0, len(selected)),
	}
	devCol := tbl.Column("device__attribute_display_name")
	sourcesSeen := make(map[string]bool)
	var weightedSM, weightedWarps, weightDurSM, weightDurWarps float64

	for _, l := range selected {
		if arm.DeviceName == "" && devCol >= 0 {
			arm.DeviceName = strings.TrimSpace(l.Raw[devCol])
		}
		durNs, err := extractDurationNs(tbl, l)
		if err != nil {
			return nil, fmt.Errorf("rmsnorm-roofline: %s: launch %s (%s): %w", armName, l.ID, l.Kernel, err)
		}
		memBytes, bytesSrc, err := extractMemoryBytes(tbl, l)
		if err != nil {
			return nil, fmt.Errorf("rmsnorm-roofline: %s: launch %s (%s): %w", armName, l.ID, l.Kernel, err)
		}

		ls := NCULaunchSummary{
			ID:          l.ID,
			Kernel:      l.Kernel,
			Grid:        l.Grid,
			Block:       l.Block,
			DurationNs:  durNs,
			Bytes:       memBytes,
			BytesSource: bytesSrc,
		}
		if v, u, err := tbl.Value(l, "sm__throughput.avg.pct_of_peak_sustained_elapsed"); err == nil && (u == "%" || u == "") && v >= 0 && v <= 100 {
			vv := v
			ls.SMThroughputPct = &vv
			weightedSM += vv * durNs
			weightDurSM += durNs
		}
		if v, u, err := tbl.Value(l, "sm__warps_active.avg.pct_of_peak_sustained_active"); err == nil && (u == "%" || u == "") && v >= 0 && v <= 100 {
			vv := v
			ls.WarpsActivePct = &vv
			weightedWarps += vv * durNs
			weightDurWarps += durNs
		}
		if v, _, err := tbl.Value(l, "sm__inst_executed.sum"); err == nil && v >= 0 {
			vv := v
			ls.InstExecuted = &vv
		}

		arm.Launches = append(arm.Launches, ls)
		arm.TotalDurationNs += durNs
		arm.TotalBytes += memBytes
		sourcesSeen[bytesSrc] = true
	}

	if arm.TotalDurationNs <= 0 || math.IsNaN(arm.TotalDurationNs) || math.IsInf(arm.TotalDurationNs, 0) {
		return nil, fmt.Errorf("rmsnorm-roofline: %s: non-positive total duration %v", armName, arm.TotalDurationNs)
	}
	if arm.TotalBytes <= 0 || math.IsNaN(arm.TotalBytes) || math.IsInf(arm.TotalBytes, 0) {
		return nil, fmt.Errorf("rmsnorm-roofline: %s: non-positive total bytes %v", armName, arm.TotalBytes)
	}

	arm.LaunchCount = len(arm.Launches)
	arm.DurationNsPerIter = arm.TotalDurationNs / float64(iters)
	arm.BytesPerIter = arm.TotalBytes / float64(iters)

	sources := make([]string, 0, len(sourcesSeen))
	for s := range sourcesSeen {
		sources = append(sources, s)
	}
	sort.Strings(sources)
	arm.BytesSource = strings.Join(sources, ",")

	if weightDurSM > 0 {
		v := weightedSM / weightDurSM
		arm.SMThroughputPct = &v
	}
	if weightDurWarps > 0 {
		v := weightedWarps / weightDurWarps
		arm.WarpsActivePct = &v
	}
	return arm, nil
}

func matchesAnyFilter(kernel string, filters []string) bool {
	if len(filters) == 0 {
		return true
	}
	for _, f := range filters {
		f = strings.TrimSpace(f)
		if f != "" && strings.Contains(kernel, f) {
			return true
		}
	}
	return false
}

func extractDurationNs(tbl *telemetry.RawTable, l *telemetry.RawLaunch) (float64, error) {
	v, unit, err := tbl.Value(l, "gpu__time_duration.sum")
	if err != nil {
		return 0, fmt.Errorf("missing or invalid gpu__time_duration.sum: %w", err)
	}
	scale, ok := ncuDurationUnitNS[strings.TrimSpace(unit)]
	if !ok {
		return 0, fmt.Errorf("unsupported gpu__time_duration.sum unit %q", unit)
	}
	ns := v * scale
	if !(ns > 0) || math.IsNaN(ns) || math.IsInf(ns, 0) {
		return 0, fmt.Errorf("gpu__time_duration.sum=%v %s must be finite and positive", v, unit)
	}
	return ns, nil
}

func extractMemoryBytes(tbl *telemetry.RawTable, l *telemetry.RawLaunch) (float64, string, error) {
	// 1. Discrete GPU direct dram__bytes.sum when present and > 0.
	if v, unit, err := tbl.Value(l, "dram__bytes.sum"); err == nil {
		if scale, ok := ncuByteUnitScale[strings.TrimSpace(unit)]; ok {
			b := v * scale
			if b > 0 && !math.IsNaN(b) && !math.IsInf(b, 0) {
				return b, "dram__bytes.sum", nil
			}
		}
	}

	// 2. Discrete GPU dram__bytes_read.sum + dram__bytes_write.sum.
	rd, rdUnit, errRd := tbl.Value(l, "dram__bytes_read.sum")
	wr, wrUnit, errWr := tbl.Value(l, "dram__bytes_write.sum")
	if errRd == nil || errWr == nil {
		var total float64
		valid := true
		if errRd == nil {
			scale, ok := ncuByteUnitScale[strings.TrimSpace(rdUnit)]
			if !ok || rd < 0 {
				valid = false
			} else {
				total += rd * scale
			}
		}
		if errWr == nil {
			scale, ok := ncuByteUnitScale[strings.TrimSpace(wrUnit)]
			if !ok || wr < 0 {
				valid = false
			} else {
				total += wr * scale
			}
		}
		if valid && total > 0 && !math.IsNaN(total) && !math.IsInf(total, 0) {
			return total, "dram__bytes_read.sum+dram__bytes_write.sum", nil
		}
	}

	// 3. Coherent SoC (GB10 / GB20B / sm_121a): 32-byte L2 TEX lookup miss sectors.
	if sectors, unit, err := tbl.Value(l, "lts__t_sectors_srcunit_tex_lookup_miss.sum"); err == nil {
		u := strings.TrimSpace(unit)
		if (u == "" || u == "sector" || u == "sectors") && sectors > 0 {
			b := sectors * 32.0
			if !math.IsNaN(b) && !math.IsInf(b, 0) {
				return b, "lts__t_sectors_srcunit_tex_lookup_miss.sum*32", nil
			}
		}
	}

	// 4. Coherent SoC read + write L2 lookup miss sectors.
	rdS, rdSU, errRdS := tbl.Value(l, "lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum")
	wrS, wrSU, errWrS := tbl.Value(l, "lts__t_sectors_srcunit_tex_op_write_lookup_miss.sum")
	if errRdS == nil || errWrS == nil {
		var sectors float64
		valid := true
		if errRdS == nil {
			u := strings.TrimSpace(rdSU)
			if (u != "" && u != "sector" && u != "sectors") || rdS < 0 {
				valid = false
			} else {
				sectors += rdS
			}
		}
		if errWrS == nil {
			u := strings.TrimSpace(wrSU)
			if (u != "" && u != "sector" && u != "sectors") || wrS < 0 {
				valid = false
			} else {
				sectors += wrS
			}
		}
		if valid && sectors > 0 {
			b := sectors * 32.0
			if !math.IsNaN(b) && !math.IsInf(b, 0) {
				return b, "lts__t_sectors_srcunit_tex_op_rw_lookup_miss.sum*32", nil
			}
		}
	}

	return 0, "", errors.New("missing or non-positive DRAM/L2-miss byte counters (checked dram__bytes.sum, dram__bytes_read/write.sum, lts__t_sectors_srcunit_tex_lookup_miss.sum)")
}

// CompareConfig configures a multi-arm roofline comparison.
type CompareConfig struct {
	Shape             attn.ResidualRMSNormShape
	BF16Out           bool
	Arch              string
	Residency         obsmodel.Residency
	CustomCeilingGBps float64 // Optional explicit override; 0 uses obsmodel lookup.
}

// ArmRooflineReport joins one arm's Nsight Compute measurement with the
// theoretical minimum traffic model and hardware roofline ceiling.
type ArmRooflineReport struct {
	Arm                   string                `json:"arm"`
	LaunchCount           int                   `json:"launch_count"`
	BytesSource           string                `json:"bytes_source"`
	DurationNs            float64               `json:"duration_ns"`
	MeasuredBytes         float64               `json:"measured_bytes"`
	TheoreticalMinBytes   int64                 `json:"theoretical_min_bytes"`
	TheoreticalMinNs      float64               `json:"theoretical_min_ns"`
	FLOPs                 int64                 `json:"flops"`
	AchievedGBps          float64               `json:"achieved_gbps"`
	EffectiveGBps         float64               `json:"effective_gbps"`
	ArithmeticIntensity   float64               `json:"arithmetic_intensity"`
	CeilingPct            float64               `json:"ceiling_pct"`
	TrafficAmplification  float64               `json:"traffic_amplification"`
	HeadroomToCeilingX    float64               `json:"headroom_to_ceiling_x"`
	HeadroomToMinTrafficX float64               `json:"headroom_to_min_traffic_x"`
	Classification        string                `json:"classification"`
	LimitingAxis          obsmodel.LimitingAxis `json:"limiting_axis"`
	CeilingProvenance     obsmodel.Provenance   `json:"ceiling_provenance"`
	SMThroughputPct       *float64              `json:"sm_throughput_pct,omitempty"`
	WarpsActivePct        *float64              `json:"warps_active_pct,omitempty"`
	Evidence              map[string]string     `json:"evidence"`
}

// RooflineComparison is the complete 2- or 3-arm roofline report comparing
// unfused-cuda, fused-cuda, and optional pytorch (F.rms_norm).
type RooflineComparison struct {
	EvidenceLegend              map[string]string            `json:"evidence_legend"`
	Shape                       attn.ResidualRMSNormShape    `json:"shape"`
	BF16Out                     bool                         `json:"bf16_out"`
	Ceiling                     obsmodel.Ceiling             `json:"ceiling"`
	Traffic                     attn.TrafficModel            `json:"traffic"`
	AnalyticalRoofline          attn.ResidualRMSNormRoofline `json:"analytical_roofline"`
	Arms                        []ArmRooflineReport          `json:"arms"`
	FusedVsUnfusedSpeedup       float64                      `json:"fused_vs_unfused_speedup"`
	FusedVsUnfusedTrafficRatio  float64                      `json:"fused_vs_unfused_traffic_ratio"`
	FusedVsUnfusedBytesSavedPct float64                      `json:"fused_vs_unfused_bytes_saved_pct"`
	FusedFasterThanUnfused      bool                         `json:"fused_faster_than_unfused"`
	FusedVsPyTorchSpeedup       *float64                     `json:"fused_vs_pytorch_speedup,omitempty"`
	FusedVsPyTorchTrafficRatio  *float64                     `json:"fused_vs_pytorch_traffic_ratio,omitempty"`
	FusedFasterThanPyTorch      *bool                        `json:"fused_faster_than_pytorch,omitempty"`
}

func resolveCeiling(arch string, residency obsmodel.Residency, customGBps float64) (obsmodel.Ceiling, error) {
	if residency == "" {
		residency = obsmodel.DeviceResident
	}
	if customGBps < 0 || math.IsNaN(customGBps) || math.IsInf(customGBps, 0) {
		return obsmodel.Ceiling{}, fmt.Errorf("rmsnorm-roofline: invalid custom ceiling %v GB/s", customGBps)
	}
	if customGBps > 0 {
		c := obsmodel.Ceiling{
			Architecture:      arch,
			Residency:         residency,
			PeakTFLOPS:        40.0,
			PeakMemoryGBps:    customGBps,
			ComputeProvenance: obsmodel.Unverified,
			MemoryProvenance:  obsmodel.Unverified,
		}
		if err := obsmodel.ValidateCeiling(c); err != nil {
			return obsmodel.Ceiling{}, err
		}
		return c, nil
	}
	c, err := obsmodel.LookupCeiling(arch, residency)
	if err != nil {
		devC, devErr := obsmodel.LookupDeviceCeiling(arch, residency)
		if devErr != nil {
			return obsmodel.Ceiling{}, fmt.Errorf("rmsnorm-roofline: resolve ceiling for %q (%s): %w", arch, residency, err)
		}
		c = devC
	}
	return c, nil
}

// CompareRoofline joins measured Nsight Compute arms against the analytical
// [attn.TrafficModel] and [obsmodel.Ceiling]. unfused and fused are required;
// pytorch is optional.
func CompareRoofline(cfg CompareConfig, unfused, fused, pytorch *NCUArmMeasurement) (*RooflineComparison, error) {
	if unfused == nil || fused == nil {
		return nil, errors.New("rmsnorm-roofline: both unfused and fused measurements are required")
	}
	tm, err := attn.ResidualRMSNormTraffic(cfg.Shape, cfg.BF16Out)
	if err != nil {
		return nil, err
	}
	ceiling, err := resolveCeiling(cfg.Arch, cfg.Residency, cfg.CustomCeilingGBps)
	if err != nil {
		return nil, err
	}
	analytical, err := tm.RooflineWithCeiling(ceiling)
	if err != nil {
		return nil, err
	}
	model := obsmodel.NewModelWithCeiling(ceiling)

	buildArm := func(m *NCUArmMeasurement, theoBytes int64) (ArmRooflineReport, error) {
		if m.DurationNsPerIter <= 0 || math.IsNaN(m.DurationNsPerIter) || math.IsInf(m.DurationNsPerIter, 0) {
			return ArmRooflineReport{}, fmt.Errorf("rmsnorm-roofline: arm %q has invalid duration %v", m.ArmName, m.DurationNsPerIter)
		}
		if m.BytesPerIter <= 0 || math.IsNaN(m.BytesPerIter) || math.IsInf(m.BytesPerIter, 0) {
			return ArmRooflineReport{}, fmt.Errorf("rmsnorm-roofline: arm %q has invalid bytes %v", m.ArmName, m.BytesPerIter)
		}
		achievedGBps := m.BytesPerIter / m.DurationNsPerIter
		effectiveGBps := float64(theoBytes) / m.DurationNsPerIter
		intensity := float64(tm.FLOPs) / m.BytesPerIter
		ceilingPct := 100.0 * achievedGBps / ceiling.PeakMemoryGBps
		amp := m.BytesPerIter / float64(theoBytes)
		minNs := float64(theoBytes) / ceiling.PeakMemoryGBps
		pt := model.Evaluate(
			m.ArmName,
			uint64(tm.FLOPs),
			uint64(math.Round(m.BytesPerIter)),
			uint64(math.Round(m.DurationNsPerIter)),
		)
		return ArmRooflineReport{
			Arm:                   m.ArmName,
			LaunchCount:           m.LaunchCount,
			BytesSource:           m.BytesSource,
			DurationNs:            m.DurationNsPerIter,
			MeasuredBytes:         m.BytesPerIter,
			TheoreticalMinBytes:   theoBytes,
			TheoreticalMinNs:      minNs,
			FLOPs:                 tm.FLOPs,
			AchievedGBps:          achievedGBps,
			EffectiveGBps:         effectiveGBps,
			ArithmeticIntensity:   intensity,
			CeilingPct:            ceilingPct,
			TrafficAmplification:  amp,
			HeadroomToCeilingX:    ceiling.PeakMemoryGBps / achievedGBps,
			HeadroomToMinTrafficX: m.DurationNsPerIter / minNs,
			Classification:        pt.Classification,
			LimitingAxis:          pt.LimitingAxis,
			CeilingProvenance:     pt.CeilingProvenance,
			SMThroughputPct:       m.SMThroughputPct,
			WarpsActivePct:        m.WarpsActivePct,
			Evidence: map[string]string{
				"duration_ns":           EvidenceMeasured,
				"measured_bytes":        EvidenceMeasured,
				"achieved_gbps":         EvidenceDerived,
				"effective_gbps":        EvidenceDerived,
				"arithmetic_intensity":  EvidenceDerived,
				"ceiling_pct":           EvidenceDerived,
				"traffic_amplification": EvidenceDerived,
				"theoretical_min_bytes": EvidenceDerived,
				"report_classification": EvidenceGenerated,
			},
		}, nil
	}

	unfusedRep, err := buildArm(unfused, tm.UnfusedBytes)
	if err != nil {
		return nil, err
	}
	fusedRep, err := buildArm(fused, tm.FusedBytes)
	if err != nil {
		return nil, err
	}

	speedup := unfusedRep.DurationNs / fusedRep.DurationNs
	trafficRatio := fusedRep.MeasuredBytes / unfusedRep.MeasuredBytes
	comp := &RooflineComparison{
		EvidenceLegend: map[string]string{
			EvidenceMeasured:  "hardware counter or CUDA event measurement",
			EvidenceDerived:   "algebraic ratio against analytical traffic model and obsmodel ceiling",
			EvidenceGenerated: "summary table and verdict emitted by rmsnorm-roofline",
		},
		Shape:                       cfg.Shape,
		BF16Out:                     cfg.BF16Out,
		Ceiling:                     ceiling,
		Traffic:                     tm,
		AnalyticalRoofline:          analytical,
		Arms:                        []ArmRooflineReport{unfusedRep, fusedRep},
		FusedVsUnfusedSpeedup:       speedup,
		FusedVsUnfusedTrafficRatio:  trafficRatio,
		FusedVsUnfusedBytesSavedPct: 100.0 * (1.0 - trafficRatio),
		FusedFasterThanUnfused:      fusedRep.DurationNs < unfusedRep.DurationNs,
	}

	if pytorch != nil {
		// Compare PyTorch against the fused theoretical minimum traffic floor
		// (since PyTorch executes residual add + F.rms_norm as 2 eager kernels
		// unless compiled, its excess bytes show up clearly in TrafficAmplification).
		ptRep, err := buildArm(pytorch, tm.FusedBytes)
		if err != nil {
			return nil, err
		}
		comp.Arms = append(comp.Arms, ptRep)
		sp := ptRep.DurationNs / fusedRep.DurationNs
		tr := fusedRep.MeasuredBytes / ptRep.MeasuredBytes
		faster := fusedRep.DurationNs < ptRep.DurationNs
		comp.FusedVsPyTorchSpeedup = &sp
		comp.FusedVsPyTorchTrafficRatio = &tr
		comp.FusedFasterThanPyTorch = &faster
	}
	return comp, nil
}

// RenderMarkdown formats c as a concise GitHub-flavored Markdown roofline report
// with explicit MEASURED / DERIVED / GENERATED evidence tags.
func RenderMarkdown(c *RooflineComparison) string {
	var b strings.Builder
	dtype := "FP32"
	if c.BF16Out {
		dtype = "BF16"
	}
	fmt.Fprintf(&b, "# ResidualAdd+RMSNorm Roofline Comparison [%s]\n\n", EvidenceGenerated)
	fmt.Fprintf(&b, "- **Shape**: `[%d, %d]` (`eps=%g`, out=`%s`)\n", c.Shape.Rows, c.Shape.Hidden, c.Shape.Eps, dtype)
	fmt.Fprintf(&b, "- **Ceiling**: `%s` (`%s` residency) = **%.1f GB/s** (`provenance=%s`, knee=`%.1f FLOP/B`)\n",
		c.Ceiling.Architecture, c.Ceiling.Residency, c.Ceiling.PeakMemoryGBps, c.Ceiling.MemoryProvenance, c.AnalyticalRoofline.KneeIntensity)
	fmt.Fprintf(&b, "- **Analytical Min Traffic [%s]**: unfused=`%.2f MiB` (`%.1f us` floor), fused=`%.2f MiB` (`%.1f us` floor), compulsory savings=`%.1f%%` (theoretical `%.2fx`)\n\n",
		EvidenceDerived,
		float64(c.Traffic.UnfusedBytes)/(1024*1024), c.AnalyticalRoofline.UnfusedMinNs/1e3,
		float64(c.Traffic.FusedBytes)/(1024*1024), c.AnalyticalRoofline.FusedMinNs/1e3,
		c.Traffic.TrafficReductionPct, c.Traffic.TheoreticalSpeedup)

	b.WriteString("| Arm | Launches | Duration (us) [MEASURED] | Bytes (MiB) [MEASURED] | Bytes Source | Achieved GB/s [DERIVED] | % Ceiling [DERIVED] | AI (FLOP/B) [DERIVED] | Traffic Amp vs Min [DERIVED] | Class [GENERATED] |\n")
	b.WriteString("| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |\n")
	for _, a := range c.Arms {
		fmt.Fprintf(&b, "| `%s` | %d | %.2f | %.2f | `%s` | %.2f | %.1f%% | %.4f | %.2fx | `%s` |\n",
			a.Arm, a.LaunchCount, a.DurationNs/1e3, a.MeasuredBytes/(1024*1024),
			a.BytesSource, a.AchievedGBps, a.CeilingPct, a.ArithmeticIntensity,
			a.TrafficAmplification, a.Classification)
	}

	fmt.Fprintf(&b, "\n## Verdicts [%s]\n\n", EvidenceDerived)
	fmt.Fprintf(&b, "- **Fused vs Unfused CUDA**: `%.3fx` speedup (`faster=%v`), measured DRAM bytes ratio `%.3fx` (`%.1f%%` bytes saved)\n",
		c.FusedVsUnfusedSpeedup, c.FusedFasterThanUnfused, c.FusedVsUnfusedTrafficRatio, c.FusedVsUnfusedBytesSavedPct)
	if c.FusedVsPyTorchSpeedup != nil && c.FusedVsPyTorchTrafficRatio != nil && c.FusedFasterThanPyTorch != nil {
		fmt.Fprintf(&b, "- **Fused CUDA vs PyTorch (`F.rms_norm`)**: `%.3fx` speedup (`faster=%v`), measured DRAM bytes ratio `%.3fx`\n",
			*c.FusedVsPyTorchSpeedup, *c.FusedFasterThanPyTorch, *c.FusedVsPyTorchTrafficRatio)
	}
	return b.String()
}

// RenderJSON encodes c as indented JSON with a trailing newline.
func RenderJSON(c *RooflineComparison) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetIndent("", "  ")
	if err := enc.Encode(c); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}
