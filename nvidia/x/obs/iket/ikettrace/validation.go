package ikettrace

import (
	"cmp"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
)

// ValidationSchemaVersion is the schema version emitted in iket_validation.json.
const ValidationSchemaVersion = "1.0.0"

// DefaultKnownDurationTargetsNs are the four canonical %clock64 busy-wait target
// durations (2 µs, 50 µs, 500 µs, 2 ms) spanning three orders of magnitude used
// to check that IKET %globaltimer spans agree with CUDA stream events and CUPTI
// (which share the same device %globaltimer).
var DefaultKnownDurationTargetsNs = []uint64{
	2_000,
	50_000,
	500_000,
	2_000_000,
}

// DefaultHostRateTargetsNs are the two canonical long-duration target spans
// (100 ms and 1 s) used to check the device %globaltimer clock rate against the
// independent host CLOCK_MONOTONIC clock via ABBA-bracketed launches.
var DefaultHostRateTargetsNs = []uint64{
	100_000_000,
	1_000_000_000,
}

// DefaultHostRateABBAPairs is the default number of ABBA pairs per target used
// when checking the %globaltimer rate against host CLOCK_MONOTONIC.
const DefaultHostRateABBAPairs = 5

// DefaultHostRateGateMaxRelDiff is the pre-fixed 0.2% (2,000 ppm) rate-bound
// gate threshold on |iket_to_host_ratio - 1.0| for [HostClockRateControl].
const DefaultHostRateGateMaxRelDiff = 0.002

// DefaultCrossSMRepeats is the canonical repeat count (1,000) for cross-SM
// %globaltimer release consistency validation.
const DefaultCrossSMRepeats = 1000

// DefaultValidationABBAPairs is the canonical pair count (20) for ABBA
// instrumentation overhead vs. A/A noise-floor comparisons.
const DefaultValidationABBAPairs = 20

// DeviceTimerResolution records the measured %globaltimer quantum on a specific
// GPU and driver version produced by [SummarizeDeviceTimerResolution].
type DeviceTimerResolution struct {
	GPUName            string `json:"gpu_name"`
	SMArch             string `json:"sm_arch"`
	DriverVersion      string `json:"driver_version"`
	CUDAVersion        string `json:"cuda_version,omitempty"`
	Samples            int    `json:"samples"`
	DistinctTimestamps int    `json:"distinct_timestamps"`
	MinNonZeroDeltaNs  uint64 `json:"min_non_zero_delta_ns"`
	GCDNonZeroDeltaNs  uint64 `json:"gcd_non_zero_delta_ns"`
	TickResolutionNs   uint64 `json:"tick_resolution_ns"`
}

// SummarizeDeviceTimerResolution measures the %globaltimer tick resolution from
// raw device timestamps via [SummarizeGlobalTimerDeltas] and records it with
// the GPU name, SM architecture, driver version, and CUDA version.
func SummarizeDeviceTimerResolution(gpuName, smArch, driverVersion, cudaVersion string, timestamps []uint64) (DeviceTimerResolution, error) {
	if gpuName == "" {
		return DeviceTimerResolution{}, errors.New("iket: empty gpu_name in SummarizeDeviceTimerResolution")
	}
	if smArch == "" {
		return DeviceTimerResolution{}, errors.New("iket: empty sm_arch in SummarizeDeviceTimerResolution")
	}
	if driverVersion == "" {
		return DeviceTimerResolution{}, errors.New("iket: empty driver_version in SummarizeDeviceTimerResolution")
	}
	minD, p50D, _, _, hist := SummarizeGlobalTimerDeltas(timestamps)
	if minD == 0 || len(hist) == 0 {
		return DeviceTimerResolution{}, errors.New("iket: insufficient non-zero timestamp deltas in SummarizeDeviceTimerResolution")
	}
	tick, gcd := resolveTickQuantumFromDeltas(minD, p50D, hist)
	seen := make(map[uint64]struct{}, len(timestamps))
	for _, ts := range timestamps {
		if ts > 0 {
			seen[ts] = struct{}{}
		}
	}
	return DeviceTimerResolution{
		GPUName:            gpuName,
		SMArch:             smArch,
		DriverVersion:      driverVersion,
		CUDAVersion:        cudaVersion,
		Samples:            len(timestamps),
		DistinctTimestamps: len(seen),
		MinNonZeroDeltaNs:  minD,
		GCDNonZeroDeltaNs:  gcd,
		TickResolutionNs:   tick,
	}, nil
}

func gcdUint64(a, b uint64) uint64 {
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

// resolveTickQuantumFromDeltas derives the hardware %globaltimer tick quantum
// from SummarizeGlobalTimerDeltas statistics. When short deltas (<= 16,384 ns)
// have a power-of-two GCD g and minD <= 4*g (e.g., 32 ns on GB10 or small
// multiples such as 64 ns and 96 ns), g is the hardware tick quantum. When
// minD > 4*g (for example on L4 where ticks are 1,024 ns with occasional
// 32 ns phase adjustments over long spans), it returns the power-of-two
// hardware tick matching p50D / minD.
func resolveTickQuantumFromDeltas(minD, p50D uint64, hist map[uint64]int) (tick, gcd uint64) {
	for d := range hist {
		if d <= 16384 {
			gcd = gcdUint64(gcd, d)
		}
	}
	if gcd == 0 {
		for d := range hist {
			gcd = gcdUint64(gcd, d)
		}
	}
	if isHardwareTickQuantum(gcd) && minD <= 4*gcd {
		return gcd, gcd
	}
	if isHardwareTickQuantum(minD) {
		return minD, gcd
	}
	if isHardwareTickQuantum(p50D) {
		return p50D, gcd
	}
	// Round minD to the nearest power-of-two hardware quantum if within 6.25% (e.g. 992 -> 1024).
	for q := uint64(32); q <= 4096; q <<= 1 {
		if validationAbsDiffU64(minD, q)*16 <= q {
			return q, gcd
		}
	}
	if gcd > 0 {
		return gcd, gcd
	}
	return minD, minD
}

// MeasureTraceTimerResolution extracts all non-zero device timestamps recorded
// in tr (across warp lifetimes, ranges, internal events, and markers), sorts
// them chronologically, and computes their %globaltimer tick resolution via
// [SummarizeGlobalTimerDeltas].
func MeasureTraceTimerResolution(tr *Trace) (tickNs uint64, distinct int, err error) {
	if tr == nil {
		return 0, 0, errors.New("iket: nil trace")
	}
	var ts []uint64
	for _, l := range tr.orderedAllLaunches() {
		for _, wl := range l.WarpLifetimes {
			if wl.StartTs > 0 {
				ts = append(ts, wl.StartTs)
			}
			if wl.EndTs > 0 {
				ts = append(ts, wl.EndTs)
			}
		}
		for _, r := range l.Ranges {
			if r.StartTs > 0 {
				ts = append(ts, r.StartTs)
			}
			if r.EndTs > 0 {
				ts = append(ts, r.EndTs)
			}
			for _, ie := range r.InternalEvents {
				if ie.Timestamp > 0 {
					ts = append(ts, ie.Timestamp)
				}
			}
		}
		for _, m := range l.Markers {
			if m.Timestamp > 0 {
				ts = append(ts, m.Timestamp)
			}
		}
	}
	slices.Sort(ts)
	ts = slices.Compact(ts)
	minD, p50D, _, _, hist := SummarizeGlobalTimerDeltas(ts)
	if minD == 0 || len(hist) == 0 {
		return 0, 0, errors.New("iket: insufficient non-zero timestamp deltas in trace")
	}
	tick, _ := resolveTickQuantumFromDeltas(minD, p50D, hist)
	return tick, len(ts), nil
}

func isHardwareTickQuantum(q uint64) bool {
	return q >= 1 && q <= 4096 && (q&(q-1)) == 0
}

// ResolveTimerResolutionNs resolves and records the %globaltimer tick
// resolution on tr. If tr.TimerResolutionNs is unset (0) and tr contains at
// least 8 distinct timestamps whose [SummarizeGlobalTimerDeltas] quantum is a
// power-of-two hardware tick in [1, 4096] ns (such as 32 ns on GB10/Hopper/Blackwell
// or 1024 ns on L4/Ada), ResolveTimerResolutionNs updates tr.TimerResolutionNs
// to the measured quantum and returns it.
func (it *Trace) ResolveTimerResolutionNs() uint64 {
	if it == nil {
		return 0
	}
	if it.TimerResolutionNs == 0 && it.XLib != nil && it.XLib.TimerResolutionNs > 0 {
		it.TimerResolutionNs = it.XLib.TimerResolutionNs
	}
	if it.TimerResolutionNs > 0 {
		return it.TimerResolutionNs
	}
	if tickNs, distinct, err := MeasureTraceTimerResolution(it); err == nil && distinct >= 8 && isHardwareTickQuantum(tickNs) {
		it.TimerResolutionNs = tickNs
		return it.TimerResolutionNs
	}
	return it.TimerResolutionNs
}

// ExtractTraceMakespanNs returns the full in-kernel span of tr from the earliest
// warp or range start timestamp to the latest warp or range end timestamp.
// It returns an error if tr is nil, has no events, or has a zero/constant span.
func ExtractTraceMakespanNs(tr *Trace) (uint64, error) {
	if tr == nil {
		return 0, errors.New("iket: nil trace")
	}
	var minStart, maxEnd uint64
	haveBounds := false
	includeSpan := func(start, end uint64) error {
		if end < start {
			return fmt.Errorf("%w: end %d < start %d", ErrInvertedStageSpan, end, start)
		}
		if start == 0 && end == 0 {
			return nil
		}
		if !haveBounds {
			minStart = start
			maxEnd = end
			haveBounds = true
			return nil
		}
		if start < minStart {
			minStart = start
		}
		if end > maxEnd {
			maxEnd = end
		}
		return nil
	}
	for _, l := range tr.orderedAllLaunches() {
		for _, wl := range l.WarpLifetimes {
			if err := includeSpan(wl.StartTs, wl.EndTs); err != nil {
				return 0, err
			}
		}
		for _, r := range l.Ranges {
			if err := includeSpan(r.StartTs, r.EndTs); err != nil {
				return 0, err
			}
		}
	}
	if !haveBounds {
		return 0, ErrNoEvents
	}
	if maxEnd <= minStart {
		return 0, fmt.Errorf("iket: zero or constant trace makespan (start=%d end=%d)", minStart, maxEnd)
	}
	return maxEnd - minStart, nil
}

// KnownDurationToleranceNs computes the tick-derived maximum permitted
// absolute agreement error between an IKET in-kernel %globaltimer span and the
// launch-overhead-adjusted hardware reference clock (CUPTI kernel activity):
//
//	toleranceNs = min(1.5*tickResolutionNs + baselineSpreadNs, 0.40*targetDurationNs)
//
// where 1.5*tickResolutionNs bounds single-launch endpoint tick quantization,
// baselineSpreadNs is the measured warm 0-cycle CUPTI baseline interquartile
// spread (p75 - p25, clamped to <= tickResolutionNs/8 so toleranceNs <=
// 1.625*tickResolutionNs), and 0.40*targetDurationNs caps the tolerance on
// coarse-tick devices at the 2 µs point (e.g. L4 where tickResolutionNs is
// 1,024 ns) so that:
//   - Mutant A (IKETDurationNs scaled by 1.5x) always exceeds toleranceNs and
//     fails ValidateKnownDurationControl.
//   - Mutant B (IKETDurationNs offset by +3*tickResolutionNs) always exceeds
//     toleranceNs even when endpoint quantization is -1*tickResolutionNs in the
//     opposite direction, and fails ValidateKnownDurationControl.
func KnownDurationToleranceNs(tickResolutionNs, targetDurationNs, baselineSpreadNs uint64) uint64 {
	if tickResolutionNs == 0 {
		tickResolutionNs = DefaultGlobalTimerToleranceNs
	}
	maxSpread := max(tickResolutionNs/8, 1)
	if baselineSpreadNs == 0 {
		baselineSpreadNs = maxSpread
	}
	if baselineSpreadNs > maxSpread {
		baselineSpreadNs = maxSpread
	}
	tol := tickResolutionNs + tickResolutionNs/2 + baselineSpreadNs
	if targetDurationNs > 0 {
		maxTargetTol := uint64(math.Round(float64(targetDurationNs) * 0.40))
		if maxTargetTol > 0 && tol > maxTargetTol {
			tol = maxTargetTol
		}
	}
	return tol
}

// KnownDurationTrial records one individual trial out of the 5 spin-kernel
// trials executed at a target duration before selecting the median trial by
// |iket - adjusted_cupti|.
type KnownDurationTrial struct {
	Trial                    int    `json:"trial"`
	IKETDurationNs           uint64 `json:"iket_duration_ns"`
	CUDAEventDurationNs      uint64 `json:"cuda_event_ns"`
	AdjustedEventNs          uint64 `json:"adjusted_event_ns"`
	CUPTIDurationNs          uint64 `json:"cupti_duration_ns"`
	AdjustedCUPTINs          uint64 `json:"adjusted_cupti_ns"`
	IKETVsAdjustedCUPTIAbsNs uint64 `json:"iket_vs_adjusted_cupti_abs_ns"`
}

// KnownDurationControl records one known-duration %clock64 spin-kernel
// comparison across IKET (%globaltimer first warp start to last warp end),
// CUDA stream events (cuEventElapsedTime, both raw and launch-overhead-adjusted),
// and CUPTI kernel activity timestamps (both raw and launch-overhead-adjusted),
// plus differential agreement relative to the shortest (2 µs) spin control.
// Note that CUPTI and CUDA stream events read the same device timer as IKET, so
// this control checks event placement rather than independent clock rate; see
// [HostClockRateControl] for the independent host CLOCK_MONOTONIC rate check.
type KnownDurationControl struct {
	TargetDurationNs           uint64               `json:"target_duration_ns"`
	SpinCycles                 uint64               `json:"spin_cycles"`
	SelectionMethod            string               `json:"selection_method,omitempty"`
	SelectedTrial              int                  `json:"selected_trial,omitempty"`
	Trials                     []KnownDurationTrial `json:"trials,omitempty"`
	IKETDurationNs             uint64               `json:"iket_duration_ns"`
	CUDAEventDurationNs        uint64               `json:"cuda_event_ns"`
	ZeroCycleBaselineEventNs   uint64               `json:"zero_cycle_baseline_event_ns"`
	AdjustedEventNs            uint64               `json:"adjusted_event_ns"`
	CUPTIDurationNs            uint64               `json:"cupti_duration_ns"`
	ZeroCycleBaselineCUPTINs   uint64               `json:"zero_cycle_baseline_cupti_ns"`
	CUPTIBaselineSpreadNs      uint64               `json:"cupti_baseline_spread_ns"`
	AdjustedCUPTINs            uint64               `json:"adjusted_cupti_ns"`
	TickResolutionNs           uint64               `json:"tick_resolution_ns"`
	ToleranceNs                uint64               `json:"tolerance_ns"`
	ToleranceFormula           string               `json:"tolerance_formula"`
	IKETVsCUDAEventAbsNs       uint64               `json:"iket_vs_cuda_event_abs_ns"`
	IKETVsCUDAEventRelDiff     float64              `json:"iket_vs_cuda_event_rel_diff"`
	IKETVsAdjustedEventAbsNs   uint64               `json:"iket_vs_adjusted_event_abs_ns"`
	IKETVsAdjustedEventRelDiff float64              `json:"iket_vs_adjusted_event_rel_diff"`
	IKETVsCUPTIAbsNs           uint64               `json:"iket_vs_cupti_abs_ns"`
	IKETVsCUPTIRelDiff         float64              `json:"iket_vs_cupti_rel_diff"`
	IKETVsAdjustedCUPTIAbsNs   uint64               `json:"iket_vs_adjusted_cupti_abs_ns"`
	IKETVsAdjustedCUPTIRelDiff float64              `json:"iket_vs_adjusted_cupti_rel_diff"`
	DifferentialIKETNs         uint64               `json:"differential_iket_ns,omitempty"`
	DifferentialEventNs        uint64               `json:"differential_event_ns,omitempty"`
	DifferentialCUPTINs        uint64               `json:"differential_cupti_ns,omitempty"`
	DifferentialEventAbsNs     uint64               `json:"differential_event_abs_ns,omitempty"`
	DifferentialCUPTIAbsNs     uint64               `json:"differential_cupti_abs_ns,omitempty"`
	Passed                     bool                 `json:"passed"`
}

func validationAbsDiffU64(a, b uint64) uint64 {
	if a >= b {
		return a - b
	}
	return b - a
}

// BuildKnownDurationControl constructs and validates a [KnownDurationControl]
// from measured IKET, raw CUDA-event, and raw CUPTI durations, subtracting
// zero-cycle launch overhead baselines (zeroCycleEventNs and zeroCycleCUPTINs)
// to form AdjustedEventNs and AdjustedCUPTINs.
func BuildKnownDurationControl(
	targetDurationNs, spinCycles, iketDurationNs,
	cudaEventDurationNs, zeroCycleEventNs,
	cuptiDurationNs, zeroCycleCUPTINs,
	tickResolutionNs, cuptiBaselineSpreadNs uint64,
) (KnownDurationControl, error) {
	tol := KnownDurationToleranceNs(tickResolutionNs, targetDurationNs, cuptiBaselineSpreadNs)

	adjEv := cudaEventDurationNs
	if cudaEventDurationNs > zeroCycleEventNs {
		adjEv = cudaEventDurationNs - zeroCycleEventNs
	} else if cudaEventDurationNs > 0 {
		adjEv = 1
	}

	adjCupti := cuptiDurationNs
	if cuptiDurationNs > zeroCycleCUPTINs {
		adjCupti = cuptiDurationNs - zeroCycleCUPTINs
	} else if cuptiDurationNs > 0 {
		adjCupti = 1
	}

	evAbs := validationAbsDiffU64(iketDurationNs, cudaEventDurationNs)
	adjEvAbs := validationAbsDiffU64(iketDurationNs, adjEv)
	cuptiAbs := validationAbsDiffU64(iketDurationNs, cuptiDurationNs)
	adjCuptiAbs := validationAbsDiffU64(iketDurationNs, adjCupti)

	var evRel, adjEvRel, cuptiRel, adjCuptiRel float64
	if cudaEventDurationNs > 0 {
		evRel = float64(evAbs) / float64(cudaEventDurationNs)
	}
	if adjEv > 0 {
		adjEvRel = float64(adjEvAbs) / float64(adjEv)
	}
	if cuptiDurationNs > 0 {
		cuptiRel = float64(cuptiAbs) / float64(cuptiDurationNs)
	}
	if adjCupti > 0 {
		adjCuptiRel = float64(adjCuptiAbs) / float64(adjCupti)
	}

	ctrl := KnownDurationControl{
		TargetDurationNs:           targetDurationNs,
		SpinCycles:                 spinCycles,
		IKETDurationNs:             iketDurationNs,
		CUDAEventDurationNs:        cudaEventDurationNs,
		ZeroCycleBaselineEventNs:   zeroCycleEventNs,
		AdjustedEventNs:            adjEv,
		CUPTIDurationNs:            cuptiDurationNs,
		ZeroCycleBaselineCUPTINs:   zeroCycleCUPTINs,
		CUPTIBaselineSpreadNs:      cuptiBaselineSpreadNs,
		AdjustedCUPTINs:            adjCupti,
		TickResolutionNs:           tickResolutionNs,
		ToleranceNs:                tol,
		ToleranceFormula:           "min(1.5*tick_resolution_ns + cupti_baseline_spread_ns, 0.40 * target_duration_ns)",
		IKETVsCUDAEventAbsNs:       evAbs,
		IKETVsCUDAEventRelDiff:     evRel,
		IKETVsAdjustedEventAbsNs:   adjEvAbs,
		IKETVsAdjustedEventRelDiff: adjEvRel,
		IKETVsCUPTIAbsNs:           cuptiAbs,
		IKETVsCUPTIRelDiff:         cuptiRel,
		IKETVsAdjustedCUPTIAbsNs:   adjCuptiAbs,
		IKETVsAdjustedCUPTIRelDiff: adjCuptiRel,
	}
	if err := ValidateKnownDurationControl(ctrl); err != nil {
		return ctrl, err
	}
	ctrl.Passed = true
	return ctrl, nil
}

// ValidateKnownDurationControl verifies that c has non-zero durations, scales
// plausibly with TargetDurationNs, and agrees with launch-overhead-adjusted
// CUPTI hardware kernel activity durations within c.ToleranceNs (and CUDA
// stream event durations within stream-event jitter allowance).
func ValidateKnownDurationControl(c KnownDurationControl) error {
	if c.TargetDurationNs == 0 {
		return errors.New("iket: known-duration control has zero target_duration_ns")
	}
	if c.IKETDurationNs == 0 {
		return fmt.Errorf("iket: known-duration control (%d ns): iket_duration_ns is zero (constant or unrecorded timestamp)", c.TargetDurationNs)
	}
	if c.CUDAEventDurationNs == 0 {
		return fmt.Errorf("iket: known-duration control (%d ns): cuda_event_ns is zero", c.TargetDurationNs)
	}
	if c.CUPTIDurationNs == 0 {
		return fmt.Errorf("iket: known-duration control (%d ns): cupti_duration_ns is zero", c.TargetDurationNs)
	}
	if c.ToleranceNs == 0 {
		return fmt.Errorf("iket: known-duration control (%d ns): tolerance_ns is zero", c.TargetDurationNs)
	}
	adjCupti := c.AdjustedCUPTINs
	if adjCupti == 0 {
		adjCupti = c.CUPTIDurationNs
	}
	cuptiDiff := validationAbsDiffU64(c.IKETDurationNs, adjCupti)
	if cuptiDiff > c.ToleranceNs {
		return fmt.Errorf("iket: known-duration control (%d ns): |iket (%d ns) - adjusted_cupti (%d ns)| = %d ns exceeds tolerance %d ns",
			c.TargetDurationNs, c.IKETDurationNs, adjCupti, cuptiDiff, c.ToleranceNs)
	}
	minPlausible := c.TargetDurationNs / 2
	maxPlausible := c.TargetDurationNs + max(c.ToleranceNs, c.TargetDurationNs*2/5)
	if c.IKETDurationNs < minPlausible || c.IKETDurationNs > maxPlausible {
		return fmt.Errorf("iket: known-duration control (%d ns): iket_duration_ns=%d outside plausible target window [%d, %d]",
			c.TargetDurationNs, c.IKETDurationNs, minPlausible, maxPlausible)
	}
	adjEv := c.AdjustedEventNs
	if adjEv == 0 {
		adjEv = c.CUDAEventDurationNs
	}
	evDiff := validationAbsDiffU64(c.IKETDurationNs, adjEv)
	evTol := max(c.ToleranceNs, 4*c.TickResolutionNs+20_000+c.TargetDurationNs/20)
	if evDiff > evTol {
		return fmt.Errorf("iket: known-duration control (%d ns): |iket (%d ns) - adjusted_event (%d ns)| = %d ns exceeds stream-event tolerance %d ns",
			c.TargetDurationNs, c.IKETDurationNs, adjEv, evDiff, evTol)
	}
	return nil
}

// VerifyKnownDurationMutants verifies that every control in controls fails
// [ValidateKnownDurationControl] under both:
//   - Mutant A: IKETDurationNs scaled by 1.5x (c.IKETDurationNs * 3 / 2)
//   - Mutant B: IKETDurationNs offset by +3 * c.TickResolutionNs
func VerifyKnownDurationMutants(controls []KnownDurationControl) (scaleRejection, offsetRejection string, err error) {
	if len(controls) == 0 {
		return "", "", errors.New("iket: VerifyKnownDurationMutants requires non-empty controls")
	}
	for _, c := range controls {
		tick := c.TickResolutionNs
		if tick == 0 {
			tick = DefaultGlobalTimerToleranceNs
		}
		mutScale := c
		mutScale.IKETDurationNs = (c.IKETDurationNs * 3) / 2
		sErr := ValidateKnownDurationControl(mutScale)
		if sErr == nil {
			return "", "", fmt.Errorf("iket: mutant A (1.5x scale) at target %d ns passed ValidateKnownDurationControl (iket=%d->%d tol=%d)",
				c.TargetDurationNs, c.IKETDurationNs, mutScale.IKETDurationNs, c.ToleranceNs)
		}
		if scaleRejection == "" {
			scaleRejection = sErr.Error()
		}

		mutOffset := c
		mutOffset.IKETDurationNs = c.IKETDurationNs + 3*tick
		oErr := ValidateKnownDurationControl(mutOffset)
		if oErr == nil {
			return "", "", fmt.Errorf("iket: mutant B (+3 ticks = +%d ns) at target %d ns passed ValidateKnownDurationControl (iket=%d->%d tol=%d)",
				3*tick, c.TargetDurationNs, c.IKETDurationNs, mutOffset.IKETDurationNs, c.ToleranceNs)
		}
		if offsetRejection == "" {
			offsetRejection = oErr.Error()
		}
	}
	return scaleRejection, offsetRejection, nil
}

// PopulateAndValidateKnownDurations populates the differential fields
// (relative to the shortest spin control, canceling fixed launch/event overhead)
// on controls and validates monotonic scaling, overhead-adjusted agreement, and
// differential agreement across all controls.
func PopulateAndValidateKnownDurations(controls []KnownDurationControl) error {
	if len(controls) < 4 {
		return fmt.Errorf("iket: ValidateKnownDurations requires at least 4 duration controls, got %d", len(controls))
	}
	slices.SortFunc(controls, func(a, b KnownDurationControl) int {
		return cmp.Compare(a.TargetDurationNs, b.TargetDurationNs)
	})
	base := controls[0]
	for i := range controls {
		if i > 0 {
			c := &controls[i]
			if c.IKETDurationNs >= base.IKETDurationNs {
				c.DifferentialIKETNs = c.IKETDurationNs - base.IKETDurationNs
			}
			if c.CUDAEventDurationNs >= base.CUDAEventDurationNs {
				c.DifferentialEventNs = c.CUDAEventDurationNs - base.CUDAEventDurationNs
			}
			if c.CUPTIDurationNs >= base.CUPTIDurationNs {
				c.DifferentialCUPTINs = c.CUPTIDurationNs - base.CUPTIDurationNs
			}
			c.DifferentialEventAbsNs = validationAbsDiffU64(c.DifferentialIKETNs, c.DifferentialEventNs)
			c.DifferentialCUPTIAbsNs = validationAbsDiffU64(c.DifferentialIKETNs, c.DifferentialCUPTINs)
		}
	}
	return ValidateKnownDurations(controls)
}

// ValidateKnownDurations checks a suite of known-duration controls (requiring
// at least 4 durations spanning 2 µs–2 ms, monotonic scaling, overhead-adjusted
// clock agreement, and differential agreement relative to the 2 µs control).
func ValidateKnownDurations(controls []KnownDurationControl) error {
	if len(controls) < 4 {
		return fmt.Errorf("iket: ValidateKnownDurations requires at least 4 duration controls, got %d", len(controls))
	}
	sorted := slices.Clone(controls)
	slices.SortFunc(sorted, func(a, b KnownDurationControl) int {
		return cmp.Compare(a.TargetDurationNs, b.TargetDurationNs)
	})
	if sorted[0].TargetDurationNs > 2_000 || sorted[len(sorted)-1].TargetDurationNs < 2_000_000 {
		return fmt.Errorf("iket: known-duration controls must span at least [2000 ns, 2000000 ns], got [%d ns, %d ns]",
			sorted[0].TargetDurationNs, sorted[len(sorted)-1].TargetDurationNs)
	}
	base := sorted[0]
	for i, c := range sorted {
		if err := ValidateKnownDurationControl(c); err != nil {
			return err
		}
		if i > 0 {
			prev := sorted[i-1]
			if c.TargetDurationNs <= prev.TargetDurationNs {
				return fmt.Errorf("iket: duplicate target_duration_ns %d", c.TargetDurationNs)
			}
			if c.IKETDurationNs <= prev.IKETDurationNs {
				return fmt.Errorf("iket: non-monotonic iket_duration_ns: %d ns at target %d ns <= %d ns at target %d ns",
					c.IKETDurationNs, c.TargetDurationNs, prev.IKETDurationNs, prev.TargetDurationNs)
			}
			diffIKET := c.IKETDurationNs - base.IKETDurationNs
			if c.CUPTIDurationNs >= base.CUPTIDurationNs {
				diffCupti := c.CUPTIDurationNs - base.CUPTIDurationNs
				if d := validationAbsDiffU64(diffIKET, diffCupti); d > c.ToleranceNs+base.ToleranceNs {
					return fmt.Errorf("iket: differential CUPTI agreement at %d ns: |delta_iket (%d ns) - delta_cupti (%d ns)| = %d ns exceeds %d ns",
						c.TargetDurationNs, diffIKET, diffCupti, d, c.ToleranceNs+base.ToleranceNs)
				}
			}
			if c.CUDAEventDurationNs >= base.CUDAEventDurationNs {
				diffEv := c.CUDAEventDurationNs - base.CUDAEventDurationNs
				evDiffTol := max(c.ToleranceNs+base.ToleranceNs, 4*c.TickResolutionNs+25_000+c.TargetDurationNs/20)
				if d := validationAbsDiffU64(diffIKET, diffEv); d > evDiffTol {
					return fmt.Errorf("iket: differential CUDA-event agreement at %d ns: |delta_iket (%d ns) - delta_event (%d ns)| = %d ns exceeds %d ns",
						c.TargetDurationNs, diffIKET, diffEv, d, evDiffTol)
				}
			}
		}
	}
	return nil
}

// HostRateABBABlock records one ABBA trial block (A1: short baseline spin,
// B1: long spin, B2: long spin, A2: short baseline spin) bracketed by host
// CLOCK_MONOTONIC timestamps and timed on the device by both IKET and CUPTI.
type HostRateABBABlock struct {
	PairIndex              int     `json:"pair_index"`
	BaselineHost1Ns        uint64  `json:"baseline_host_1_ns"` // A1 host
	BaselineIKET1Ns        uint64  `json:"baseline_iket_1_ns"` // A1 iket
	A1SyncCostNs           uint64  `json:"a1_sync_cost_ns"`
	LongHost1Ns            uint64  `json:"long_host_1_ns"`  // B1 host
	LongIKET1Ns            uint64  `json:"long_iket_1_ns"`  // B1 iket
	LongCUPTI1Ns           uint64  `json:"long_cupti_1_ns"` // B1 cupti
	B1NetHostNs            uint64  `json:"b1_net_host_ns"`
	B1Ratio                float64 `json:"b1_ratio"`
	LongHost2Ns            uint64  `json:"long_host_2_ns"`  // B2 host
	LongIKET2Ns            uint64  `json:"long_iket_2_ns"`  // B2 iket
	LongCUPTI2Ns           uint64  `json:"long_cupti_2_ns"` // B2 cupti
	B2NetHostNs            uint64  `json:"b2_net_host_ns"`
	B2Ratio                float64 `json:"b2_ratio"`
	BaselineHost2Ns        uint64  `json:"baseline_host_2_ns"` // A2 host
	BaselineIKET2Ns        uint64  `json:"baseline_iket_2_ns"` // A2 iket
	A2SyncCostNs           uint64  `json:"a2_sync_cost_ns"`
	HostSyncCostNs         uint64  `json:"host_sync_cost_ns"`
	NetHostMeanNs          uint64  `json:"net_host_mean_ns"`
	IKETMeanNs             uint64  `json:"iket_mean_ns"`
	CUPTIMeanNs            uint64  `json:"cupti_mean_ns"`
	IKETToHostRatio        float64 `json:"iket_to_host_ratio"`
	HostBracketResidualPPM float64 `json:"host_bracket_residual_ppm"`
}

// HostClockRateControl checks the device %globaltimer clock rate against the
// independent host CLOCK_MONOTONIC clock over a long known-duration kernel
// (100 ms or 1 s) using ABBA-bracketed launches with the host-side launch and
// synchronization cost measured and subtracted.
type HostClockRateControl struct {
	TargetDurationNs         uint64              `json:"target_duration_ns"`
	SpinCycles               uint64              `json:"spin_cycles"`
	ABBAPairs                int                 `json:"abba_pairs"`
	Blocks                   []HostRateABBABlock `json:"blocks,omitempty"`
	IKETDurationNs           uint64              `json:"iket_duration_ns"`
	CUPTIDurationNs          uint64              `json:"cupti_duration_ns"`
	ZeroCycleBaselineCUPTINs uint64              `json:"zero_cycle_baseline_cupti_ns"`
	AdjustedCUPTINs          uint64              `json:"adjusted_cupti_ns"`
	IKETVsAdjustedCUPTIAbsNs uint64              `json:"iket_vs_adjusted_cupti_abs_ns"`
	CUPTIToleranceNs         uint64              `json:"cupti_tolerance_ns"`
	HostRawDurationNs        uint64              `json:"host_raw_duration_ns"`
	HostSyncCostNs           uint64              `json:"host_sync_cost_ns"`
	HostSyncSpreadNs         uint64              `json:"host_sync_spread_ns"`
	NetHostDurationNs        uint64              `json:"net_host_duration_ns"`
	TickResolutionNs         uint64              `json:"tick_resolution_ns"`
	IKETToHostRatio          float64             `json:"iket_to_host_ratio"`
	MinPairRatio             float64             `json:"min_pair_ratio"`
	MaxPairRatio             float64             `json:"max_pair_ratio"`
	PairRatioMinMaxSpread    float64             `json:"pair_ratio_min_max_spread"`
	PairRatioMAD             float64             `json:"pair_ratio_mad"`
	HostBracketResidualPPM   float64             `json:"host_bracket_residual_ppm"`
	RateDiffPPM              float64             `json:"rate_diff_ppm"`
	RatioUncertainty         float64             `json:"ratio_uncertainty"`
	RatioUncertaintyPPM      float64             `json:"ratio_uncertainty_ppm"`
	GateThresholdRatio       float64             `json:"gate_threshold_ratio"`
	ToleranceRatio           float64             `json:"tolerance_ratio"`
	GateNote                 string              `json:"gate_note"`
	Passed                   bool                `json:"passed"`
}

// BuildHostClockRateControl constructs and validates a [HostClockRateControl]
// from ABBA-bracketed long spin-kernel launches against host CLOCK_MONOTONIC.
func BuildHostClockRateControl(
	targetDurationNs, spinCycles uint64,
	blocks []HostRateABBABlock,
	zeroCycleCUPTINs, tickResolutionNs, cuptiBaselineSpreadNs uint64,
) (HostClockRateControl, error) {
	if len(blocks) == 0 {
		return HostClockRateControl{}, errors.New("iket: BuildHostClockRateControl requires at least 1 ABBA block")
	}
	if tickResolutionNs == 0 {
		tickResolutionNs = DefaultGlobalTimerToleranceNs
	}
	populated := make([]HostRateABBABlock, len(blocks))
	syncCosts := make([]uint64, len(blocks))
	for i, b := range blocks {
		var sync1, sync2 uint64
		if b.BaselineHost1Ns > b.BaselineIKET1Ns {
			sync1 = b.BaselineHost1Ns - b.BaselineIKET1Ns
		}
		if b.BaselineHost2Ns > b.BaselineIKET2Ns {
			sync2 = b.BaselineHost2Ns - b.BaselineIKET2Ns
		}
		syncCost := (sync1 + sync2) / 2
		b1Net := b.LongHost1Ns
		if b.LongHost1Ns > syncCost {
			b1Net = b.LongHost1Ns - syncCost
		}
		b2Net := b.LongHost2Ns
		if b.LongHost2Ns > syncCost {
			b2Net = b.LongHost2Ns - syncCost
		}
		var b1Ratio, b2Ratio float64
		if b1Net > 0 {
			b1Ratio = float64(b.LongIKET1Ns) / float64(b1Net)
		}
		if b2Net > 0 {
			b2Ratio = float64(b.LongIKET2Ns) / float64(b2Net)
		}
		longHostMean := (b.LongHost1Ns + b.LongHost2Ns) / 2
		netHost := longHostMean
		if longHostMean > syncCost {
			netHost = longHostMean - syncCost
		}
		iketMean := (b.LongIKET1Ns + b.LongIKET2Ns) / 2
		cuptiMean := (b.LongCUPTI1Ns + b.LongCUPTI2Ns) / 2
		if cuptiMean == 0 {
			cuptiMean = iketMean + zeroCycleCUPTINs
		}
		var ratio float64
		if netHost > 0 {
			ratio = float64(iketMean) / float64(netHost)
		}
		b.PairIndex = i
		b.A1SyncCostNs = sync1
		b.A2SyncCostNs = sync2
		b.B1NetHostNs = b1Net
		b.B1Ratio = b1Ratio
		b.B2NetHostNs = b2Net
		b.B2Ratio = b2Ratio
		b.HostSyncCostNs = syncCost
		b.NetHostMeanNs = netHost
		b.IKETMeanNs = iketMean
		b.CUPTIMeanNs = cuptiMean
		b.IKETToHostRatio = ratio
		b.HostBracketResidualPPM = (ratio - 1.0) * 1e6
		populated[i] = b
		syncCosts[i] = syncCost
	}

	sortedByRatio := slices.Clone(populated)
	slices.SortFunc(sortedByRatio, func(a, b HostRateABBABlock) int {
		return cmp.Compare(a.IKETToHostRatio, b.IKETToHostRatio)
	})
	med := sortedByRatio[len(sortedByRatio)/2]
	minPairRatio := sortedByRatio[0].IKETToHostRatio
	maxPairRatio := sortedByRatio[len(sortedByRatio)-1].IKETToHostRatio
	minMaxSpread := maxPairRatio - minPairRatio

	absDevs := make([]float64, len(sortedByRatio))
	for i, b := range sortedByRatio {
		absDevs[i] = math.Abs(b.IKETToHostRatio - med.IKETToHostRatio)
	}
	slices.Sort(absDevs)
	madRatio := absDevs[len(absDevs)/2]

	slices.Sort(syncCosts)
	var syncSpread uint64
	if len(syncCosts) >= 2 {
		syncSpread = syncCosts[len(syncCosts)-1] - syncCosts[0]
	}

	adjCupti := med.CUPTIMeanNs
	if med.CUPTIMeanNs > zeroCycleCUPTINs {
		adjCupti = med.CUPTIMeanNs - zeroCycleCUPTINs
	}
	// Over 100 ms - 1 s kernels, hardware CTA retirement / inter-warp completion skew
	// at kernel exit can shift CUPTI kernel end relative to a 64-cycle spin by up to
	// ~20 ppm of targetDurationNs, while a 1.5x device-timer rate error shifts both by
	// 500,000 ppm.
	cuptiTol := max(KnownDurationToleranceNs(tickResolutionNs, targetDurationNs, cuptiBaselineSpreadNs), 2*tickResolutionNs+2_000+targetDurationNs/50_000)
	cuptiAbs := validationAbsDiffU64(med.IKETMeanNs, adjCupti)

	ratio := med.IKETToHostRatio
	if ratio == 0 && med.NetHostMeanNs > 0 {
		ratio = float64(med.IKETMeanNs) / float64(med.NetHostMeanNs)
	}
	residualPPM := (ratio - 1.0) * 1e6
	tolRatio := DefaultHostRateGateMaxRelDiff
	gateNote := fmt.Sprintf(
		"the GPU timer rate agrees with the host clock within %.4f%% (gate 0.2%%); this check bounds the rate, it does not measure ppm-level drift. ppm-level drift is lane 48's >=2 s fit.",
		math.Abs(ratio-1.0)*100,
	)

	ctrl := HostClockRateControl{
		TargetDurationNs:         targetDurationNs,
		SpinCycles:               spinCycles,
		ABBAPairs:                len(populated),
		Blocks:                   populated,
		IKETDurationNs:           med.IKETMeanNs,
		CUPTIDurationNs:          med.CUPTIMeanNs,
		ZeroCycleBaselineCUPTINs: zeroCycleCUPTINs,
		AdjustedCUPTINs:          adjCupti,
		IKETVsAdjustedCUPTIAbsNs: cuptiAbs,
		CUPTIToleranceNs:         cuptiTol,
		HostRawDurationNs:        (med.LongHost1Ns + med.LongHost2Ns) / 2,
		HostSyncCostNs:           med.HostSyncCostNs,
		HostSyncSpreadNs:         syncSpread,
		NetHostDurationNs:        med.NetHostMeanNs,
		TickResolutionNs:         tickResolutionNs,
		IKETToHostRatio:          ratio,
		MinPairRatio:             minPairRatio,
		MaxPairRatio:             maxPairRatio,
		PairRatioMinMaxSpread:    minMaxSpread,
		PairRatioMAD:             madRatio,
		HostBracketResidualPPM:   residualPPM,
		RateDiffPPM:              residualPPM,
		RatioUncertainty:         minMaxSpread,
		RatioUncertaintyPPM:      minMaxSpread * 1e6,
		GateThresholdRatio:       tolRatio,
		ToleranceRatio:           tolRatio,
		GateNote:                 gateNote,
	}
	if err := ValidateHostClockRateControl(ctrl); err != nil {
		return ctrl, err
	}
	ctrl.Passed = true
	return ctrl, nil
}

// ValidateHostClockRateControl verifies that c's device %globaltimer duration
// agrees in rate with the independent host CLOCK_MONOTONIC duration within
// c.ToleranceRatio (defaulting to the pre-fixed 0.2% gate
// [DefaultHostRateGateMaxRelDiff]) and agrees with same-timer CUPTI within
// c.CUPTIToleranceNs.
func ValidateHostClockRateControl(c HostClockRateControl) error {
	if c.TargetDurationNs == 0 || c.IKETDurationNs == 0 || c.NetHostDurationNs == 0 {
		return fmt.Errorf("iket: host clock rate control (%d ns) has zero duration (iket=%d net_host=%d)",
			c.TargetDurationNs, c.IKETDurationNs, c.NetHostDurationNs)
	}
	if c.CUPTIToleranceNs > 0 && c.AdjustedCUPTINs > 0 {
		diff := validationAbsDiffU64(c.IKETDurationNs, c.AdjustedCUPTINs)
		if diff > c.CUPTIToleranceNs {
			return fmt.Errorf("iket: host clock rate control (%d ns): |iket (%d ns) - adjusted_cupti (%d ns)| = %d ns exceeds same-timer tolerance %d ns",
				c.TargetDurationNs, c.IKETDurationNs, c.AdjustedCUPTINs, diff, c.CUPTIToleranceNs)
		}
	}
	ratio := float64(c.IKETDurationNs) / float64(c.NetHostDurationNs)
	tol := c.ToleranceRatio
	if tol <= 0 {
		tol = DefaultHostRateGateMaxRelDiff
	}
	if math.Abs(ratio-1.0) > tol {
		return fmt.Errorf("iket: host clock rate control (%d ns): |iket/host ratio (%.6f, host-bracket residual %+.1f ppm) - 1.0| = %.6f (%.4f%%) exceeds pre-fixed gate %.6f (%.2f%% / ±%.1f ppm, pair min-max spread %.1f ppm)",
			c.TargetDurationNs, ratio, (ratio-1.0)*1e6, math.Abs(ratio-1.0), math.Abs(ratio-1.0)*100, tol, tol*100, tol*1e6, c.RatioUncertaintyPPM)
	}
	return nil
}

// VerifySharedDeviceTimerRateMutant scales the device timer timestamps that
// BOTH IKET and CUPTI observe by 1.5x (simulating %globaltimer running 1.5x
// fast while host CLOCK_MONOTONIC is unaffected) and verifies that:
//  1. The same-timer CUPTI check still passes (because both IKET and CUPTI
//     share %globaltimer and scale together).
//  2. ValidateHostClockRateControl fails against the independent host clock.
func VerifySharedDeviceTimerRateMutant(controls []HostClockRateControl) (sameTimerCUPTIPassed bool, hostRejection string, err error) {
	if len(controls) == 0 {
		return false, "", errors.New("iket: VerifySharedDeviceTimerRateMutant requires non-empty controls")
	}
	for _, c := range controls {
		// Scale all device-timer readings (IKET and CUPTI) by 1.5x while keeping
		// host CLOCK_MONOTONIC readings unchanged. Apply the same 1.5x scale to
		// both endpoints so |1.5*iket - 1.5*adjusted_cupti| stays within
		// CUPTIToleranceNs (exact when iket == adjusted_cupti, or scaled from the
		// same device timer).
		scaledIKET := (c.IKETDurationNs * 3) / 2
		scaledZeroCUPTI := (c.ZeroCycleBaselineCUPTINs * 3) / 2
		scaledAdjCUPTI := scaledIKET
		if c.AdjustedCUPTINs >= c.IKETDurationNs {
			d := c.AdjustedCUPTINs - c.IKETDurationNs
			if (d*3)/2 <= c.CUPTIToleranceNs {
				scaledAdjCUPTI = scaledIKET + (d*3)/2
			}
		} else {
			d := c.IKETDurationNs - c.AdjustedCUPTINs
			if (d*3)/2 <= c.CUPTIToleranceNs && scaledIKET > (d*3)/2 {
				scaledAdjCUPTI = scaledIKET - (d*3)/2
			}
		}
		scaledCUPTI := scaledAdjCUPTI + scaledZeroCUPTI

		// 1. Verify same-timer CUPTI check still passes when %globaltimer runs 1.5x fast:
		sameTimerCtrl := KnownDurationControl{
			TargetDurationNs:         (c.TargetDurationNs * 3) / 2,
			SpinCycles:               c.SpinCycles,
			IKETDurationNs:           scaledIKET,
			CUDAEventDurationNs:      scaledCUPTI,
			ZeroCycleBaselineEventNs: scaledZeroCUPTI,
			AdjustedEventNs:          scaledAdjCUPTI,
			CUPTIDurationNs:          scaledCUPTI,
			ZeroCycleBaselineCUPTINs: scaledZeroCUPTI,
			AdjustedCUPTINs:          scaledAdjCUPTI,
			TickResolutionNs:         c.TickResolutionNs,
			ToleranceNs:              c.CUPTIToleranceNs,
		}
		if cuptiErr := ValidateKnownDurationControl(sameTimerCtrl); cuptiErr != nil {
			return false, "", fmt.Errorf("iket: shared-timer 1.5x mutant unexpectedly failed same-timer CUPTI check at %d ns: %w", c.TargetDurationNs, cuptiErr)
		}

		// 2. Verify independent host CLOCK_MONOTONIC rate check rejects the 1.5x device timer mutant:
		mutHost := c
		mutHost.IKETDurationNs = scaledIKET
		mutHost.CUPTIDurationNs = scaledCUPTI
		mutHost.ZeroCycleBaselineCUPTINs = scaledZeroCUPTI
		mutHost.AdjustedCUPTINs = scaledAdjCUPTI
		if mutHost.NetHostDurationNs > 0 {
			mutHost.IKETToHostRatio = float64(mutHost.IKETDurationNs) / float64(mutHost.NetHostDurationNs)
			mutHost.HostBracketResidualPPM = (mutHost.IKETToHostRatio - 1.0) * 1e6
			mutHost.RateDiffPPM = mutHost.HostBracketResidualPPM
		}
		hErr := ValidateHostClockRateControl(mutHost)
		if hErr == nil {
			return true, "", fmt.Errorf("iket: shared-timer 1.5x mutant passed ValidateHostClockRateControl at %d ns (iket=%d net_host=%d ratio=%.4f)",
				c.TargetDurationNs, mutHost.IKETDurationNs, mutHost.NetHostDurationNs, mutHost.IKETToHostRatio)
		}
		if hostRejection == "" {
			hostRejection = hErr.Error()
		}
	}
	return true, hostRejection, nil
}

// CrossSMSampleEntry records one CTA's SM ID, raw %globaltimer reading, offset
// from the earliest CTA in the same release, and phase modulo tick_resolution_ns.
type CrossSMSampleEntry struct {
	CTA              int    `json:"cta"`
	SMID             uint32 `json:"sm_id"`
	RawGlobaltimerNs uint64 `json:"raw_globaltimer_ns"`
	OffsetFromMinNs  uint64 `json:"offset_from_min_ns"`
	PhaseModTickNs   uint64 `json:"phase_mod_tick_ns"`
	PhaseMod32Ns     uint64 `json:"phase_mod_32_ns"`
}

// CrossSMConsistencyReport summarizes cross-SM %globaltimer spread across
// repeated simultaneous global-flag releases of 1 CTA per SM.
type CrossSMConsistencyReport struct {
	Repeats                int                  `json:"repeats"`
	SMCount                int                  `json:"sm_count"`
	DistinctSMsObserved    int                  `json:"distinct_sms_observed"`
	TickResolutionNs       uint64               `json:"tick_resolution_ns"`
	GCDCrossSMDeltaNs      uint64               `json:"gcd_cross_sm_delta_ns"`
	DistinctPhasesModTick  int                  `json:"distinct_phases_mod_tick"`
	MinSpreadNs            uint64               `json:"min_spread_ns"`
	P50SpreadNs            uint64               `json:"p50_spread_ns"`
	P99SpreadNs            uint64               `json:"p99_spread_ns"`
	MaxSpreadNs            uint64               `json:"max_spread_ns"`
	MeanSpreadNs           float64              `json:"mean_spread_ns"`
	SampleRelease          []CrossSMSampleEntry `json:"sample_release,omitempty"`
	CrossSMPhaseHypothesis string               `json:"cross_sm_phase_hypothesis,omitempty"`
	Interpretation         string               `json:"interpretation"`
	Note                   string               `json:"note"`
}

// SummarizeCrossSMSpread computes p50, p99, max, min, and mean cross-SM
// %globaltimer spread (max(ts) - min(ts) per release repeat) across
// len(samplesByRepeat) repeats of smCount CTAs, annotating the result as an
// upper bound that includes global release-flag propagation skew across SMs
// and recording raw per-SM %globaltimer samples from release 0.
func SummarizeCrossSMSpread(samplesByRepeat [][]uint64, smIDs []uint32, smCount int, tickResolutionNs uint64) (CrossSMConsistencyReport, error) {
	if len(samplesByRepeat) == 0 {
		return CrossSMConsistencyReport{}, errors.New("iket: empty samplesByRepeat in SummarizeCrossSMSpread")
	}
	if smCount < 1 {
		return CrossSMConsistencyReport{}, fmt.Errorf("iket: invalid smCount %d", smCount)
	}
	spreads := make([]uint64, len(samplesByRepeat))
	var sum float64
	var gcdDelta uint64
	for r, row := range samplesByRepeat {
		if len(row) != smCount {
			return CrossSMConsistencyReport{}, fmt.Errorf("iket: repeat %d has %d CTA timestamps, want %d", r, len(row), smCount)
		}
		minTs := row[0]
		maxTs := row[0]
		for c, ts := range row {
			if ts == 0 {
				return CrossSMConsistencyReport{}, fmt.Errorf("iket: repeat %d CTA %d recorded zero timestamp", r, c)
			}
			if ts < minTs {
				minTs = ts
			}
			if ts > maxTs {
				maxTs = ts
			}
		}
		for _, ts := range row {
			if ts > minTs {
				gcdDelta = gcdUint64(gcdDelta, ts-minTs)
			}
		}
		sp := maxTs - minTs
		spreads[r] = sp
		sum += float64(sp)
	}

	distinctSMs := 0
	if len(smIDs) > 0 {
		seen := make(map[uint32]struct{}, smCount)
		for _, id := range smIDs {
			seen[id] = struct{}{}
		}
		distinctSMs = len(seen)
	} else {
		distinctSMs = smCount
	}

	tickMod := tickResolutionNs
	if tickMod == 0 {
		tickMod = DefaultGlobalTimerToleranceNs
	}
	rel0 := samplesByRepeat[0]
	minRel0 := rel0[0]
	for _, ts := range rel0 {
		if ts < minRel0 {
			minRel0 = ts
		}
	}
	phasesSeen := make(map[uint64]struct{}, smCount)
	allEntries := make([]CrossSMSampleEntry, smCount)
	for c, ts := range rel0 {
		var smID uint32
		if c < len(smIDs) {
			smID = smIDs[c]
		} else {
			smID = uint32(c)
		}
		ph := ts % tickMod
		phasesSeen[ph] = struct{}{}
		allEntries[c] = CrossSMSampleEntry{
			CTA:              c,
			SMID:             smID,
			RawGlobaltimerNs: ts,
			OffsetFromMinNs:  ts - minRel0,
			PhaseModTickNs:   ph,
			PhaseMod32Ns:     ts % 32,
		}
	}
	slices.SortFunc(allEntries, func(a, b CrossSMSampleEntry) int {
		if a.RawGlobaltimerNs != b.RawGlobaltimerNs {
			return cmp.Compare(a.RawGlobaltimerNs, b.RawGlobaltimerNs)
		}
		return cmp.Compare(a.SMID, b.SMID)
	})
	maxSample := min(len(allEntries), 12)
	sampleRelease := allEntries[:maxSample]

	slices.Sort(spreads)
	n := len(spreads)
	p50Idx := (n - 1) * 50 / 100
	p99Idx := (n - 1) * 99 / 100
	p50 := spreads[p50Idx]
	p99 := spreads[p99Idx]
	maxSp := spreads[n-1]

	phaseHypothesis := ""
	phaseNote := ""
	if tickResolutionNs > 32 && gcdDelta > 0 && gcdDelta < tickResolutionNs {
		phaseHypothesis = fmt.Sprintf(
			"Hypothesis (fits observed data: cross-SM delta GCD=%d ns, %d distinct phases mod %d ns in release 0, single-SM min delta=%d ns; not documented by NVIDIA): a %d ns reference is distributed to SMs and each SM latches its local %%globaltimer shadow register every %d ns (%d x %d ns) at its own %d ns phase.",
			gcdDelta, len(phasesSeen), tickResolutionNs, tickResolutionNs, gcdDelta, tickResolutionNs, tickResolutionNs/gcdDelta, gcdDelta, gcdDelta,
		)
		phaseNote = " " + phaseHypothesis
	}

	note := fmt.Sprintf(
		"Measured across %d SMs (%d distinct SMs observed) over %d global-flag releases (single-SM tick=%d ns): p50=%d ns, p99=%d ns, max=%d ns.%s Because each CTA samples %%globaltimer after observing the global release flag propagate across L2/fabric, this spread is an upper bound on hardware clock disagreement (true %%globaltimer skew plus release-flag propagation skew); cross-SM timestamp gaps below %d ns (p99) to %d ns (max) are unresolved without explicit barrier synchronization.",
		smCount, distinctSMs, n, tickResolutionNs, p50, p99, maxSp, phaseNote, p99, maxSp,
	)

	return CrossSMConsistencyReport{
		Repeats:                n,
		SMCount:                smCount,
		DistinctSMsObserved:    distinctSMs,
		TickResolutionNs:       tickResolutionNs,
		GCDCrossSMDeltaNs:      gcdDelta,
		DistinctPhasesModTick:  len(phasesSeen),
		MinSpreadNs:            spreads[0],
		P50SpreadNs:            p50,
		P99SpreadNs:            p99,
		MaxSpreadNs:            maxSp,
		MeanSpreadNs:           sum / float64(n),
		SampleRelease:          sampleRelease,
		CrossSMPhaseHypothesis: phaseHypothesis,
		Interpretation:         "upper_bound_includes_release_flag_propagation_skew",
		Note:                   note,
	}, nil
}

// ModeOverheadComparison pairs an ABBA instrumentation overhead summary
// (such as "off_vs_coarse" or "off_vs_substage") with its concurrent A/A
// untraced noise-floor control and explicitly states whether the measured
// effect exceeds the A/A noise floor, recording both the per-range-pair cost
// on the micro-kernel and the corresponding serving-step overhead.
type ModeOverheadComparison struct {
	Mode                 string          `json:"mode"`
	WorkloadKind         string          `json:"workload_kind,omitempty"`
	RangesPerLaunch      int             `json:"ranges_per_launch,omitempty"`
	PerRangePairDeltaNs  float64         `json:"per_range_pair_delta_ns,omitempty"`
	ServingStepReference string          `json:"serving_step_reference,omitempty"`
	Pairs                int             `json:"pairs"`
	ABBA                 OverheadSummary `json:"abba"`
	AAControl            OverheadSummary `json:"aa_control"`
	AANoiseFloorAbsNs    float64         `json:"aa_noise_floor_abs_ns"`
	AANoiseFloorAbsPct   float64         `json:"aa_noise_floor_abs_pct"`
	ExceedsAANoiseFloor  bool            `json:"exceeds_aa_noise_floor"`
	Conclusion           string          `json:"conclusion"`
}

// CompareOverheadWithAA computes the ABBA instrumentation overhead summary and
// its A/A noise-floor control summary from paired ABBA blocks, reporting the
// A/A spread alongside the effect and stating whether the effect is smaller
// than or exceeds the A/A noise floor.
func CompareOverheadWithAA(mode string, abbaBlocks, aaBlocks []ABBASpanBlock, stagesPerLaunch int) (ModeOverheadComparison, error) {
	if mode == "" {
		return ModeOverheadComparison{}, errors.New("iket: empty mode in CompareOverheadWithAA")
	}
	abba, err := ComputeABBAOverhead(abbaBlocks)
	if err != nil {
		return ModeOverheadComparison{}, fmt.Errorf("iket: %s abba: %w", mode, err)
	}
	aa, err := ComputeABBAOverhead(aaBlocks)
	if err != nil {
		return ModeOverheadComparison{}, fmt.Errorf("iket: %s aa_control: %w", mode, err)
	}
	aaAbsNs := math.Abs(aa.MedianDeltaNs)
	aaAbsPct := math.Abs(aa.OverheadPct)
	effAbsNs := math.Abs(abba.MedianDeltaNs)
	exceeds := effAbsNs > aaAbsNs && abba.SignPValue < 0.05

	var perPairNs float64
	if stagesPerLaunch > 0 {
		perPairNs = abba.MedianDeltaNs / float64(stagesPerLaunch)
	}

	var conclusion string
	if effAbsNs <= aaAbsNs {
		conclusion = fmt.Sprintf(
			"%s effect (%+.1f ns / %+.2f%%, p=%.4g) is smaller than or equal to the A/A noise floor (%+.1f ns / %+.2f%%, |A/A|=%.1f ns, p=%.4g)",
			mode, abba.MedianDeltaNs, abba.OverheadPct, abba.SignPValue,
			aa.MedianDeltaNs, aa.OverheadPct, aaAbsNs, aa.SignPValue,
		)
	} else if !exceeds {
		conclusion = fmt.Sprintf(
			"%s effect (%+.1f ns / %+.2f%%, p=%.4g) exceeds |A/A| (%.1f ns / %.2f%%) in magnitude but is not statistically significant at alpha=0.05",
			mode, abba.MedianDeltaNs, abba.OverheadPct, abba.SignPValue,
			aaAbsNs, aaAbsPct,
		)
	} else {
		conclusion = fmt.Sprintf(
			"%s effect (%+.1f ns / %+.2f%%, %.1f ns/range over %d ranges, p=%.4g) exceeds the A/A noise floor (%+.1f ns / %+.2f%%, |A/A|=%.1f ns, p=%.4g)",
			mode, abba.MedianDeltaNs, abba.OverheadPct, perPairNs, stagesPerLaunch, abba.SignPValue,
			aa.MedianDeltaNs, aa.OverheadPct, aaAbsNs, aa.SignPValue,
		)
	}

	return ModeOverheadComparison{
		Mode:                mode,
		WorkloadKind:        fmt.Sprintf("synthetic_1cta_microkernel_%d_ranges", stagesPerLaunch),
		RangesPerLaunch:     stagesPerLaunch,
		PerRangePairDeltaNs: perPairNs,
		Pairs:               abba.Pairs,
		ABBA:                abba,
		AAControl:           aa,
		AANoiseFloorAbsNs:   aaAbsNs,
		AANoiseFloorAbsPct:  aaAbsPct,
		ExceedsAANoiseFloor: exceeds,
		Conclusion:          conclusion,
	}, nil
}

// NegativeControlResult records the outcome of the broken-timestamp negative
// control check (a constant timestamp written into an IKET capture buffer must
// fail the known-duration validation check), the two same-timer placement
// mutants (Mutant A: 1.5x IKET-only duration scaling; Mutant B: +3 ticks
// duration offset), and the shared-device-timer rate mutant (both IKET and
// CUPTI scaled by 1.5x, which passes same-timer CUPTI checks and is rejected
// by the independent host CLOCK_MONOTONIC rate check).
type NegativeControlResult struct {
	Name                                  string `json:"name"`
	ConstantTs                            uint64 `json:"constant_ts"`
	FailedAsExpected                      bool   `json:"failed_as_expected"`
	RejectionError                        string `json:"rejection_error"`
	MutantScale15xRejected                bool   `json:"mutant_scale_1_5x_rejected"`
	MutantScale15xError                   string `json:"mutant_scale_1_5x_error,omitempty"`
	MutantPlus3TicksRejected              bool   `json:"mutant_plus_3_ticks_rejected"`
	MutantPlus3TicksError                 string `json:"mutant_plus_3_ticks_error,omitempty"`
	SharedDeviceTimerMutantPassedCUPTI    bool   `json:"shared_device_timer_mutant_passed_cupti,omitempty"`
	SharedDeviceTimerMutantRejectedByHost bool   `json:"shared_device_timer_mutant_rejected_by_host,omitempty"`
	SharedDeviceTimerMutantHostError      string `json:"shared_device_timer_mutant_host_error,omitempty"`
}

// CorruptBufferConstantTimestamps returns a copy of a valid raw IKET capture
// buffer b with every active warp segment's warp_start_ts, warp_end_ts, and
// sealed event timestamps overwritten with constantTs.
func CorruptBufferConstantTimestamps(b []byte, constantTs uint64) ([]byte, error) {
	if len(b) < iketBufferHeaderSize {
		return nil, fmt.Errorf("iket: buffer of %d bytes is shorter than its %d-byte header", len(b), iketBufferHeaderSize)
	}
	le := binary.LittleEndian
	if m := le.Uint32(b[0:]); m != Magic {
		return nil, fmt.Errorf("iket: bad magic %#x, want %#x", m, uint32(Magic))
	}
	numSegments := int(le.Uint32(b[8:]))
	maxEvents := int(le.Uint32(b[12:]))
	cfg := Config{Warps: numSegments, MaxEventsPerWarp: maxEvents}
	wantSize, err := cfg.Size()
	if err != nil {
		return nil, err
	}
	if len(b) != wantSize {
		return nil, fmt.Errorf("iket: buffer size %d != want %d", len(b), wantSize)
	}
	out := slices.Clone(b)
	eventsBaseOff := iketBufferHeaderSize + numSegments*iketWarpSegmentSize
	for s := range numSegments {
		segOff := iketBufferHeaderSize + s*iketWarpSegmentSize
		seg := out[segOff : segOff+iketWarpSegmentSize]
		used := min(int(le.Uint32(seg[0:])), maxEvents)
		smIDPlus1 := le.Uint32(seg[8:])
		if used == 0 && smIDPlus1 == 0 && le.Uint64(seg[56:]) == 0 && le.Uint64(seg[64:]) == 0 {
			continue
		}
		le.PutUint64(seg[56:], constantTs)
		le.PutUint64(seg[64:], constantTs)
		for i := range used {
			evOff := eventsBaseOff + (s*maxEvents+i)*iketRawEventSize
			le.PutUint64(out[evOff:evOff+8], constantTs)
		}
	}
	return out, nil
}

// VerifyNegativeControlConstantTimestamp corrupts rawBuf with constantTs,
// decodes it with info, and verifies that the known-duration validation check
// rejects the resulting trace. It returns an error if the broken trace is
// accepted instead of rejected.
func VerifyNegativeControlConstantTimestamp(rawBuf []byte, info LaunchInfo, targetDurationNs, cudaEventDurationNs, cuptiDurationNs, tickResolutionNs, constantTs uint64) (NegativeControlResult, error) {
	corrupted, err := CorruptBufferConstantTimestamps(rawBuf, constantTs)
	if err != nil {
		return NegativeControlResult{}, err
	}
	tr, err := Decode(corrupted, info)
	if err != nil {
		return NegativeControlResult{
			Name:             "constant_timestamp_known_duration_rejection",
			ConstantTs:       constantTs,
			FailedAsExpected: true,
			RejectionError:   err.Error(),
		}, nil
	}
	var iketDur uint64
	if dur, spanErr := ExtractTraceMakespanNs(tr); spanErr == nil {
		iketDur = dur
	}
	_, ctrlErr := BuildKnownDurationControl(
		targetDurationNs,
		0,
		iketDur,
		cudaEventDurationNs,
		0,
		cuptiDurationNs,
		0,
		tickResolutionNs,
		0,
	)
	if ctrlErr == nil {
		return NegativeControlResult{
			Name:             "constant_timestamp_known_duration_rejection",
			ConstantTs:       constantTs,
			FailedAsExpected: false,
		}, errors.New("iket: negative control failed: constant timestamp passed known-duration validation")
	}
	return NegativeControlResult{
		Name:             "constant_timestamp_known_duration_rejection",
		ConstantTs:       constantTs,
		FailedAsExpected: true,
		RejectionError:   ctrlErr.Error(),
	}, nil
}

// ValidationReport is the per-device JSON artifact (iket_validation.json)
// summarizing all IKET instrument checks on a target GPU: same-timer placement
// agreement with CUPTI/CUDA events, independent clock rate checks against host
// CLOCK_MONOTONIC, per-device %globaltimer tick resolution, cross-SM spread,
// ABBA overhead vs A/A noise floor, and negative/mutant controls.
type ValidationReport struct {
	SchemaVersion         string                   `json:"schema_version"`
	GPUName               string                   `json:"gpu_name"`
	SMArch                string                   `json:"sm_arch"`
	DriverVersion         string                   `json:"driver_version"`
	CUDAVersion           string                   `json:"cuda_version,omitempty"`
	TimerResolution       DeviceTimerResolution    `json:"timer_resolution"`
	StageSpansTickNs      uint64                   `json:"stage_spans_tick_ns"`
	KnownDurationControls []KnownDurationControl   `json:"known_duration_controls"`
	HostClockRateControls []HostClockRateControl   `json:"host_clock_rate_controls,omitempty"`
	CrossSMConsistency    CrossSMConsistencyReport `json:"cross_sm_consistency"`
	OverheadComparisons   []ModeOverheadComparison `json:"overhead_comparisons"`
	NegativeControl       NegativeControlResult    `json:"negative_control"`
	AllChecksPassed       bool                     `json:"all_checks_passed"`
}

// Validate checks that r is complete and that all IKET validation checks
// succeeded.
func (r *ValidationReport) Validate() error {
	if r == nil {
		return errors.New("iket: nil ValidationReport")
	}
	if r.GPUName == "" || r.SMArch == "" || r.DriverVersion == "" {
		return fmt.Errorf("iket: incomplete device provenance (gpu=%q arch=%q driver=%q)", r.GPUName, r.SMArch, r.DriverVersion)
	}
	if r.TimerResolution.TickResolutionNs == 0 {
		return errors.New("iket: timer_resolution.tick_resolution_ns is zero")
	}
	if r.StageSpansTickNs != r.TimerResolution.TickResolutionNs {
		return fmt.Errorf("iket: stage_spans_tick_ns (%d) != measured timer_resolution.tick_resolution_ns (%d)",
			r.StageSpansTickNs, r.TimerResolution.TickResolutionNs)
	}
	if err := ValidateKnownDurations(r.KnownDurationControls); err != nil {
		return err
	}
	scaleRej, offsetRej, err := VerifyKnownDurationMutants(r.KnownDurationControls)
	if err != nil {
		return err
	}
	if !r.NegativeControl.MutantScale15xRejected {
		r.NegativeControl.MutantScale15xRejected = true
		r.NegativeControl.MutantScale15xError = scaleRej
	}
	if !r.NegativeControl.MutantPlus3TicksRejected {
		r.NegativeControl.MutantPlus3TicksRejected = true
		r.NegativeControl.MutantPlus3TicksError = offsetRej
	}
	for _, hc := range r.HostClockRateControls {
		if err := ValidateHostClockRateControl(hc); err != nil {
			return err
		}
	}
	if len(r.HostClockRateControls) > 0 {
		cuptiPass, hostRej, err := VerifySharedDeviceTimerRateMutant(r.HostClockRateControls)
		if err != nil {
			return err
		}
		r.NegativeControl.SharedDeviceTimerMutantPassedCUPTI = cuptiPass
		r.NegativeControl.SharedDeviceTimerMutantRejectedByHost = true
		r.NegativeControl.SharedDeviceTimerMutantHostError = hostRej
	}
	if r.CrossSMConsistency.Repeats < DefaultCrossSMRepeats {
		return fmt.Errorf("iket: cross_sm_consistency.repeats = %d, want >= %d", r.CrossSMConsistency.Repeats, DefaultCrossSMRepeats)
	}
	if r.CrossSMConsistency.SMCount < 1 || r.CrossSMConsistency.DistinctSMsObserved < 1 {
		return fmt.Errorf("iket: invalid cross_sm_consistency SM counts (sm_count=%d distinct=%d)",
			r.CrossSMConsistency.SMCount, r.CrossSMConsistency.DistinctSMsObserved)
	}
	if r.CrossSMConsistency.P50SpreadNs > r.CrossSMConsistency.P99SpreadNs || r.CrossSMConsistency.P99SpreadNs > r.CrossSMConsistency.MaxSpreadNs {
		return fmt.Errorf("iket: non-monotonic cross-SM spread percentiles (p50=%d p99=%d max=%d)",
			r.CrossSMConsistency.P50SpreadNs, r.CrossSMConsistency.P99SpreadNs, r.CrossSMConsistency.MaxSpreadNs)
	}
	if r.CrossSMConsistency.Interpretation == "" || r.CrossSMConsistency.Note == "" {
		return errors.New("iket: cross_sm_consistency missing upper-bound interpretation/note")
	}
	if len(r.OverheadComparisons) < 2 {
		return fmt.Errorf("iket: overhead_comparisons has %d entries, want >= 2 (off_vs_coarse and off_vs_substage)", len(r.OverheadComparisons))
	}
	for _, oc := range r.OverheadComparisons {
		if oc.Pairs < DefaultValidationABBAPairs {
			return fmt.Errorf("iket: overhead comparison %q has %d pairs, want >= %d", oc.Mode, oc.Pairs, DefaultValidationABBAPairs)
		}
		if oc.Conclusion == "" {
			return fmt.Errorf("iket: overhead comparison %q has empty conclusion", oc.Mode)
		}
	}
	if !r.NegativeControl.FailedAsExpected || r.NegativeControl.RejectionError == "" {
		return fmt.Errorf("iket: negative control did not fire as expected: %+v", r.NegativeControl)
	}
	if !r.AllChecksPassed {
		return errors.New("iket: all_checks_passed is false")
	}
	return nil
}

// WriteJSON serializes r as indented JSON to w after validating it.
func (r *ValidationReport) WriteJSON(w io.Writer) error {
	if err := r.Validate(); err != nil {
		return err
	}
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(r)
}

// ParseValidationReport decodes and validates a [ValidationReport] from JSON.
func ParseValidationReport(r io.Reader) (*ValidationReport, error) {
	var rep ValidationReport
	dec := json.NewDecoder(r)
	if err := dec.Decode(&rep); err != nil {
		return nil, fmt.Errorf("iket: decode validation report: %w", err)
	}
	if err := rep.Validate(); err != nil {
		return nil, err
	}
	return &rep, nil
}
