package cudaroofline

import (
	"errors"
	"fmt"
	"math"
)

// DefaultMinWorkingSetBytes is the default minimum total working set (512 MiB)
// that a GPU microbenchmark must rotate across timed iterations so its buffers
// cannot stay resident in L2 cache (>10x NVIDIA L4's 48 MiB L2 and >20x NVIDIA
// GB10's 24 MiB L2).
const DefaultMinWorkingSetBytes int64 = 512 << 20

var (
	// ErrWarmBufferReuse reports that a benchmark rotated too few buffers or
	// too small a working set across timed iterations, allowing inputs to
	// stay resident in L2 cache instead of streaming from DRAM.
	ErrWarmBufferReuse = errors.New("cudaroofline: benchmark working set below cold rotation floor")

	// ErrAboveCeiling reports that a benchmark's measured throughput exceeds
	// the model's hardware ceiling (for example, a cache-resident buffer read
	// from L2 at 720 GB/s judged against a 261.6 GB/s DRAM ceiling).
	ErrAboveCeiling = errors.New("cudaroofline: benchmark throughput exceeds hardware ceiling")
)

// OperationalPoint is an alias for [KernelPoint] used in benchmark self-check
// results.
type OperationalPoint = KernelPoint

// ColdCheckInput describes one microbenchmark measurement to validate against a
// [Model]'s ceiling and the cold-buffer working-set floor.
type ColdCheckInput struct {
	Name               string
	BytesPerIter       int64
	FLOPsPerIter       int64
	Precision          Precision // optional; defaults to FP32 if FLOPsPerIter > 0
	DistinctBuffers    int       // number of distinct buffers rotated across timed iterations
	WorkingSetBytes    int64     // total distinct bytes rotated across timed iterations (often DistinctBuffers * BytesPerIter)
	MinWorkingSetBytes int64     // required cold working set (if 0, defaults to DefaultMinWorkingSetBytes)
	DurationPerIterNs  float64   // measured median or mean duration per iteration in ns
}

// ColdCheckResult holds the evaluated throughput, ceiling fraction, roofline
// classification, and formatted summary of a benchmark self-check.
type ColdCheckResult struct {
	Name              string
	BytesPerIter      int64
	DistinctBuffers   int
	WorkingSetBytes   int64
	DurationPerIterNs float64
	AchievedGBps      float64
	CeilingGBps       float64
	BandwidthFraction float64
	AchievedTFLOPS    float64
	CeilingTFLOPS     float64
	Point             OperationalPoint
	Format            string // human-readable summary: e.g. "qkv_m16: 16.78 MB / 83.2 us = 201.7 GB/s (77.1% of 261.6 GB/s ceiling, 32 cold buffers = 536.9 MB)"
}

// ColdRingPlan computes the number of distinct buffer slots (slots >= 2) and
// total working-set bytes (totalBytes = slots * elemBytes) required so that
// totalBytes >= minWorkingSetBytes. It rejects non-positive elemBytes or
// minWorkingSetBytes.
func ColdRingPlan(elemBytes, minWorkingSetBytes int64) (slots int, totalBytes int64, err error) {
	if elemBytes <= 0 {
		return 0, 0, errors.New("cudaroofline: ColdRingPlan: elemBytes must be positive")
	}
	if minWorkingSetBytes <= 0 {
		return 0, 0, errors.New("cudaroofline: ColdRingPlan: minWorkingSetBytes must be positive")
	}
	slots64 := (minWorkingSetBytes-1)/elemBytes + 1
	if slots64 < 2 {
		slots64 = 2
	}
	if slots64 > math.MaxInt64/elemBytes || slots64 > int64(math.MaxInt) {
		return 0, 0, errors.New("cudaroofline: ColdRingPlan: working set overflows int64")
	}
	return int(slots64), slots64 * elemBytes, nil
}

// CheckColdBenchmark validates a microbenchmark measurement against m's
// ceiling and the cold working-set rotation requirement.
//
// It returns a populated [ColdCheckResult] alongside a non-nil error wrapping
// [ErrWarmBufferReuse] if WorkingSetBytes is below the cold working-set floor
// (or DistinctBuffers < 2), and wrapping [ErrAboveCeiling] if the achieved
// bandwidth or compute throughput exceeds m's ceiling.
func (m *Model) CheckColdBenchmark(in ColdCheckInput) (ColdCheckResult, error) {
	if m == nil {
		return ColdCheckResult{}, errors.New("cudaroofline: nil model")
	}
	if err := ValidateCeiling(m.Ceiling); err != nil {
		return ColdCheckResult{}, err
	}
	if in.BytesPerIter <= 0 {
		return ColdCheckResult{}, errors.New("cudaroofline: BytesPerIter must be positive")
	}
	if in.FLOPsPerIter < 0 {
		return ColdCheckResult{}, errors.New("cudaroofline: FLOPsPerIter must not be negative")
	}
	if in.DurationPerIterNs <= 0 || math.IsNaN(in.DurationPerIterNs) || math.IsInf(in.DurationPerIterNs, 0) {
		return ColdCheckResult{}, errors.New("cudaroofline: DurationPerIterNs must be finite and positive")
	}
	if in.DistinctBuffers < 1 {
		return ColdCheckResult{}, errors.New("cudaroofline: DistinctBuffers must be at least 1")
	}
	if in.WorkingSetBytes < in.BytesPerIter {
		return ColdCheckResult{}, fmt.Errorf("cudaroofline: WorkingSetBytes (%d) must be at least BytesPerIter (%d)",
			in.WorkingSetBytes, in.BytesPerIter)
	}
	if in.MinWorkingSetBytes < 0 {
		return ColdCheckResult{}, errors.New("cudaroofline: MinWorkingSetBytes must not be negative")
	}

	minWorkingSet := in.MinWorkingSetBytes
	if minWorkingSet == 0 {
		minWorkingSet = DefaultMinWorkingSetBytes
	}

	prec := in.Precision
	if prec == "" {
		prec = FP32
	}
	peakTFLOPS := m.Ceiling.PeakTFLOPS
	computeProv := m.Ceiling.ComputeProvenance
	if in.FLOPsPerIter > 0 || in.Precision != "" {
		var err error
		peakTFLOPS, computeProv, err = m.PeakTFLOPSFor(prec)
		if err != nil {
			return ColdCheckResult{}, err
		}
	}

	name := in.Name
	if name == "" {
		name = "benchmark"
	}

	achievedGBps := float64(in.BytesPerIter) / in.DurationPerIterNs
	ceilingGBps := m.Ceiling.PeakMemoryGBps
	bwFraction := achievedGBps / ceilingGBps

	var achievedTFLOPS float64
	if in.FLOPsPerIter > 0 {
		achievedTFLOPS = float64(in.FLOPsPerIter) / (in.DurationPerIterNs * 1000.0)
	}

	durNs := uint64(math.Round(in.DurationPerIterNs))
	if durNs == 0 {
		durNs = 1
	}

	pt := KernelPoint{
		Name:              name,
		FLOPs:             uint64(in.FLOPsPerIter),
		Bytes:             uint64(in.BytesPerIter),
		DurationNs:        durNs,
		Intensity:         float64(in.FLOPsPerIter) / float64(in.BytesPerIter),
		AttainedTFLOPS:    achievedTFLOPS,
		AttainedGBps:      achievedGBps,
		LimitingAxis:      MemoryLimited,
		Efficiency:        bwFraction,
		CeilingProvenance: m.Ceiling.MemoryProvenance,
	}
	if in.FLOPsPerIter > 0 {
		memCeiling := pt.Intensity * (ceilingGBps / 1000.0)
		if memCeiling >= peakTFLOPS {
			pt.LimitingAxis = ComputeLimited
			pt.Efficiency = achievedTFLOPS / peakTFLOPS
			pt.CeilingProvenance = computeProv
		} else {
			pt.Efficiency = achievedTFLOPS / memCeiling
		}
	}
	switch {
	case pt.Efficiency > 1.0:
		pt.Classification = ClassAboveCeiling
	case pt.Efficiency < unconstrainedEfficiency:
		pt.Classification = ClassUnconstrained
	case pt.LimitingAxis == MemoryLimited:
		pt.Classification = ClassMemoryBound
	default:
		pt.Classification = ClassComputeBound
	}

	res := ColdCheckResult{
		Name:              name,
		BytesPerIter:      in.BytesPerIter,
		DistinctBuffers:   in.DistinctBuffers,
		WorkingSetBytes:   in.WorkingSetBytes,
		DurationPerIterNs: in.DurationPerIterNs,
		AchievedGBps:      achievedGBps,
		CeilingGBps:       ceilingGBps,
		BandwidthFraction: bwFraction,
		AchievedTFLOPS:    achievedTFLOPS,
		CeilingTFLOPS:     peakTFLOPS,
		Point:             pt,
		Format: fmt.Sprintf("%s: %.2f MB / %.1f us = %.1f GB/s (%.1f%% of %.1f GB/s ceiling, %d cold buffers = %.1f MB)",
			name,
			float64(in.BytesPerIter)/1e6,
			in.DurationPerIterNs/1e3,
			achievedGBps,
			bwFraction*100.0,
			ceilingGBps,
			in.DistinctBuffers,
			float64(in.WorkingSetBytes)/1e6,
		),
	}

	var warmErr, ceilingErr error
	if in.WorkingSetBytes < minWorkingSet || in.DistinctBuffers < 2 {
		warmErr = fmt.Errorf("%w: %s rotated %d buffer(s) totaling %.2f MiB (%d B), below cold rotation floor %.2f MiB (%d B); risks L2 cache residency",
			ErrWarmBufferReuse,
			name,
			in.DistinctBuffers,
			float64(in.WorkingSetBytes)/(1<<20),
			in.WorkingSetBytes,
			float64(minWorkingSet)/(1<<20),
			minWorkingSet,
		)
	}
	if achievedGBps > ceilingGBps || (peakTFLOPS > 0 && achievedTFLOPS > peakTFLOPS) || pt.Classification == ClassAboveCeiling {
		if achievedGBps > ceilingGBps {
			ceilingErr = fmt.Errorf("%w: %s achieved %.1f GB/s (%.1f%% of %.1f GB/s %s DRAM ceiling); likely cache-resident buffer reuse",
				ErrAboveCeiling,
				name,
				achievedGBps,
				bwFraction*100.0,
				ceilingGBps,
				m.Ceiling.MemoryProvenance,
			)
		} else {
			ceilingErr = fmt.Errorf("%w: %s achieved %.2f TFLOPS, above %.2f TFLOPS (%s) compute ceiling",
				ErrAboveCeiling,
				name,
				achievedTFLOPS,
				peakTFLOPS,
				computeProv,
			)
		}
	}
	if warmErr != nil || ceilingErr != nil {
		return res, errors.Join(warmErr, ceilingErr)
	}
	return res, nil
}
