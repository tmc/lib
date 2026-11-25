package benchfmt

import (
	"cmp"
	"slices"
)

// Canonical measurement units for Go benchstat GPU kernel benchmarks.
const (
	// Timing units.
	UnitHostNS      = "ns/op"
	UnitGPUNS       = "gpu-ns/op"
	UnitKernelSumNS = "kernel-sum-ns/op"

	// Roofline units.
	UnitTFLOPS      = "tflops"
	UnitGBPerSec    = "gb/s"
	UnitPctRoofline = "pct-roofline"

	// Occupancy and SM resource units.
	UnitBlocksPerSM   = "blk/sm"
	UnitOccupancyPct  = "occ-pct"
	UnitWaveEffPct    = "wave-eff-pct"
	UnitRegsPerThread = "regs/thr"
	UnitSmemBytes     = "smem-B"
	UnitTMEMCols      = "tmem-cols"

	// Hardware counter units.
	UnitSMBusyPct = "sm-busy-pct"
	UnitDRAMPct   = "dram-pct"
	UnitL2HitPct  = "l2-hit-pct"

	// Comparison and verification units.
	UnitMaxErr     = "max-err"
	UnitSpeedupPct = "speedup-pct"
)

// Canonical Measurement.Kind values.
const (
	KindHostElapsed       = "host-elapsed"
	KindDeviceElapsed     = "device-elapsed"
	KindKernelDurationSum = "kernel-duration-sum"
	KindCounter           = "counter"
	KindRate              = "rate"
	KindRatio             = "ratio"
	KindDelta             = "delta"
)

// Canonical Measurement.Basis values.
const (
	BasisTotal        = "total"
	BasisPerOperation = "per-operation"
	BasisRaw          = "raw"
)

// canonicalUnitOrder defines deterministic column ordering for GPU benchmark
// rows emitted by Write. Units not in this list appear after them in
// lexicographical order.
var canonicalUnitOrder = []string{
	// Timing.
	UnitHostNS,
	UnitGPUNS,
	UnitKernelSumNS,
	// Roofline.
	UnitTFLOPS,
	UnitGBPerSec,
	UnitPctRoofline,
	// Occupancy and SM resources.
	UnitBlocksPerSM,
	UnitOccupancyPct,
	UnitWaveEffPct,
	UnitRegsPerThread,
	UnitSmemBytes,
	UnitTMEMCols,
	// Hardware counters.
	UnitSMBusyPct,
	UnitDRAMPct,
	UnitL2HitPct,
	// Comparison and verification.
	UnitMaxErr,
	UnitSpeedupPct,
}

var canonicalUnitRanks = func() map[string]int {
	m := make(map[string]int, len(canonicalUnitOrder))
	for i, u := range canonicalUnitOrder {
		m[u] = i
	}
	return m
}()

func unitRank(unit string) int {
	if r, ok := canonicalUnitRanks[unit]; ok {
		return r
	}
	return len(canonicalUnitOrder)
}

// SortMeasurements returns a new slice ordered in canonical GPU benchmark
// column order (timing, roofline, occupancy and SM resources, hardware
// counters, comparison metrics, then any custom units lexicographically).
func SortMeasurements(ms []Measurement) []Measurement {
	out := slices.Clone(ms)
	slices.SortStableFunc(out, func(a, b Measurement) int {
		if c := cmp.Compare(unitRank(a.Unit), unitRank(b.Unit)); c != 0 {
			return c
		}
		return cmp.Compare(a.Unit, b.Unit)
	})
	return out
}

// Float64 returns a pointer to v for populating optional Measurement or
// KernelMetrics fields.
func Float64(v float64) *float64 { return &v }

// HostNS constructs a host-elapsed timing measurement (ns/op).
func HostNS(v float64, basis string) Measurement {
	return Measurement{Unit: UnitHostNS, Value: Float64(v), Basis: basis, Kind: KindHostElapsed}
}

// DeviceNS constructs a device-elapsed timing measurement (gpu-ns/op).
func DeviceNS(v float64, basis string) Measurement {
	return Measurement{Unit: UnitGPUNS, Value: Float64(v), Basis: basis, Kind: KindDeviceElapsed}
}

// KernelSumNS constructs a summed kernel-duration timing measurement (kernel-sum-ns/op).
func KernelSumNS(v float64, basis string) Measurement {
	return Measurement{Unit: UnitKernelSumNS, Value: Float64(v), Basis: basis, Kind: KindKernelDurationSum}
}

// TFLOPS constructs a roofline compute throughput measurement (tflops).
func TFLOPS(v float64) Measurement {
	return Measurement{Unit: UnitTFLOPS, Value: Float64(v), Basis: BasisRaw, Kind: KindRate}
}

// GBPerSec constructs a roofline memory bandwidth measurement (gb/s).
func GBPerSec(v float64) Measurement {
	return Measurement{Unit: UnitGBPerSec, Value: Float64(v), Basis: BasisRaw, Kind: KindRate}
}

// PctRoofline constructs a roofline attainment percentage measurement (pct-roofline).
func PctRoofline(v float64) Measurement {
	return Measurement{Unit: UnitPctRoofline, Value: Float64(v), Basis: BasisRaw, Kind: KindRatio}
}

// BlocksPerSM constructs a resident thread-blocks-per-SM measurement (blk/sm).
func BlocksPerSM(v float64) Measurement {
	return Measurement{Unit: UnitBlocksPerSM, Value: Float64(v), Basis: BasisRaw, Kind: KindCounter}
}

// OccupancyPct constructs an SM warp occupancy percentage measurement (occ-pct).
func OccupancyPct(v float64) Measurement {
	return Measurement{Unit: UnitOccupancyPct, Value: Float64(v), Basis: BasisRaw, Kind: KindRatio}
}

// WaveEffPct constructs a grid wave-efficiency percentage measurement (wave-eff-pct).
func WaveEffPct(v float64) Measurement {
	return Measurement{Unit: UnitWaveEffPct, Value: Float64(v), Basis: BasisRaw, Kind: KindRatio}
}

// RegsPerThread constructs a registers-per-thread resource measurement (regs/thr).
func RegsPerThread(v float64) Measurement {
	return Measurement{Unit: UnitRegsPerThread, Value: Float64(v), Basis: BasisRaw, Kind: KindCounter}
}

// SmemBytes constructs a shared-memory-bytes-per-block resource measurement (smem-B).
func SmemBytes(v float64) Measurement {
	return Measurement{Unit: UnitSmemBytes, Value: Float64(v), Basis: BasisRaw, Kind: KindCounter}
}

// TMEMCols constructs a Tensor Memory columns-per-block measurement (tmem-cols).
func TMEMCols(v float64) Measurement {
	return Measurement{Unit: UnitTMEMCols, Value: Float64(v), Basis: BasisRaw, Kind: KindCounter}
}

// SMBusyPct constructs an SM-active hardware counter percentage measurement (sm-busy-pct).
func SMBusyPct(v float64) Measurement {
	return Measurement{Unit: UnitSMBusyPct, Value: Float64(v), Basis: BasisRaw, Kind: KindRatio}
}

// DRAMPct constructs a DRAM throughput hardware counter percentage measurement (dram-pct).
func DRAMPct(v float64) Measurement {
	return Measurement{Unit: UnitDRAMPct, Value: Float64(v), Basis: BasisRaw, Kind: KindRatio}
}

// L2HitPct constructs an L2 cache hit-rate percentage measurement (l2-hit-pct).
func L2HitPct(v float64) Measurement {
	return Measurement{Unit: UnitL2HitPct, Value: Float64(v), Basis: BasisRaw, Kind: KindRatio}
}

// MaxErr constructs a maximum numerical parity error measurement (max-err).
func MaxErr(v float64) Measurement {
	return Measurement{Unit: UnitMaxErr, Value: Float64(v), Basis: BasisRaw, Kind: KindRatio}
}

// SpeedupPct constructs a signed relative speedup percentage measurement (speedup-pct).
// Positive values indicate speedup; negative values indicate regression.
func SpeedupPct(v float64) Measurement {
	return Measurement{Unit: UnitSpeedupPct, Value: Float64(v), Basis: BasisRaw, Kind: KindDelta}
}

// KernelMetrics holds optional GPU kernel roofline, occupancy, SM resource,
// and hardware counter measurements. Nil pointers represent unmeasured values
// and are omitted rather than fabricated as zero.
type KernelMetrics struct {
	// Roofline metrics.
	TFLOPS      *float64 `json:"tflops,omitempty"`
	GBPerSec    *float64 `json:"gb_per_s,omitempty"`
	PctRoofline *float64 `json:"pct_roofline,omitempty"`

	// Occupancy and SM resource metrics.
	BlocksPerSM   *float64 `json:"blocks_per_sm,omitempty"`
	OccupancyPct  *float64 `json:"occ_pct,omitempty"`
	WaveEffPct    *float64 `json:"wave_eff_pct,omitempty"`
	RegsPerThread *float64 `json:"regs_per_thread,omitempty"`
	SmemBytes     *float64 `json:"smem_bytes,omitempty"`
	TMEMCols      *float64 `json:"tmem_cols,omitempty"`

	// Hardware counter metrics.
	SMBusyPct *float64 `json:"sm_busy_pct,omitempty"`
	DRAMPct   *float64 `json:"dram_pct,omitempty"`
	L2HitPct  *float64 `json:"l2_hit_pct,omitempty"`
}

// IsEmpty reports whether all optional metric pointers are nil.
func (k KernelMetrics) IsEmpty() bool {
	return k.TFLOPS == nil &&
		k.GBPerSec == nil &&
		k.PctRoofline == nil &&
		k.BlocksPerSM == nil &&
		k.OccupancyPct == nil &&
		k.WaveEffPct == nil &&
		k.RegsPerThread == nil &&
		k.SmemBytes == nil &&
		k.TMEMCols == nil &&
		k.SMBusyPct == nil &&
		k.DRAMPct == nil &&
		k.L2HitPct == nil
}

// Merge returns a copy of k with any nil fields populated from non-nil fields
// in fallback. Existing non-nil fields in k are preserved.
func (k KernelMetrics) Merge(fallback KernelMetrics) KernelMetrics {
	if k.TFLOPS == nil {
		k.TFLOPS = cloneFloatPtr(fallback.TFLOPS)
	}
	if k.GBPerSec == nil {
		k.GBPerSec = cloneFloatPtr(fallback.GBPerSec)
	}
	if k.PctRoofline == nil {
		k.PctRoofline = cloneFloatPtr(fallback.PctRoofline)
	}
	if k.BlocksPerSM == nil {
		k.BlocksPerSM = cloneFloatPtr(fallback.BlocksPerSM)
	}
	if k.OccupancyPct == nil {
		k.OccupancyPct = cloneFloatPtr(fallback.OccupancyPct)
	}
	if k.WaveEffPct == nil {
		k.WaveEffPct = cloneFloatPtr(fallback.WaveEffPct)
	}
	if k.RegsPerThread == nil {
		k.RegsPerThread = cloneFloatPtr(fallback.RegsPerThread)
	}
	if k.SmemBytes == nil {
		k.SmemBytes = cloneFloatPtr(fallback.SmemBytes)
	}
	if k.TMEMCols == nil {
		k.TMEMCols = cloneFloatPtr(fallback.TMEMCols)
	}
	if k.SMBusyPct == nil {
		k.SMBusyPct = cloneFloatPtr(fallback.SMBusyPct)
	}
	if k.DRAMPct == nil {
		k.DRAMPct = cloneFloatPtr(fallback.DRAMPct)
	}
	if k.L2HitPct == nil {
		k.L2HitPct = cloneFloatPtr(fallback.L2HitPct)
	}
	return k
}

// Measurements converts all non-nil fields of k into canonical Measurements in
// deterministic column order. Nil pointers are omitted; non-nil invalid values
// (such as NaN, Inf, negative counts, or out-of-range percentages) are retained
// so Write rejects them strictly.
func (k KernelMetrics) Measurements() []Measurement {
	var out []Measurement
	if k.TFLOPS != nil {
		out = append(out, TFLOPS(*k.TFLOPS))
	}
	if k.GBPerSec != nil {
		out = append(out, GBPerSec(*k.GBPerSec))
	}
	if k.PctRoofline != nil {
		out = append(out, PctRoofline(*k.PctRoofline))
	}
	if k.BlocksPerSM != nil {
		out = append(out, BlocksPerSM(*k.BlocksPerSM))
	}
	if k.OccupancyPct != nil {
		out = append(out, OccupancyPct(*k.OccupancyPct))
	}
	if k.WaveEffPct != nil {
		out = append(out, WaveEffPct(*k.WaveEffPct))
	}
	if k.RegsPerThread != nil {
		out = append(out, RegsPerThread(*k.RegsPerThread))
	}
	if k.SmemBytes != nil {
		out = append(out, SmemBytes(*k.SmemBytes))
	}
	if k.TMEMCols != nil {
		out = append(out, TMEMCols(*k.TMEMCols))
	}
	if k.SMBusyPct != nil {
		out = append(out, SMBusyPct(*k.SMBusyPct))
	}
	if k.DRAMPct != nil {
		out = append(out, DRAMPct(*k.DRAMPct))
	}
	if k.L2HitPct != nil {
		out = append(out, L2HitPct(*k.L2HitPct))
	}
	return out
}

func cloneFloatPtr(p *float64) *float64 {
	if p == nil {
		return nil
	}
	v := *p
	return &v
}
