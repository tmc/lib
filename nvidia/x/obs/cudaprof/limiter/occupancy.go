package limiter

import (
	"errors"
	"fmt"
	"math"
	"strings"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// OccupancyFlag names a launch-geometry or occupancy anomaly detected for a
// kernel.
type OccupancyFlag string

const (
	// FlagRegisterSpills fires when LocalSpillBytes > 0.
	FlagRegisterSpills OccupancyFlag = "register_spills"

	// FlagUnderfilledGrid fires when total CTAs < SMs (SMs sit idle even on
	// the first wave).
	FlagUnderfilledGrid OccupancyFlag = "underfilled_grid"

	// FlagSevereTailEffect fires when TailEfficiency < 0.80 (the final
	// partial wave leaves a substantial fraction of SM wave capacity idle).
	FlagSevereTailEffect OccupancyFlag = "severe_tail_effect"

	// FlagLowAchievedOccupancy fires when measured achieved occupancy is less
	// than half of theoretical occupancy.
	FlagLowAchievedOccupancy OccupancyFlag = "low_achieved_occupancy"
)

// OccupancyInput describes the static launch geometry, resource footprint,
// and optional CUPTI occupancy counters for one kernel.
type OccupancyInput struct {
	Kernel string `json:"kernel"`
	Launch Launch `json:"launch"`

	// LocalSpillBytes is the per-thread local memory (register spill) size in
	// bytes, from driver.FuncAttributeLocalSizeBytes or ptxas.
	LocalSpillBytes int `json:"local_spill_bytes,omitempty"`

	// ResidentBlocksPerSM is the maximum concurrent blocks per SM for this
	// kernel and launch configuration.
	ResidentBlocksPerSM int `json:"resident_blocks_per_sm,omitempty"`

	// MaxWarpsPerSM is the hardware warp-slot limit per SM (for example 48
	// on Blackwell sm_120/sm_121 or 64 on Hopper/Ampere). Defaults to 48 when
	// <= 0 and theoretical occupancy is computed from ResidentBlocksPerSM.
	MaxWarpsPerSM int `json:"max_warps_per_sm,omitempty"`

	// WarpSize is threads per warp (defaults to 32).
	WarpSize int `json:"warp_size,omitempty"`

	// Metrics holds optional CUPTI occupancy counters
	// (sm__warps_active.avg.pct_of_peak_sustained_active,
	// sm__maximum_warps_per_active_cycle_pct).
	Metrics map[string]float64 `json:"metrics,omitempty"`
}

// OccupancyReport summarizes per-kernel wave structure, tail efficiency,
// resource usage, register spills, and theoretical vs achieved occupancy.
type OccupancyReport struct {
	Kernel                  string          `json:"kernel"`
	CTAs                    int             `json:"ctas"`
	ThreadsPerCTA           int             `json:"threads_per_cta"`
	SMs                     int             `json:"sms"`
	RegistersPerThread      int             `json:"registers_per_thread"`
	SharedBytes             int             `json:"shared_bytes"`
	LocalSpillBytes         int             `json:"local_spill_bytes"`
	HasSpills               bool            `json:"has_spills"`
	ResidentBlocksPerSM     int             `json:"resident_blocks_per_sm"`
	CapacityPerWave         int             `json:"capacity_per_wave"`
	Waves                   float64         `json:"waves"`
	FullWaves               int             `json:"full_waves"`
	TailBlocks              int             `json:"tail_blocks"`
	TailEfficiency          float64         `json:"tail_efficiency"`
	IdleSMsInTail           int             `json:"idle_sms_in_tail"`
	TheoreticalOccupancyPct float64         `json:"theoretical_occupancy_pct"`
	AchievedOccupancyPct    float64         `json:"achieved_occupancy_pct"`
	OccupancyGapPct         float64         `json:"occupancy_gap_pct"`
	Flags                   []OccupancyFlag `json:"flags,omitempty"`
}

// Pass reports whether no occupancy/grid anomaly flags were raised.
func (r *OccupancyReport) Pass() bool {
	return r != nil && len(r.Flags) == 0
}

// AnalyzeOccupancy computes wave/tail geometry, spill status, and theoretical
// vs achieved occupancy for a kernel launch.
func AnalyzeOccupancy(in OccupancyInput) (*OccupancyReport, error) {
	if strings.TrimSpace(in.Kernel) == "" {
		return nil, errors.New("occupancy: empty kernel name")
	}
	ctas := in.Launch.CTAs()
	threads := in.Launch.Threads()
	if ctas <= 0 || threads <= 0 {
		return nil, fmt.Errorf("occupancy %s: invalid grid=%v block=%v", in.Kernel, in.Launch.Grid, in.Launch.Block)
	}
	if in.Launch.SMs <= 0 {
		return nil, fmt.Errorf("occupancy %s: SMs must be > 0, got %d", in.Kernel, in.Launch.SMs)
	}
	if in.LocalSpillBytes < 0 {
		return nil, fmt.Errorf("occupancy %s: negative local_spill_bytes %d", in.Kernel, in.LocalSpillBytes)
	}
	warpSize := in.WarpSize
	if warpSize <= 0 {
		warpSize = 32
	}
	maxWarps := in.MaxWarpsPerSM
	if maxWarps <= 0 {
		maxWarps = 48
	}

	rep := &OccupancyReport{
		Kernel:                  in.Kernel,
		CTAs:                    ctas,
		ThreadsPerCTA:           threads,
		SMs:                     in.Launch.SMs,
		RegistersPerThread:      in.Launch.RegistersPerThread,
		SharedBytes:             in.Launch.SharedBytes,
		LocalSpillBytes:         in.LocalSpillBytes,
		HasSpills:               in.LocalSpillBytes > 0,
		ResidentBlocksPerSM:     in.ResidentBlocksPerSM,
		TheoreticalOccupancyPct: -1,
		AchievedOccupancyPct:    -1,
		OccupancyGapPct:         -1,
	}

	if rep.HasSpills {
		rep.Flags = append(rep.Flags, FlagRegisterSpills)
	}
	if ctas < in.Launch.SMs {
		rep.Flags = append(rep.Flags, FlagUnderfilledGrid)
	}

	if in.ResidentBlocksPerSM > 0 {
		capWave := in.Launch.SMs * in.ResidentBlocksPerSM
		rep.CapacityPerWave = capWave
		rep.Waves = float64(ctas) / float64(capWave)
		rep.FullWaves = ctas / capWave
		rep.TailBlocks = ctas % capWave
		ceilWaves := math.Ceil(rep.Waves)
		if ceilWaves > 0 {
			rep.TailEfficiency = rep.Waves / ceilWaves
		}
		if rep.TailBlocks > 0 && rep.TailBlocks < in.Launch.SMs {
			rep.IdleSMsInTail = in.Launch.SMs - rep.TailBlocks
		}
		if rep.TailEfficiency < 0.80 {
			rep.Flags = append(rep.Flags, FlagSevereTailEffect)
		}

		warpsPerCTA := (threads + warpSize - 1) / warpSize
		theo := 100.0 * float64(in.ResidentBlocksPerSM*warpsPerCTA) / float64(maxWarps)
		if theo > 100.0 {
			theo = 100.0
		}
		rep.TheoreticalOccupancyPct = theo
	}

	if v, ok := in.Metrics[theoreticalMetric]; ok && !math.IsNaN(v) && v >= 0 {
		rep.TheoreticalOccupancyPct = v
	}
	if v, ok := in.Metrics[occupancyMetric]; ok && !math.IsNaN(v) && v >= 0 {
		rep.AchievedOccupancyPct = v
	}
	if rep.TheoreticalOccupancyPct >= 0 && rep.AchievedOccupancyPct >= 0 {
		rep.OccupancyGapPct = rep.TheoreticalOccupancyPct - rep.AchievedOccupancyPct
		if rep.TheoreticalOccupancyPct > 0 && rep.AchievedOccupancyPct < 0.5*rep.TheoreticalOccupancyPct {
			rep.Flags = append(rep.Flags, FlagLowAchievedOccupancy)
		}
	}

	return rep, nil
}

// KernelResources holds hardware resource attributes queried from the CUDA
// driver for a compiled kernel function.
type KernelResources struct {
	RegistersPerThread  int
	StaticSharedBytes   int
	LocalSpillBytes     int
	ResidentBlocksPerSM int
	SMs                 int
	MaxWarpsPerSM       int
	WarpSize            int
}

// InspectKernelOccupancy queries the CUDA driver on dev for fn's register
// count, static shared memory, local spill bytes, and maximum resident blocks
// per SM for the given blockThreads and dynamicSharedBytes.
func InspectKernelOccupancy(dev *cuda.Device, fn driver.Function, blockThreads, dynamicSharedBytes int) (KernelResources, error) {
	if dev == nil {
		return KernelResources{}, errors.New("occupancy: nil cuda device")
	}
	if blockThreads <= 0 {
		return KernelResources{}, fmt.Errorf("occupancy: blockThreads must be > 0, got %d", blockThreads)
	}
	if dynamicSharedBytes < 0 {
		return KernelResources{}, fmt.Errorf("occupancy: negative dynamicSharedBytes %d", dynamicSharedBytes)
	}
	sms, err := dev.Attribute(driver.DevAttrMultiprocessorCount)
	if err != nil {
		return KernelResources{}, fmt.Errorf("occupancy: sm count: %w", err)
	}
	maxThreadsSM, err := dev.Attribute(driver.DevAttrMaxThreadsPerMultiprocessor)
	if err != nil {
		return KernelResources{}, fmt.Errorf("occupancy: max threads per sm: %w", err)
	}
	warpSize, err := dev.Attribute(driver.DevAttrWarpSize)
	if err != nil || warpSize <= 0 {
		warpSize = 32
	}

	var res KernelResources
	res.SMs = sms
	res.WarpSize = warpSize
	res.MaxWarpsPerSM = maxThreadsSM / warpSize

	err = dev.WithContext(func() error {
		regs, e := fn.Attribute(driver.FuncAttributeNumRegs)
		if e != nil {
			return fmt.Errorf("num regs: %w", e)
		}
		smem, e := fn.Attribute(driver.FuncAttributeSharedSizeBytes)
		if e != nil {
			return fmt.Errorf("shared size: %w", e)
		}
		local, e := fn.Attribute(driver.FuncAttributeLocalSizeBytes)
		if e != nil {
			return fmt.Errorf("local size: %w", e)
		}
		active, e := fn.MaxActiveBlocksPerMultiprocessorWithFlags(
			int32(blockThreads), uint(dynamicSharedBytes), driver.OccupancyDefault)
		if e != nil {
			return fmt.Errorf("max active blocks: %w", e)
		}
		res.RegistersPerThread = int(regs)
		res.StaticSharedBytes = int(smem)
		res.LocalSpillBytes = int(local)
		res.ResidentBlocksPerSM = int(active)
		return nil
	})
	if err != nil {
		return KernelResources{}, fmt.Errorf("occupancy: inspect kernel: %w", err)
	}
	return res, nil
}
