package sass

import (
	"fmt"
	"math"
)

// LimitingFactor constants identify which hardware constraint determines theoretical occupancy.
const (
	LimitRegisters    = "registers"
	LimitSharedMemory = "shared_memory"
	LimitBlockSize    = "block_size"
	LimitBlocks       = "blocks"
	LimitTensorMemory = "tensor_memory"
	LimitCluster      = "cluster"
	LimitNone         = "none"
)

// OccupancyReport records theoretical occupancy and hardware bottleneck analysis for a kernel configuration.
type OccupancyReport struct {
	Available         bool    // Numeric fields are usable only when true
	UnavailableReason string  // Why compiled metadata prevents a calculation
	Architecture      string  // Target GPU architecture (e.g. "sm_90", "sm_121")
	TheoreticalWarps  int     // Theoretical active warps per SM
	MaxWarps          int     // Architecture maximum warps per SM
	Occupancy         float64 // Theoretical occupancy ratio [0.0, 1.0]
	ActiveBlocks      int     // Resident thread blocks (CTAs) per SM
	LimitingFactor    string  // Primary bottleneck: one of the Limit constants
	BlockLimit        int     // Ceiling imposed by max blocks per SM
	WarpLimit         int     // Ceiling imposed by max warps per SM
	RegLimit          int     // Ceiling imposed by register file capacity
	SmemLimit         int     // Ceiling imposed by shared memory capacity
	TMEMLimit         int     // Ceiling imposed by Tensor Memory columns
}

// Calculate determines theoretical occupancy on the named GPU architecture.
func (k KernelResource) Calculate(arch string, threadsPerBlock, dynamicSmemBytes int) (OccupancyReport, error) {
	if !k.RegisterAllocation.available() {
		return OccupancyReport{}, fmt.Errorf("cudaoccupancy: register allocation unavailable for %q", k.Name)
	}
	dev, err := LookupDevice(arch)
	if err != nil {
		return OccupancyReport{}, err
	}
	rep := k.CalculateDevice(dev, threadsPerBlock, dynamicSmemBytes)
	if !rep.Available {
		return OccupancyReport{}, fmt.Errorf("cudaoccupancy: %s", rep.UnavailableReason)
	}
	return rep, nil
}

// CalculateDevice determines theoretical occupancy on a specific device specification.
// Its SM90 register bound accounts for four register sub-partitions. This static
// model does not establish runtime placement, dynamic register redistribution,
// or achieved occupancy.
func (k KernelResource) CalculateDevice(dev DeviceProperties, threadsPerBlock, dynamicSmemBytes int) OccupancyReport {
	rep := OccupancyReport{
		Available:    true,
		Architecture: dev.Architecture,
		MaxWarps:     dev.MaxWarpsPerSM,
		BlockLimit:   dev.MaxBlocksPerSM,
	}

	if k.Registers < 0 || k.StaticSharedMem < 0 || dynamicSmemBytes < 0 || k.StaticSharedMem > math.MaxInt-dynamicSmemBytes {
		rep.Available = false
		rep.UnavailableReason = "negative or overflowing resource allocation"
		return rep
	}

	if !k.RegisterAllocation.available() {
		rep.Available = false
		rep.UnavailableReason = "register allocation metadata unavailable"
		return rep
	}

	if threadsPerBlock <= 0 || threadsPerBlock > dev.MaxThreadsPerBlock {
		rep.LimitingFactor = LimitBlockSize
		return rep
	}

	if (dev.Architecture == "sm_90" || dev.Architecture == "sm_90a") && k.Registers > 256 {
		rep.Available = false
		rep.UnavailableReason = "SM90 register count exceeds supported static allocation range"
		return rep
	}

	warpsPerBlock := (threadsPerBlock + dev.WarpSize - 1) / dev.WarpSize
	rep.WarpLimit = dev.MaxWarpsPerSM / warpsPerBlock

	// Register allocation ceiling
	rep.RegLimit = dev.MaxBlocksPerSM
	if k.Registers > 0 {
		regsPerWarp := roundUp(k.Registers*dev.WarpSize, dev.RegAllocationUnit)
		regsPerBlock := warpsPerBlock * regsPerWarp
		if regsPerBlock > 0 {
			rep.RegLimit = dev.MaxRegistersPerSM / regsPerBlock
			if dev.Architecture == "sm_90" || dev.Architecture == "sm_90a" {
				// Each SM90 sub-partition must fit whole allocated warps.
				// Pooling leftover registers across partitions overstates capacity.
				warpSlots := (dev.MaxRegistersPerSM / 4 / regsPerWarp) * 4
				rep.RegLimit = warpSlots / warpsPerBlock
			}
		}
	}

	// Shared memory allocation ceiling
	rep.SmemLimit = dev.MaxBlocksPerSM
	totalSmem := k.StaticSharedMem + dynamicSmemBytes
	if totalSmem > 0 {
		alignedSmem := roundUp(totalSmem, dev.SmemAllocationUnit)
		maxBlockSmem := dev.MaxSharedMemoryOptin
		if maxBlockSmem == 0 {
			maxBlockSmem = dev.MaxSharedMemoryPerBlock
		}
		if alignedSmem > maxBlockSmem {
			rep.SmemLimit = 0
			rep.LimitingFactor = LimitSharedMemory
			return rep
		}
		rep.SmemLimit = dev.MaxSharedMemoryPerSM / alignedSmem
	}

	// Tensor Memory ceiling. A CTA that allocates columns on a device
	// without TMEM cannot launch at all.
	rep.TMEMLimit = dev.MaxBlocksPerSM
	if k.TMEMColumns > 0 {
		if k.TMEMColumns > dev.TMEMColumnsPerSM {
			rep.TMEMLimit = 0
			rep.LimitingFactor = LimitTensorMemory
			return rep
		}
		rep.TMEMLimit = dev.TMEMColumnsPerSM / k.TMEMColumns
	}

	// A cluster larger than the device allows, or a CTA pair without an
	// even cluster to pair in, does not launch.
	if k.ClusterSize > 1 && k.ClusterSize > dev.MaxClusterSize ||
		k.CTAPair && (k.ClusterSize < 2 || k.ClusterSize%2 != 0) {
		rep.LimitingFactor = LimitCluster
		return rep
	}

	activeBlocks := min(rep.BlockLimit, min(rep.WarpLimit, min(rep.RegLimit, min(rep.SmemLimit, rep.TMEMLimit))))
	rep.ActiveBlocks = activeBlocks
	rep.TheoreticalWarps = activeBlocks * warpsPerBlock
	if dev.MaxWarpsPerSM > 0 {
		rep.Occupancy = float64(rep.TheoreticalWarps) / float64(dev.MaxWarpsPerSM)
	}

	// Determine primary limiting factor
	switch {
	case rep.TheoreticalWarps == dev.MaxWarpsPerSM && dev.MaxWarpsPerSM > 0:
		rep.LimitingFactor = LimitNone
	case activeBlocks == rep.TMEMLimit && rep.TMEMLimit < rep.WarpLimit && rep.TMEMLimit < rep.RegLimit && rep.TMEMLimit < rep.SmemLimit && rep.TMEMLimit < rep.BlockLimit:
		rep.LimitingFactor = LimitTensorMemory
	case activeBlocks == rep.SmemLimit && rep.SmemLimit < rep.WarpLimit && rep.SmemLimit < rep.RegLimit && rep.SmemLimit < rep.BlockLimit:
		rep.LimitingFactor = LimitSharedMemory
	case activeBlocks == rep.RegLimit && rep.RegLimit < rep.WarpLimit && rep.RegLimit < rep.BlockLimit:
		rep.LimitingFactor = LimitRegisters
	case activeBlocks == rep.WarpLimit && rep.WarpLimit < rep.BlockLimit:
		rep.LimitingFactor = LimitBlockSize
	case activeBlocks == rep.BlockLimit && rep.TheoreticalWarps < dev.MaxWarpsPerSM:
		rep.LimitingFactor = LimitBlocks
	default:
		if rep.WarpLimit <= rep.BlockLimit {
			rep.LimitingFactor = LimitBlockSize
		} else {
			rep.LimitingFactor = LimitBlocks
		}
	}

	return rep
}

// String returns a concise human-readable summary of the occupancy report.
func (r OccupancyReport) String() string {
	if !r.Available {
		reason := r.UnavailableReason
		if reason == "" {
			reason = "resource metadata unavailable"
		}
		return fmt.Sprintf("%s: unavailable: %s", r.Architecture, reason)
	}
	return fmt.Sprintf("%s: %d/%d warps (%.1f%%, %d blocks/SM) limited by %s",
		r.Architecture, r.TheoreticalWarps, r.MaxWarps, r.Occupancy*100, r.ActiveBlocks, r.LimitingFactor)
}

// Evidence joins compiled static resource usage with a requested launch geometry.
// It serves as an explanatory bound and diagnostic aid, not an optimizer recommendation.
type Evidence struct {
	Kernel          string
	Registers       int
	StaticShared    int
	DynamicShared   int
	LocalMemory     int // Local stack frame bytes per thread from EIATTR_FRAME_SIZE
	ThreadsPerBlock int
	Occupancy       OccupancyReport
}

// Evidence computes the theoretical occupancy report for the named architecture
// and returns Evidence combining the compiled resource usage and occupancy.
func (k KernelResource) Evidence(arch string, threadsPerBlock, dynamicSmemBytes int) (Evidence, error) {
	rep, err := k.Calculate(arch, threadsPerBlock, dynamicSmemBytes)
	if err != nil {
		return Evidence{}, err
	}
	return Evidence{
		Kernel:          k.Name,
		Registers:       k.Registers,
		StaticShared:    k.StaticSharedMem,
		DynamicShared:   dynamicSmemBytes,
		LocalMemory:     k.StackFrameBytes,
		ThreadsPerBlock: threadsPerBlock,
		Occupancy:       rep,
	}, nil
}

// EvidenceDevice computes the theoretical occupancy report for a specific device
// and returns Evidence.
func (k KernelResource) EvidenceDevice(dev DeviceProperties, threadsPerBlock, dynamicSmemBytes int) Evidence {
	rep := k.CalculateDevice(dev, threadsPerBlock, dynamicSmemBytes)
	return Evidence{
		Kernel:          k.Name,
		Registers:       k.Registers,
		StaticShared:    k.StaticSharedMem,
		DynamicShared:   dynamicSmemBytes,
		LocalMemory:     k.StackFrameBytes,
		ThreadsPerBlock: threadsPerBlock,
		Occupancy:       rep,
	}
}

func roundUp(x, unit int) int {
	if unit <= 0 {
		return x
	}
	return ((x + unit - 1) / unit) * unit
}
