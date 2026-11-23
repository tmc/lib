package advise

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func auditCUBINResourceOccupancy(cap *obsprofcore.Capture, report *Report, infos []kernelResource, launchesByKernel map[string]launchRecord, math map[string]floatMath, tmem map[string]tensorMemory) {
	if cap == nil || len(infos) == 0 {
		return
	}
	auditCUBINResourceOccupancyWithPTX(cap, report, infos, launchesByKernel, math, tmem, readPTX(cap))
}

// auditCUBINResourceOccupancyWithPTX shares the invocation-local completed parse.
func auditCUBINResourceOccupancyWithPTX(cap *obsprofcore.Capture, report *Report, infos []kernelResource, launchesByKernel map[string]launchRecord, math map[string]floatMath, tmem map[string]tensorMemory, ptx parsedPTX) {
	auditCUBINResourceOccupancyWithDisasm(cap, report, infos, launchesByKernel, math, tmem, ptx, nil)
}

func auditCUBINResourceOccupancyWithDisasm(cap *obsprofcore.Capture, report *Report, infos []kernelResource, launchesByKernel map[string]launchRecord, math map[string]floatMath, tmem map[string]tensorMemory, ptx parsedPTX, disasm *sass.Disassembly) map[string]int {
	if cap == nil || len(infos) == 0 {
		return nil
	}

	arch := archFromParsedPTX(cap, ptx)
	dev, deviceErr := sass.LookupDevice(arch)

	dynamic := dynamicSharedByKernel(cap.Profile)
	counts := make(map[string]int)
	for _, k := range infos {
		counts[k.Name]++
	}
	activeBlocks := make(map[string]int, len(infos))
	for _, k := range infos {
		threadsPerBlock := 128
		assumed := ""
		blockBasis := "assumed default; actual block geometry unknown"
		if l, ok := launchesByKernel[k.Name]; ok && l.BlockThreads > 0 {
			threadsPerBlock = l.BlockThreads
			blockBasis = "recorded launch"
		} else if k.ReqNTID[0] > 0 {
			threadsPerBlock = k.ReqNTID[0] * max(1, k.ReqNTID[1]) * max(1, k.ReqNTID[2])
			blockBasis = "CUBIN required dimensions"
		} else {
			assumed = "; no launch or .reqntid records the block size, so 128 threads assumed"
		}

		// 1. Stack frame size (EIATTR_FRAME_SIZE)
		if k.FrameSizeBytes > 0 {
			report.Items = append(report.Items, Item{
				Rule:                 "frame-size",
				Severity:             SeverityContext,
				Category:             CategoryRegisterPressure,
				EvidenceLevel:        EvidenceObserved,
				NoRuntimeAttribution: true,
				Location:             Location{Kernel: k.Name, Module: k.module},
				Finding: fmt.Sprintf("Kernel %q allocates %d bytes of local stack frame per thread in CUBIN ELF (EIATTR_FRAME_SIZE). Static frame allocation alone does not establish register spilling, executed local-memory traffic or latency cost.",
					k.Name, k.FrameSizeBytes),
				ActionableRecommendation: "Inspect compiler spill diagnostics and source-correlated local-memory instructions. Measure dynamic local reads and writes for the same kernel and case before attributing cost or choosing a register, stack-array or math-mode change.",
				NextMeasurement:          "inspect ptxas spill-load/store diagnostics; collect source-bound dynamic local-load and local-store traffic, then compare matched-case timing",
			})
		}

		// 2. Compiler register limit (EIATTR_MAXREG_COUNT)
		if k.MaxRegCount > 0 && k.Registers >= k.MaxRegCount {
			report.Items = append(report.Items, Item{
				Rule:          "maxreg",
				Severity:      SeverityCost,
				Category:      CategoryRegisterPressure,
				EvidenceLevel: EvidenceObserved,
				Location:      Location{Kernel: k.Name, Module: k.module},
				Finding: fmt.Sprintf("Kernel %q reached the compiler register limit of %d GPRs (EIATTR_MAXREG_COUNT), which may force register spilling or sub-optimal instruction scheduling",
					k.Name, k.MaxRegCount),
				ActionableRecommendation: "Raise compiler register budget (-maxrregcount) or restructure compute loops to reduce register demand.",
				NextMeasurement:          "inspect SASS for spills or verify -maxrregcount with cuobjdump -res-usage",
			})
		}

		// 3. Analytical occupancy & hardware limiting factor
		// Unknown hardware cannot borrow another architecture's resource limits.
		if deviceErr != nil {
			continue
		}
		tm := tmem[k.Name]
		kRes := sass.KernelResource{
			Registers:       k.Registers,
			StaticSharedMem: k.SharedMemBytes,
			TMEMColumns:     tm.columns,
			ClusterSize:     tm.cluster,
			// A pair is checked against the cluster only when the PTX
			// records one; a cluster set at launch is not in the code.
			CTAPair: tm.pair && tm.cluster > 0,
		}
		dyn, known := dynamic[k.Name]
		if counts[k.Name] != 1 {
			dyn, known = 0, false
		}
		rep := kRes.CalculateDevice(dev, threadsPerBlock, dyn)
		if rep.ActiveBlocks > 0 {
			activeBlocks[k.Name] = rep.ActiveBlocks
		}
		if rep.Occupancy < 1.0 {
			warpsPerBlock := (threadsPerBlock + dev.WarpSize - 1) / dev.WarpSize
			if warpsPerBlock <= 0 {
				warpsPerBlock = 1
			}

			finding := fmt.Sprintf("Microarchitecture theoretical occupancy on %s for kernel %q is %.1f%% (%d/%d active warps, %d blocks/SM) constrained by %s (limits: %d blocks from registers, %d from smem, %d from block count, %d from block size)",
				dev.Architecture, k.Name, rep.Occupancy*100, rep.TheoreticalWarps, rep.MaxWarps, rep.ActiveBlocks, rep.LimitingFactor, rep.RegLimit, rep.SmemLimit, rep.BlockLimit, rep.WarpLimit)
			if tm.columns > 0 {
				finding += fmt.Sprintf(", %d from %d TMEM columns", rep.TMEMLimit, tm.columns)
			}
			finding += assumed
			model, inputs := "static-resource model", "same known static inputs"
			if known {
				model, inputs = "launch resource model", "same recorded dynamic shared allocation"
				finding += fmt.Sprintf(" Conditional launch model: %d threads/block (%s); recorded dynamic shared memory is %d bytes/block. This is theoretical residency.", threadsPerBlock, blockBasis, dyn)
			} else {
				finding += fmt.Sprintf(" Conditional static-resource model: %d threads/block (%s); dynamic shared memory is unknown and excluded. This is not achieved or complete launch residency.", threadsPerBlock, blockBasis)
			}

			var rec string
			switch rep.LimitingFactor {
			case sass.LimitRegisters:
				targetBlocks := rep.ActiveBlocks + 1
				regsPerBlockTarget := dev.MaxRegistersPerSM / targetBlocks
				regsPerWarpTarget := regsPerBlockTarget / warpsPerBlock
				regsPerWarpTarget -= regsPerWarpTarget % dev.RegAllocationUnit
				maxRegsTarget := regsPerWarpTarget / dev.WarpSize
				candidate := kRes
				candidate.Registers = maxRegsTarget
				next := candidate.CalculateDevice(dev, threadsPerBlock, dyn)
				rec = fmt.Sprintf("Register file capacity (%d regs/SM) limits residency to %d blocks/SM in this %s. ", dev.MaxRegistersPerSM, rep.ActiveBlocks, model)
				if next.ActiveBlocks < targetBlocks {
					rec += fmt.Sprintf("Reducing registers from %d to <=%d GPRs still models %d blocks/SM: other known resource limits prevent %d blocks/SM (registers %d, smem %d, block count %d, block size %d). Register reduction alone is insufficient in this model.",
						k.Registers, maxRegsTarget, next.ActiveBlocks, targetBlocks, next.RegLimit, next.SmemLimit, next.BlockLimit, next.WarpLimit)
				} else {
					rec += fmt.Sprintf("Reducing registers from %d to <=%d GPRs could model %d blocks/SM (%d warps, %.1f%% occupancy) with the %s. Test with __launch_bounds__ or -maxrregcount=%d.",
						k.Registers, maxRegsTarget, next.ActiveBlocks, next.TheoreticalWarps, next.Occupancy*100, inputs, maxRegsTarget)
				}
				rec += " Verify actual block geometry, dynamic shared bytes and sufficient grid work before using this residency target." + occupancyCaveat
			case sass.LimitSharedMemory:
				if known {
					rec = fmt.Sprintf("Shared memory (%d static and %d dynamic bytes/block) limits modeled residency to %d blocks/SM. Reduce the total allocation and measure the effect.", k.SharedMemBytes, dyn, rep.ActiveBlocks) + occupancyCaveat
					break
				}
				rec = fmt.Sprintf("Static shared memory (%d bytes/block) limits residency to %d blocks/SM on %s (%d bytes/SM). A higher-residency target also depends on registers, block geometry and unknown dynamic shared memory; moving static allocation to dynamic does not itself free SM capacity.",
					k.SharedMemBytes, rep.ActiveBlocks, dev.Architecture, dev.MaxSharedMemoryPerSM) + occupancyCaveat
			case sass.LimitBlocks:
				rec = fmt.Sprintf("Maximum thread blocks per SM (%d on %s) limits occupancy because block size (%d threads) is small. Restructure thread block geometry to >=128 or 256 threads to reach higher occupancy.",
					dev.MaxBlocksPerSM, dev.Architecture, threadsPerBlock) + occupancyCaveat
			case sass.LimitTensorMemory:
				rec = fmt.Sprintf("Tensor Memory (%d columns/SM on %s) limits residency: each CTA allocates %d columns with tcgen05.alloc, so %d CTAs fit. Allocate fewer columns per CTA (a smaller accumulator tile, or one allocation shared by a CTA pair) to allow more.",
					dev.TMEMColumnsPerSM, dev.Architecture, tm.columns, rep.ActiveBlocks) + occupancyCaveat
			case sass.LimitCluster:
				rec = fmt.Sprintf("The kernel's cluster (%d CTAs, cta_group::2 %v) does not fit %s, whose largest cluster is %d CTAs and whose CTA pairs need an even cluster: it cannot launch as compiled.", tm.cluster, tm.pair, dev.Architecture, dev.MaxClusterSize)
			case sass.LimitBlockSize:
				rec = blockSizeAdvice(dev, kRes, threadsPerBlock, dyn, rep)
			default:
				rec = "Tune thread block dimensions and resource consumption to maximize concurrent warp execution." + occupancyCaveat
			}

			report.Items = append(report.Items, Item{
				Rule:                     "occupancy",
				NoRuntimeAttribution:     true,
				Severity:                 SeverityContext,
				Category:                 CategoryRegisterPressure,
				EvidenceLevel:            EvidenceSuspected,
				Location:                 Location{Kernel: k.Name, Module: k.module},
				Finding:                  finding,
				ActionableRecommendation: rec,
				NextMeasurement:          "record actual block geometry and dynamic shared bytes, then measure sm__warps_active.avg.pct_of_peak_sustained_active and A/B wall-clock timing",
			})
		}
	}
	return activeBlocks
}

// blockSizeAdvice returns the recommendation for a kernel whose block size
// limits residency. A block over the device's limit cannot launch. A block
// within it limits residency through the warps an SM holds: blocks are
// resident whole, so the warps left over after the last one stay empty.
func blockSizeAdvice(dev sass.DeviceProperties, k sass.KernelResource, threads, dynamic int, rep sass.OccupancyReport) string {
	if threads <= 0 || threads > dev.MaxThreadsPerBlock {
		return fmt.Sprintf("Restructure thread block geometry to fit within the hardware block size limit (<= %d threads per block): %d threads per block cannot launch.", dev.MaxThreadsPerBlock, threads)
	}
	warps := (threads + dev.WarpSize - 1) / dev.WarpSize
	rec := fmt.Sprintf("%d threads/block is within the %d-thread limit of %s. Blocks are resident whole: a block takes %d warps, so the model fills %d of an SM's %d warps.",
		threads, dev.MaxThreadsPerBlock, dev.Architecture, warps, rep.TheoreticalWarps, dev.MaxWarpsPerSM)
	// Try every smaller block, largest first: one that does not divide the
	// SM's warps can still hold more of them than the block as launched.
	for w := warps - 1; w > 0; w-- {
		next := k.CalculateDevice(dev, w*dev.WarpSize, dynamic)
		if next.TheoreticalWarps > rep.TheoreticalWarps {
			return rec + fmt.Sprintf(" A block of %d threads (%d warps) models %d blocks/SM (%d warps, %.1f%% occupancy) with the same registers and shared memory.",
				w*dev.WarpSize, w, next.ActiveBlocks, next.TheoreticalWarps, next.Occupancy*100) + occupancyCaveat
		}
	}
	return rec + " No smaller block models more resident warps with the same registers and shared memory." + occupancyCaveat
}
