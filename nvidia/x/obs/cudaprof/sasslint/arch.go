package sasslint

import (
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/devicetable"
)

// ArchProfile describes hardware limits and ISA capabilities for an NVIDIA SM
// target so lint rules and fix hints stay accurate for the target GPU.
type ArchProfile struct {
	// Arch is the canonical SM target name (for example "sm_80", "sm_90a", "sm_121a").
	Arch string `json:"arch"`

	// Hardware occupancy limits per SM.
	MaxRegsPerSM        int `json:"max_regs_per_sm"`
	MaxRegsPerThread    int `json:"max_regs_per_thread"`
	SubPartitionsPerSM  int `json:"sub_partitions_per_sm"`
	RegAllocGranularity int `json:"reg_alloc_granularity"` // registers per thread rounding unit
	MaxWarpsPerSM       int `json:"max_warps_per_sm"`
	MaxBlocksPerSM      int `json:"max_blocks_per_sm"`
	WarpSize            int `json:"warp_size"`

	// ISA capability flags.
	SupportsLDSM    bool `json:"supports_ldsm"`
	SupportsSTSM    bool `json:"supports_stsm"`
	SupportsLDGSTS  bool `json:"supports_ldgsts"`
	SupportsREDGVec bool `json:"supports_redg_vec"`
	SupportsTMA     bool `json:"supports_tma"`
	SupportsWGMMA   bool `json:"supports_wgmma"`
	SupportsTCGen05 bool `json:"supports_tcgen05"`
	SupportsQMMASF  bool `json:"supports_qmma_sf"`
}

// ProfileForArch returns the exact target's capabilities. Missing limits
// stay zero, disabling occupancy estimates for unmeasured architectures.
func ProfileForArch(arch string) ArchProfile {
	p := ArchProfile{Arch: normalizeArch(arch)}
	target, ok := devicetable.LookupTarget(p.Arch)
	if !ok {
		return p
	}
	p.SupportsSTSM, _ = target.Supports("stmatrix")
	p.SupportsWGMMA, _ = target.Supports("wgmma")
	p.SupportsTCGen05, _ = target.Supports("tcgen05")
	p.SupportsTMA, _ = target.Supports("tma")
	p.SupportsQMMASF, _ = target.Supports("mmasyncmxf4")
	// The probe set lacks dedicated ldmatrix, cp.async and vector REDG tests.
	cc, _ := strconv.Atoi(strings.TrimPrefix(devicetable.Normalize(p.Arch), "sm_"))
	p.SupportsLDSM = cc >= 75
	p.SupportsLDGSTS = cc >= 80
	p.SupportsREDGVec = cc >= 90

	a, ok := devicetable.Lookup(p.Arch)
	if !ok {
		return p
	}
	attr := func(name string) int { return int(a.Attributes[name].Value) }
	p.WarpSize = attr("warpSize")
	p.MaxRegsPerSM = attr("maxRegistersPerMultiprocessor")
	p.MaxBlocksPerSM = attr("maxBlocksPerMultiprocessor")
	if p.WarpSize > 0 {
		p.MaxWarpsPerSM = attr("maxThreadsPerMultiprocessor") / p.WarpSize
		p.RegAllocGranularity = attr("regAllocationUnit") / p.WarpSize
	}
	// The register model assumes four schedulers and 8-bit register indices.
	p.SubPartitionsPerSM = 4
	p.MaxRegsPerThread = 255
	return p
}

func normalizeArch(arch string) string {
	s := strings.ToLower(strings.TrimSpace(arch))
	if s == "" {
		return ""
	}
	s = strings.TrimPrefix(s, "compute_")
	if !strings.HasPrefix(s, "sm_") {
		s = "sm_" + s
	}
	return s
}

// ResidentBlocks computes the register- and warp-limited maximum number of
// concurrent thread blocks per SM for regsPerThread and blockThreads.
func (p ArchProfile) ResidentBlocks(regsPerThread, blockThreads int) int {
	if blockThreads <= 0 {
		blockThreads = 256
	}
	warpSize, maxWarps, maxBlocks := p.WarpSize, p.MaxWarpsPerSM, p.MaxBlocksPerSM
	if warpSize <= 0 || maxWarps <= 0 || maxBlocks <= 0 {
		return 0
	}
	warpsPerBlock := 1 + (blockThreads-1)/warpSize
	blocksByWarps := maxWarps / warpsPerBlock
	if blocksByWarps > maxBlocks {
		blocksByWarps = maxBlocks
	}
	if regsPerThread <= 0 {
		return blocksByWarps
	}

	gran, subParts, maxRegsPerSM := p.RegAllocGranularity, p.SubPartitionsPerSM, p.MaxRegsPerSM
	if gran <= 0 || subParts <= 0 || maxRegsPerSM <= 0 {
		return 0
	}
	aligned := ((regsPerThread + gran - 1) / gran) * gran
	regsPerSubPart := maxRegsPerSM / subParts
	warpsPerSubPart := regsPerSubPart / (aligned * warpSize)
	warpsByRegs := warpsPerSubPart * subParts
	if warpsByRegs > maxWarps {
		warpsByRegs = maxWarps
	}
	blocksByRegs := warpsByRegs / warpsPerBlock
	if blocksByRegs < blocksByWarps {
		return blocksByRegs
	}
	return blocksByWarps
}

// RegCliff checks whether regsPerThread sits 1..maxOver registers above a
// register-occupancy boundary for blockThreads. If so, it returns the
// nearest boundary register count that yields strictly higher block residency,
// how many registers over that boundary the kernel is, the current resident
// blocks per SM, and the resident blocks per SM at the boundary.
func (p ArchProfile) RegCliff(regsPerThread, blockThreads, maxOver int) (boundary, overBy, curBlocks, boundBlocks int) {
	if regsPerThread <= 1 || maxOver <= 0 {
		return 0, 0, 0, 0
	}
	cur := p.ResidentBlocks(regsPerThread, blockThreads)
	for delta := 1; delta <= maxOver && regsPerThread-delta > 0; delta++ {
		cand := regsPerThread - delta
		b := p.ResidentBlocks(cand, blockThreads)
		if b > cur {
			return cand, delta, cur, b
		}
	}
	return 0, 0, cur, cur
}
