package sasslint

import "strings"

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

var (
	profileSM80 = ArchProfile{
		Arch:                "sm_80",
		MaxRegsPerSM:        65536,
		MaxRegsPerThread:    255,
		SubPartitionsPerSM:  4,
		RegAllocGranularity: 8,
		MaxWarpsPerSM:       64,
		MaxBlocksPerSM:      32,
		WarpSize:            32,
		SupportsLDSM:        true,
		SupportsSTSM:        false,
		SupportsLDGSTS:      true,
		SupportsREDGVec:     false,
		SupportsTMA:         false,
		SupportsWGMMA:       false,
		SupportsTCGen05:     false,
		SupportsQMMASF:      false,
	}

	profileSM90a = ArchProfile{
		Arch:                "sm_90a",
		MaxRegsPerSM:        65536,
		MaxRegsPerThread:    255,
		SubPartitionsPerSM:  4,
		RegAllocGranularity: 8,
		MaxWarpsPerSM:       64,
		MaxBlocksPerSM:      32,
		WarpSize:            32,
		SupportsLDSM:        true,
		SupportsSTSM:        true,
		SupportsLDGSTS:      true,
		SupportsREDGVec:     true,
		SupportsTMA:         true,
		SupportsWGMMA:       true,
		SupportsTCGen05:     false,
		SupportsQMMASF:      false,
	}

	profileSM121a = ArchProfile{
		Arch:                "sm_121a",
		MaxRegsPerSM:        65536,
		MaxRegsPerThread:    255,
		SubPartitionsPerSM:  4,
		RegAllocGranularity: 8,
		MaxWarpsPerSM:       48,
		MaxBlocksPerSM:      24,
		WarpSize:            32,
		SupportsLDSM:        true,
		SupportsSTSM:        true,
		SupportsLDGSTS:      true,
		SupportsREDGVec:     true,
		SupportsTMA:         true,
		SupportsWGMMA:       false,
		SupportsTCGen05:     false,
		SupportsQMMASF:      true,
	}
)

// ProfileForArch returns the capability profile for arch (such as "sm_80",
// "sm_90a", or "sm_121a"). Unknown or empty architectures default to sm_121a
// with Arch set to the normalized input when non-empty.
func ProfileForArch(arch string) ArchProfile {
	norm := normalizeArch(arch)
	switch {
	case strings.HasPrefix(norm, "sm_80"),
		strings.HasPrefix(norm, "sm_86"),
		strings.HasPrefix(norm, "sm_87"),
		strings.HasPrefix(norm, "sm_89"):
		p := profileSM80
		p.Arch = norm
		return p
	case strings.HasPrefix(norm, "sm_90"):
		p := profileSM90a
		p.Arch = norm
		return p
	case strings.HasPrefix(norm, "sm_120"),
		strings.HasPrefix(norm, "sm_121"):
		p := profileSM121a
		p.Arch = norm
		return p
	case norm == "":
		return profileSM121a
	default:
		p := profileSM121a
		p.Arch = norm
		return p
	}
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
	warpSize := p.WarpSize
	if warpSize <= 0 {
		warpSize = 32
	}
	warpsPerBlock := (blockThreads + warpSize - 1) / warpSize
	if warpsPerBlock <= 0 {
		return 0
	}
	maxWarps := p.MaxWarpsPerSM
	if maxWarps <= 0 {
		maxWarps = 48
	}
	maxBlocks := p.MaxBlocksPerSM
	if maxBlocks <= 0 {
		maxBlocks = 24
	}

	blocksByWarps := maxWarps / warpsPerBlock
	if blocksByWarps > maxBlocks {
		blocksByWarps = maxBlocks
	}
	if regsPerThread <= 0 {
		return blocksByWarps
	}

	gran := p.RegAllocGranularity
	if gran <= 0 {
		gran = 8
	}
	aligned := ((regsPerThread + gran - 1) / gran) * gran
	subParts := p.SubPartitionsPerSM
	if subParts <= 0 {
		subParts = 4
	}
	maxRegsPerSM := p.MaxRegsPerSM
	if maxRegsPerSM <= 0 {
		maxRegsPerSM = 65536
	}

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
