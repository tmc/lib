package layout

import "github.com/tmc/lib/nvidia/internal/cudahazard"

// ExecutionScope identifies the concurrency level at which memory operations interact.
type ExecutionScope = cudahazard.ExecutionScope

const (
	ScopeSubwarp    = cudahazard.ScopeSubwarp
	ScopeWarp       = cudahazard.ScopeWarp
	ScopeCTA        = cudahazard.ScopeCTA
	ScopeCluster    = cudahazard.ScopeCluster
	ScopeDevice     = cudahazard.ScopeDevice
	ScopeHostDevice = cudahazard.ScopeHostDevice
	ScopeMultiGPU   = cudahazard.ScopeMultiGPU
)

// MemorySpace identifies the physical or virtual GPU memory space.
type MemorySpace = cudahazard.MemorySpace

const (
	MemoryShared  = cudahazard.MemoryShared
	MemoryDSMEM   = cudahazard.MemoryDSMEM
	MemoryGlobal  = cudahazard.MemoryGlobal
	MemoryUnified = cudahazard.MemoryUnified
)

// HazardType classifies memory access conflicts.
type HazardType = cudahazard.HazardType

const (
	HazardNone       = cudahazard.HazardNone
	HazardReadWrite  = cudahazard.HazardReadWrite
	HazardWriteWrite = cudahazard.HazardWriteWrite
	HazardWriteRead  = cudahazard.HazardWriteRead
)

// MemoryAccess describes an individual read or write access.
type MemoryAccess = cudahazard.MemoryAccess

// HazardRecord records an evaluated interaction between two concurrent memory accesses.
type HazardRecord = cudahazard.HazardRecord

// HazardMatrix tracks concurrent memory operations and classifies hazards across execution scopes.
type HazardMatrix = cudahazard.HazardMatrix

// ByteRangeOverlap reports whether two byte intervals [aOffset, aOffset+aSize) and
// [bOffset, bOffset+bSize) intersect.
func ByteRangeOverlap(aOffset uint64, aSize uint32, bOffset uint64, bSize uint32) bool {
	return cudahazard.ByteRangeOverlap(aOffset, aSize, bOffset, bSize)
}

// WordOverlap reports whether two memory accesses touch the same aligned 32-bit word.
func WordOverlap(aOffset uint64, aSize uint32, bOffset uint64, bSize uint32) bool {
	return cudahazard.WordOverlap(aOffset, aSize, bOffset, bSize)
}

// CheckClusterHardware checks whether the target architecture supports thread block clusters and DSMEM.
func CheckClusterHardware(arch string) error {
	return cudahazard.CheckClusterHardware(arch)
}

// NewHazardMatrix initializes a hazard matrix for a given target GPU architecture.
func NewHazardMatrix(targetArch string) *HazardMatrix {
	return cudahazard.NewHazardMatrix(targetArch)
}
