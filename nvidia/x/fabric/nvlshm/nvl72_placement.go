//go:build !windows

package nvlshm

import (
	"fmt"
)

const (
	// NVL72Trays is the number of compute trays in a full GB200 NVL72 rack.
	NVL72Trays = 18

	// NVL72GPUsPerTray is the number of Blackwell GPUs per GB200 compute tray.
	NVL72GPUsPerTray = 4

	// NVL72GracesPerTray is the number of Grace CPUs per GB200 compute tray.
	NVL72GracesPerTray = 2

	// NVL72GPUsPerGrace is the number of Blackwell GPUs connected via NVLink-C2C
	// to each Grace CPU socket.
	NVL72GPUsPerGrace = 2

	// NVL72TotalGPUs is the total number of GPUs in a GB200 NVL72 NVLink domain.
	NVL72TotalGPUs = NVL72Trays * NVL72GPUsPerTray // 72
)

// NVL72Placement describes a rank's physical coordinates inside a GB200 NVL72 rack.
type NVL72Placement struct {
	Rank          int // 0..71
	TrayID        int // 0..17 (rank / 4)
	TrayLocalGPU  int // 0..3  (rank % 4)
	GraceSocket   int // 0..1  ((rank % 4) / 2)
	GlobalGraceID int // 0..35 (rank / 2)
	HostNUMANode  int // NUMA node for coherent Grace LPDDR5X via NVLink-C2C
}

// PlacementForRank returns the physical compute tray, local GPU index, Grace
// CPU socket, global Grace ID, and host LPDDR5X NUMA node for a rank in [0, 72).
func PlacementForRank(rank int) (NVL72Placement, error) {
	if rank < 0 || rank >= NVL72TotalGPUs {
		return NVL72Placement{}, fmt.Errorf("nvlshm: rank %d out of NVL72 range [0,%d)", rank, NVL72TotalGPUs)
	}
	trayLocalGPU := rank % NVL72GPUsPerTray
	graceSocket := trayLocalGPU / NVL72GPUsPerGrace
	return NVL72Placement{
		Rank:          rank,
		TrayID:        rank / NVL72GPUsPerTray,
		TrayLocalGPU:  trayLocalGPU,
		GraceSocket:   graceSocket,
		GlobalGraceID: rank / NVL72GPUsPerGrace,
		HostNUMANode:  graceSocket,
	}, nil
}

// SameComputeTray reports whether rankA and rankB reside on the same GB200
// compute tray (and therefore share a single Linux OS kernel instance where
// POSIX file descriptors can be exchanged). Out-of-range ranks return false.
func SameComputeTray(rankA, rankB int) bool {
	if rankA < 0 || rankA >= NVL72TotalGPUs || rankB < 0 || rankB >= NVL72TotalGPUs {
		return false
	}
	return rankA/NVL72GPUsPerTray == rankB/NVL72GPUsPerTray
}

// SameGraceCPU reports whether rankA and rankB are attached to the same Grace
// CPU socket over NVLink-C2C and share its coherent LPDDR5X NUMA node.
// Out-of-range ranks return false.
func SameGraceCPU(rankA, rankB int) bool {
	if rankA < 0 || rankA >= NVL72TotalGPUs || rankB < 0 || rankB >= NVL72TotalGPUs {
		return false
	}
	return rankA/NVL72GPUsPerGrace == rankB/NVL72GPUsPerGrace
}
