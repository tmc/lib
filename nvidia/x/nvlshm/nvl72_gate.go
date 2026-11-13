//go:build !windows

package nvlshm

import (
	"errors"
	"fmt"
	"sort"

	"github.com/tmc/lib/nvidia/x/imex"
	"github.com/tmc/lib/nvidia/x/racktopology"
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

// NVL72LinkIssue describes an unhealthy or missing directional IMEX connection
// from one compute tray node to another.
type NVL72LinkIssue struct {
	FromNode string
	ToNode   string
	Host     string
	Status   string
}

// NVL72DomainReport summarizes the pre-flight readiness of an IMEX domain
// for multi-node CU_MEM_HANDLE_TYPE_FABRIC allocations across GB200 compute trays.
type NVL72DomainReport struct {
	DomainStatus   string
	ExpectedNodes  int
	ObservedNodes  int
	TotalGPUs      int
	HealthyTrays   []string
	UnhealthyTrays []string
	UnhealthyLinks []NVL72LinkIssue
	FabricAdmitted bool
}

// IMEXLinkIssues returns every directional connection of snap that is
// not ready, ordered by source and then target node ID: a connection
// whose status is not [imex.ConnectionConnected], a connection to a node
// snap does not list (status "UNKNOWN_PEER:" and the reported status),
// and a missing connection from one listed node to another (status
// "MISSING"). A node's connection to itself is not required. A nil snap
// has no issues.
func IMEXLinkIssues(snap *imex.Snapshot) []NVL72LinkIssue {
	if snap == nil {
		return nil
	}
	nodeIDs := make([]string, 0, len(snap.Nodes))
	for id := range snap.Nodes {
		nodeIDs = append(nodeIDs, id)
	}
	sort.Strings(nodeIDs)
	var issues []NVL72LinkIssue
	for _, id := range nodeIDs {
		node := snap.Nodes[id]
		targets := make([]string, 0, len(node.Connections))
		for to := range node.Connections {
			targets = append(targets, to)
		}
		for _, to := range nodeIDs {
			if _, ok := node.Connections[to]; !ok && to != id {
				targets = append(targets, to)
			}
		}
		sort.Strings(targets)
		for _, to := range targets {
			conn, ok := node.Connections[to]
			_, listed := snap.Nodes[to]
			switch {
			case !ok:
				issues = append(issues, NVL72LinkIssue{FromNode: id, ToNode: to, Host: snap.Nodes[to].Host, Status: "MISSING"})
			case !listed:
				issues = append(issues, NVL72LinkIssue{FromNode: id, ToNode: to, Host: conn.Host, Status: "UNKNOWN_PEER:" + conn.Status})
			case conn.Status != imex.ConnectionConnected:
				issues = append(issues, NVL72LinkIssue{FromNode: id, ToNode: to, Host: conn.Host, Status: conn.Status})
			}
		}
	}
	return issues
}

// VerifyNVL72IMEXDomain inspects a parsed nvidia-imex-ctl snapshot and verifies
// whether the multi-node IMEX domain is ready to admit CU_MEM_HANDLE_TYPE_FABRIC
// allocations across the compute trays of rack, one IMEX node per tray:
//  1. Domain status is [imex.DomainUp];
//  2. Number of participating compute trays/nodes matches rack.Trays;
//  3. Every participating compute tray has status [imex.NodeReady];
//  4. [IMEXLinkIssues] reports nothing: every directional node-to-node
//     connection is present and [imex.ConnectionConnected], and none
//     targets an unlisted node.
func VerifyNVL72IMEXDomain(snap *imex.Snapshot, rack racktopology.Topology) (*NVL72DomainReport, error) {
	if snap == nil {
		return nil, errors.New("nvlshm: nil imex snapshot")
	}
	if err := rack.Validate(); err != nil {
		return nil, fmt.Errorf("nvlshm: %w", err)
	}
	expectedNodes := rack.Trays

	nodeIDs := make([]string, 0, len(snap.Nodes))
	for id := range snap.Nodes {
		nodeIDs = append(nodeIDs, id)
	}
	sort.Strings(nodeIDs)

	report := &NVL72DomainReport{
		DomainStatus:  snap.Status,
		ExpectedNodes: expectedNodes,
		ObservedNodes: len(snap.Nodes),
		TotalGPUs:     rack.GPUs(),
	}

	for _, id := range nodeIDs {
		if snap.Nodes[id].Status == imex.NodeReady {
			report.HealthyTrays = append(report.HealthyTrays, id)
		} else {
			report.UnhealthyTrays = append(report.UnhealthyTrays, id)
		}
	}
	report.UnhealthyLinks = IMEXLinkIssues(snap)

	var errs []error
	if snap.Status != imex.DomainUp {
		errs = append(errs, fmt.Errorf("domain status is %q (want %s)", snap.Status, imex.DomainUp))
	}
	if len(snap.Nodes) != expectedNodes {
		errs = append(errs, fmt.Errorf("observed %d IMEX nodes, want %d", len(snap.Nodes), expectedNodes))
	}
	if len(report.UnhealthyTrays) > 0 {
		errs = append(errs, fmt.Errorf("%d unhealthy compute trays: %v", len(report.UnhealthyTrays), report.UnhealthyTrays))
	}
	if len(report.UnhealthyLinks) > 0 {
		first := report.UnhealthyLinks[0]
		errs = append(errs, fmt.Errorf("%d unhealthy directional IMEX links (first: %s->%s status=%s)",
			len(report.UnhealthyLinks), first.FromNode, first.ToNode, first.Status))
	}
	if len(errs) > 0 {
		return report, fmt.Errorf("nvlshm: IMEX domain readiness check failed: %w", errors.Join(errs...))
	}

	report.FabricAdmitted = true
	return report, nil
}
