package nvl72

import (
	"errors"
	"fmt"
	"sort"
)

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
// whose status is not [ConnectionConnected], a connection to a node
// snap does not list (status "UNKNOWN_PEER:" and the reported status),
// and a missing connection from one listed node to another (status
// "MISSING"). A node's connection to itself is not required. A nil snap
// has no issues.
func IMEXLinkIssues(snap *Snapshot) []NVL72LinkIssue {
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
			case conn.Status != ConnectionConnected:
				issues = append(issues, NVL72LinkIssue{FromNode: id, ToNode: to, Host: conn.Host, Status: conn.Status})
			}
		}
	}
	return issues
}

// VerifyNVL72IMEXDomain inspects a parsed nvidia-imex-ctl snapshot and verifies
// whether the multi-node IMEX domain is ready to admit CU_MEM_HANDLE_TYPE_FABRIC
// allocations across the compute trays of rack, one IMEX node per tray:
//  1. Domain status is [DomainUp];
//  2. Number of participating compute trays/nodes matches rack.Trays;
//  3. Every participating compute tray has status [NodeReady];
//  4. [IMEXLinkIssues] reports nothing: every directional node-to-node
//     connection is present and [ConnectionConnected], and none
//     targets an unlisted node.
func VerifyNVL72IMEXDomain(snap *Snapshot, rack Topology) (*NVL72DomainReport, error) {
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
		if snap.Nodes[id].Status == NodeReady {
			report.HealthyTrays = append(report.HealthyTrays, id)
		} else {
			report.UnhealthyTrays = append(report.UnhealthyTrays, id)
		}
	}
	report.UnhealthyLinks = IMEXLinkIssues(snap)

	var errs []error
	if snap.Status != DomainUp {
		errs = append(errs, fmt.Errorf("domain status is %q (want %s)", snap.Status, DomainUp))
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
