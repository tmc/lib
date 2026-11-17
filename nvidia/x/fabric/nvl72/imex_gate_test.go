package nvl72

import (
	"fmt"
	"slices"
	"strings"
	"testing"
)

// buildIMEXSnapshotJSON builds a valid nvidia-imex-ctl -N -j JSON snapshot for
// numNodes compute trays and parses it through imex.Read.
func buildIMEXSnapshotJSON(
	t *testing.T,
	domainStatus string,
	numNodes int,
	nodeStatusOverride map[int]string,
	linkStatusOverride map[[2]int]string,
	omitLink map[[2]int]bool,
) Snapshot {
	t.Helper()
	var sb strings.Builder
	sb.WriteString(`{"nodes":{`)
	for i := 0; i < numNodes; i++ {
		if i > 0 {
			sb.WriteByte(',')
		}
		nStatus := "READY"
		if st, ok := nodeStatusOverride[i]; ok {
			nStatus = st
		}
		host := fmt.Sprintf("10.0.0.%d", i+1)
		hostname := fmt.Sprintf("gb200-tray-%02d", i)
		fmt.Fprintf(&sb, `"%d":{"status":%q,"host":%q,"changed":false,"version":"580.30","hostName":%q,"connections":{`,
			i, nStatus, host, hostname)
		firstConn := true
		for j := 0; j < numNodes; j++ {
			if omitLink != nil && omitLink[[2]int{i, j}] {
				continue
			}
			if !firstConn {
				sb.WriteByte(',')
			}
			firstConn = false
			cStatus := "CONNECTED"
			if st, ok := linkStatusOverride[[2]int{i, j}]; ok {
				cStatus = st
			}
			peerHost := fmt.Sprintf("10.0.0.%d", j+1)
			fmt.Fprintf(&sb, `"%d":{"host":%q,"status":%q,"changed":false}`, j, peerHost, cStatus)
		}
		sb.WriteString(`}}`)
	}
	fmt.Fprintf(&sb, `},"timestamp":"10/26/2026 12:00:00.000","status":%q}`, domainStatus)

	snap, err := ReadIMEX(strings.NewReader(sb.String()), DCGMSpec58030, Limits{})
	if err != nil {
		t.Fatalf("imex.Read synthetic snapshot failed: %v\njson: %s", err, sb.String())
	}
	return snap
}

func TestNVL72VerifyIMEXDomainHealthy18Trays(t *testing.T) {
	snap := buildIMEXSnapshotJSON(t, "UP", NVL72NumTrays, nil, nil, nil)
	report, err := VerifyNVL72IMEXDomain(&snap, GB200NVL72)
	if err != nil {
		t.Fatalf("VerifyNVL72IMEXDomain(18 trays) unexpected error: %v", err)
	}
	if !report.FabricAdmitted {
		t.Fatal("FabricAdmitted = false, want true")
	}
	if report.ExpectedNodes != NVL72NumTrays || report.ObservedNodes != NVL72NumTrays {
		t.Fatalf("nodes = %d/%d, want %d", report.ObservedNodes, report.ExpectedNodes, NVL72NumTrays)
	}
	if report.TotalGPUs != NVL72MaxRanks {
		t.Fatalf("TotalGPUs = %d, want %d", report.TotalGPUs, NVL72MaxRanks)
	}
	if len(report.HealthyTrays) != NVL72NumTrays {
		t.Fatalf("len(HealthyTrays) = %d, want %d", len(report.HealthyTrays), NVL72NumTrays)
	}
	if len(report.UnhealthyTrays) != 0 {
		t.Fatalf("UnhealthyTrays = %v, want empty", report.UnhealthyTrays)
	}
	if len(report.UnhealthyLinks) != 0 {
		t.Fatalf("UnhealthyLinks = %+v, want empty", report.UnhealthyLinks)
	}

	// A 4-tray (16-GPU) domain passes when expectedNodes is 4.
	snap4 := buildIMEXSnapshotJSON(t, "UP", 4, nil, nil, nil)
	rep4, err := VerifyNVL72IMEXDomain(&snap4, Topology{Trays: 4, GPUsPerTray: 4})
	if err != nil || !rep4.FabricAdmitted || rep4.TotalGPUs != 16 {
		t.Fatalf("4-tray check failed: report=%+v, err=%v", rep4, err)
	}

	// TotalGPUs counts the rack's trays at its own GPUs per tray.
	rep2, err := VerifyNVL72IMEXDomain(&snap4, Topology{Trays: 4, GPUsPerTray: 2})
	if err != nil || rep2.TotalGPUs != 8 {
		t.Fatalf("4 trays of 2: report=%+v, err=%v; want 8 GPUs", rep2, err)
	}
}

// TestNVL72VerifyIMEXDomainVocabulary checks that only the imex status
// words report readiness: a node word for the domain, a domain word for a
// node, and a node or domain word for a connection all fail.
func TestNVL72VerifyIMEXDomainVocabulary(t *testing.T) {
	tests := []struct {
		name   string
		domain string
		nodes  map[int]string
		links  map[[2]int]string
	}{
		{"domain READY", NodeReady, nil, nil},
		{"node UP", DomainUp, map[int]string{1: DomainUp}, nil},
		{"connection UP", DomainUp, nil, map[[2]int]string{{0, 2}: DomainUp}},
		{"connection READY", DomainUp, nil, map[[2]int]string{{3, 1}: NodeReady}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			snap := buildIMEXSnapshotJSON(t, tt.domain, 4, tt.nodes, tt.links, nil)
			if rep, err := VerifyNVL72IMEXDomain(&snap, Topology{Trays: 4, GPUsPerTray: 4}); err == nil || rep.FabricAdmitted {
				t.Fatalf("VerifyNVL72IMEXDomain admitted %s", tt.name)
			}
		})
	}
}

func TestNVL72VerifyIMEXDomainDegradedAndDisconnected(t *testing.T) {
	t.Run("nil snapshot and invalid rack", func(t *testing.T) {
		if _, err := VerifyNVL72IMEXDomain(nil, GB200NVL72); err == nil {
			t.Fatal("nil snapshot: want error")
		}
		snap := buildIMEXSnapshotJSON(t, "UP", 2, nil, nil, nil)
		if _, err := VerifyNVL72IMEXDomain(&snap, Topology{GPUsPerTray: 4}); err == nil {
			t.Fatal("zero trays: want error")
		}
		// The snapshot's two nodes match the tray count, so only the
		// rack's own validation can refuse a tray of no GPUs.
		if rep, err := VerifyNVL72IMEXDomain(&snap, Topology{Trays: 2}); err == nil || rep != nil {
			t.Fatalf("trays of no GPUs: report %+v, err %v; want error", rep, err)
		}
	})

	t.Run("degraded domain status", func(t *testing.T) {
		snap := buildIMEXSnapshotJSON(t, "DEGRADED", NVL72NumTrays, nil, nil, nil)
		report, err := VerifyNVL72IMEXDomain(&snap, GB200NVL72)
		if err == nil {
			t.Fatal("DEGRADED domain status: want error")
		}
		if report == nil || report.FabricAdmitted {
			t.Fatalf("expected FabricAdmitted=false, got %+v", report)
		}
	})

	t.Run("node count mismatch", func(t *testing.T) {
		snap := buildIMEXSnapshotJSON(t, "UP", 17, nil, nil, nil)
		report, err := VerifyNVL72IMEXDomain(&snap, GB200NVL72)
		if err == nil {
			t.Fatal("17 of 18 trays present: want error")
		}
		if report == nil || report.FabricAdmitted || report.ObservedNodes != 17 {
			t.Fatalf("unexpected report: %+v", report)
		}
	})

	t.Run("unhealthy compute tray", func(t *testing.T) {
		snap := buildIMEXSnapshotJSON(t, "UP", NVL72NumTrays, map[int]string{5: "DOWN"}, nil, nil)
		report, err := VerifyNVL72IMEXDomain(&snap, GB200NVL72)
		if err == nil {
			t.Fatal("tray 5 DOWN: want error")
		}
		if report == nil || report.FabricAdmitted || len(report.UnhealthyTrays) != 1 || report.UnhealthyTrays[0] != "5" {
			t.Fatalf("unexpected UnhealthyTrays: %+v", report)
		}
	})

	t.Run("disconnected directional link", func(t *testing.T) {
		snap := buildIMEXSnapshotJSON(t, "UP", NVL72NumTrays, nil, map[[2]int]string{{2, 14}: "DISCONNECTED"}, nil)
		report, err := VerifyNVL72IMEXDomain(&snap, GB200NVL72)
		if err == nil {
			t.Fatal("disconnected link 2->14: want error")
		}
		if report == nil || report.FabricAdmitted || len(report.UnhealthyLinks) != 1 {
			t.Fatalf("expected 1 unhealthy link, got %+v", report)
		}
		issue := report.UnhealthyLinks[0]
		if issue.FromNode != "2" || issue.ToNode != "14" || issue.Status != "DISCONNECTED" {
			t.Fatalf("unexpected link issue: %+v", issue)
		}
	})

	t.Run("missing directional peer link", func(t *testing.T) {
		snap := buildIMEXSnapshotJSON(t, "UP", 4, nil, nil, map[[2]int]bool{{1, 3}: true})
		report, err := VerifyNVL72IMEXDomain(&snap, Topology{Trays: 4, GPUsPerTray: 4})
		if err == nil {
			t.Fatal("missing link 1->3: want error")
		}
		if report == nil || report.FabricAdmitted || len(report.UnhealthyLinks) != 1 {
			t.Fatalf("expected 1 missing link issue, got %+v", report)
		}
		issue := report.UnhealthyLinks[0]
		if issue.FromNode != "1" || issue.ToNode != "3" || issue.Status != "MISSING" {
			t.Fatalf("unexpected missing link issue: %+v", issue)
		}
	})

	t.Run("dcgm spec degraded fixture with unknown peers", func(t *testing.T) {
		const dcgmFixture = `{"nodes":{
			"3": {"status":"READY","host":"192.0.2.3",
				"connections":{"1":{"host":"192.0.2.1","status":"CONNECTED","changed":true},
					"6":{"host":"192.0.2.6","status":"CONNECTED","changed":true}
				},
				"changed":true,
				"version":"580.30",
				"hostName":""},
			"1":{"status":"READY","host":"192.0.2.1",
				"connections":{"0":{"host":"192.0.2.10","status":"CONNECTED","changed":true},
				"1":{"host":"192.0.2.1","status":"CONNECTED","changed":true}},
				"changed":true,"version":"580.30","hostName":""}},
			"timestamp":"5/22/2025 19:46:40.891",
			"status":"DEGRADED"}`
		snap, err := ReadIMEX(strings.NewReader(dcgmFixture), DCGMSpec58030, Limits{})
		if err != nil {
			t.Fatalf("imex.Read: %v", err)
		}
		report, err := VerifyNVL72IMEXDomain(&snap, Topology{Trays: 2, GPUsPerTray: 4})
		if err == nil {
			t.Fatal("DCGM degraded fixture: want error")
		}
		if report == nil || report.FabricAdmitted {
			t.Fatalf("DCGM degraded fixture admitted: %+v", report)
		}
		// Node 1 reports unlisted node 0 and nothing for node 3; node 3
		// reports unlisted node 6.
		var got []string
		for _, l := range report.UnhealthyLinks {
			got = append(got, l.FromNode+"->"+l.ToNode+" "+l.Status)
		}
		want := []string{"1->0 UNKNOWN_PEER:CONNECTED", "1->3 MISSING", "3->6 UNKNOWN_PEER:CONNECTED"}
		if !slices.Equal(got, want) {
			t.Fatalf("UnhealthyLinks = %q, want %q", got, want)
		}
	})
}
