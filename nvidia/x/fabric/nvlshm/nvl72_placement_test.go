//go:build !windows

package nvlshm

import (
	"testing"
)

func TestNVL72PlacementAll72Ranks(t *testing.T) {
	if NVL72TotalGPUs != 72 {
		t.Fatalf("NVL72TotalGPUs = %d, want 72", NVL72TotalGPUs)
	}

	trayCounts := make(map[int]int)
	graceCounts := make(map[int]int)

	for r := 0; r < NVL72TotalGPUs; r++ {
		pl, err := PlacementForRank(r)
		if err != nil {
			t.Fatalf("PlacementForRank(%d) unexpected error: %v", r, err)
		}
		if pl.Rank != r {
			t.Errorf("rank %d: Rank = %d", r, pl.Rank)
		}
		if want := r / 4; pl.TrayID != want || pl.TrayID < 0 || pl.TrayID >= NVL72Trays {
			t.Errorf("rank %d: TrayID = %d, want %d", r, pl.TrayID, want)
		}
		if want := r % 4; pl.TrayLocalGPU != want || pl.TrayLocalGPU < 0 || pl.TrayLocalGPU >= NVL72GPUsPerTray {
			t.Errorf("rank %d: TrayLocalGPU = %d, want %d", r, pl.TrayLocalGPU, want)
		}
		if want := (r % 4) / 2; pl.GraceSocket != want || (pl.GraceSocket != 0 && pl.GraceSocket != 1) {
			t.Errorf("rank %d: GraceSocket = %d, want %d", r, pl.GraceSocket, want)
		}
		if want := r / 2; pl.GlobalGraceID != want || pl.GlobalGraceID < 0 || pl.GlobalGraceID >= NVL72Trays*NVL72GracesPerTray {
			t.Errorf("rank %d: GlobalGraceID = %d, want %d", r, pl.GlobalGraceID, want)
		}
		if pl.HostNUMANode != pl.GraceSocket {
			t.Errorf("rank %d: HostNUMANode = %d, want GraceSocket %d", r, pl.HostNUMANode, pl.GraceSocket)
		}
		trayCounts[pl.TrayID]++
		graceCounts[pl.GlobalGraceID]++
	}

	if len(trayCounts) != NVL72Trays {
		t.Fatalf("observed %d trays, want %d", len(trayCounts), NVL72Trays)
	}
	for tray := 0; tray < NVL72Trays; tray++ {
		if trayCounts[tray] != NVL72GPUsPerTray {
			t.Errorf("tray %d has %d GPUs, want %d", tray, trayCounts[tray], NVL72GPUsPerTray)
		}
	}

	wantGraces := NVL72Trays * NVL72GracesPerTray // 36
	if len(graceCounts) != wantGraces {
		t.Fatalf("observed %d Grace CPUs, want %d", len(graceCounts), wantGraces)
	}
	for g := 0; g < wantGraces; g++ {
		if graceCounts[g] != NVL72GPUsPerGrace {
			t.Errorf("global Grace %d has %d GPUs, want %d", g, graceCounts[g], NVL72GPUsPerGrace)
		}
	}

	for _, badRank := range []int{-1, -72, 72, 73, 1024} {
		if _, err := PlacementForRank(badRank); err == nil {
			t.Errorf("PlacementForRank(%d) succeeded, want error", badRank)
		}
	}
}

func TestNVL72SameComputeTrayAndSameGraceCPU(t *testing.T) {
	for a := 0; a < NVL72TotalGPUs; a++ {
		trayPeers := 0
		gracePeers := 0
		for b := 0; b < NVL72TotalGPUs; b++ {
			sameTray := SameComputeTray(a, b)
			sameGrace := SameGraceCPU(a, b)
			if sameTray != (a/4 == b/4) {
				t.Fatalf("SameComputeTray(%d, %d) = %v, want %v", a, b, sameTray, a/4 == b/4)
			}
			if sameGrace != (a/2 == b/2) {
				t.Fatalf("SameGraceCPU(%d, %d) = %v, want %v", a, b, sameGrace, a/2 == b/2)
			}
			if sameGrace && !sameTray {
				t.Fatalf("ranks %d and %d share Grace CPU but not compute tray", a, b)
			}
			if sameTray {
				trayPeers++
			}
			if sameGrace {
				gracePeers++
			}
		}
		if trayPeers != NVL72GPUsPerTray {
			t.Errorf("rank %d has %d tray peers, want %d", a, trayPeers, NVL72GPUsPerTray)
		}
		if gracePeers != NVL72GPUsPerGrace {
			t.Errorf("rank %d has %d Grace CPU peers, want %d", a, gracePeers, NVL72GPUsPerGrace)
		}
	}

	// Out-of-bounds ranks never match.
	for _, pair := range [][2]int{{-1, 0}, {0, -1}, {-1, -1}, {72, 72}, {71, 72}, {72, 0}} {
		if SameComputeTray(pair[0], pair[1]) {
			t.Errorf("SameComputeTray(%d, %d) = true, want false", pair[0], pair[1])
		}
		if SameGraceCPU(pair[0], pair[1]) {
			t.Errorf("SameGraceCPU(%d, %d) = true, want false", pair[0], pair[1])
		}
	}
}
