package ginprobe

import (
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/nccl"
)

func TestPeerInTeam(t *testing.T) {
	for _, tt := range []struct {
		name       string
		rank       int
		team       nccl.Team
		peer       int
		wantMember bool
	}{
		{"lsa of one", 0, nccl.Team{NRanks: 1, Rank: 0, Stride: 1}, 1, false},
		{"lsa of one, self", 0, nccl.Team{NRanks: 1, Rank: 0, Stride: 1}, 0, true},
		{"lsa of two", 0, nccl.Team{NRanks: 2, Rank: 0, Stride: 1}, 1, true},
		{"lsa of two from rank 1", 1, nccl.Team{NRanks: 2, Rank: 1, Stride: 1}, 0, true},
		{"lsa of four, outside", 5, nccl.Team{NRanks: 4, Rank: 1, Stride: 1}, 8, false},
		{"lsa of four, last", 5, nccl.Team{NRanks: 4, Rank: 1, Stride: 1}, 7, true},
		{"lsa of four, before", 5, nccl.Team{NRanks: 4, Rank: 1, Stride: 1}, 3, false},
		{"rail stride 8, other node", 1, nccl.Team{NRanks: 2, Rank: 0, Stride: 8}, 9, true},
		{"rail stride 8, same node", 1, nccl.Team{NRanks: 2, Rank: 0, Stride: 8}, 2, false},
		{"single-node rail", 0, nccl.Team{NRanks: 1, Rank: 0, Stride: 2}, 1, false},
		{"empty team", 0, nccl.Team{}, 0, false},
		{"zero stride", 0, nccl.Team{NRanks: 2}, 1, false},
	} {
		if got := PeerInTeam(tt.rank, tt.team, tt.peer); got != tt.wantMember {
			t.Errorf("%s: PeerInTeam(%d, %+v, %d) = %t, want %t", tt.name, tt.rank, tt.team, tt.peer, got, tt.wantMember)
		}
	}
}

func TestMissingEnv(t *testing.T) {
	all := map[string]string{"NCCL_LSA_TEAM_SIZE": "1", "NCCL_P2P_DISABLE": "1", "NCCL_SHM_DISABLE": "1", "NCCL_MNNVL_ENABLE": "0"}
	for _, tt := range []struct {
		name string
		env  map[string]string
		want []string
	}{
		{"all set", all, nil},
		{"none set", nil, []string{"NCCL_LSA_TEAM_SIZE", "NCCL_P2P_DISABLE", "NCCL_SHM_DISABLE", "NCCL_MNNVL_ENABLE"}},
		{"wrong value", map[string]string{"NCCL_LSA_TEAM_SIZE": "2", "NCCL_P2P_DISABLE": "1", "NCCL_SHM_DISABLE": "1", "NCCL_MNNVL_ENABLE": "0"}, []string{"NCCL_LSA_TEAM_SIZE"}},
		{"only p2p", map[string]string{"NCCL_P2P_DISABLE": "1"}, []string{"NCCL_LSA_TEAM_SIZE", "NCCL_SHM_DISABLE", "NCCL_MNNVL_ENABLE"}},
	} {
		var got []string
		for _, s := range MissingEnv(func(k string) string { return tt.env[k] }) {
			got = append(got, s.Name)
		}
		if !slices.Equal(got, tt.want) {
			t.Errorf("%s: missing %v, want %v", tt.name, got, tt.want)
		}
	}
	if got, want := EnvLine(RequiredEnv), "NCCL_LSA_TEAM_SIZE=1 NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_MNNVL_ENABLE=0"; got != want {
		t.Errorf("EnvLine = %q, want %q", got, want)
	}
}
