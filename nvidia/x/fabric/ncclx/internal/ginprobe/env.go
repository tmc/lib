package ginprobe

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/nccl"
)

// PeerInTeam reports whether world rank peer is a member of team, as seen
// from world rank rank. Member i of a team has world rank
// rank + (i - team.Rank) * team.Stride.
func PeerInTeam(rank int, team nccl.Team, peer int) bool {
	if team.NRanks <= 0 {
		return false
	}
	stride := int(team.Stride)
	if stride == 0 {
		return peer == rank
	}
	d := peer - rank
	if d%stride != 0 {
		return false
	}
	i := int(team.Rank) + d/stride
	return i >= 0 && i < int(team.NRanks)
}

// A Setting is an environment variable a GIN run needs.
type Setting struct {
	Name, Value string
	Why         string
}

// RequiredEnv lists the NCCL settings that keep a single-node run off
// load/store paths, so that the only route between the two ranks is the
// network transport, and with it GIN.
//
// NCCL 2.31 sizes the LSA team from the node layout (computeLsaSize in
// src/dev_runtime.cc), not from the P2P transport, so NCCL_P2P_DISABLE
// alone leaves both GPUs of a node in one LSA team; NCCL_LSA_TEAM_SIZE=1
// is what takes the peer out of it.
var RequiredEnv = []Setting{
	{"NCCL_LSA_TEAM_SIZE", "1", "LSA team of one rank: the peer's window is not load/store mapped"},
	{"NCCL_P2P_DISABLE", "1", "no CUDA P2P transport between local GPUs"},
	{"NCCL_SHM_DISABLE", "1", "no shared-memory transport between local ranks"},
	{"NCCL_MNNVL_ENABLE", "0", "no multi-node NVLink fabric (GB200/GB300 NVL systems)"},
}

// MissingEnv returns the settings of [RequiredEnv] that getenv does not
// report with their required value.
func MissingEnv(getenv func(string) string) []Setting {
	var missing []Setting
	for _, s := range RequiredEnv {
		if getenv(s.Name) != s.Value {
			missing = append(missing, s)
		}
	}
	return missing
}

// EnvLine formats settings as an environment prefix for a command line.
func EnvLine(settings []Setting) string {
	var b strings.Builder
	for i, s := range settings {
		if i > 0 {
			b.WriteByte(' ')
		}
		fmt.Fprintf(&b, "%s=%s", s.Name, s.Value)
	}
	return b.String()
}
