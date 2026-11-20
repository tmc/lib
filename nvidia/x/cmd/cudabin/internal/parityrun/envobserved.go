package parityrun

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"os/user"
	"path/filepath"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

// EnvPrefixes are the prefixes of the variables env_observed records
// (SLICE1 §20.6).
var EnvPrefixes = []string{"CUDA_", "GPU_", "NSA_", "PYTORCH_", "TORCH_"}

// ObserveEnv returns the env_observed record of a run: the variables
// under [EnvPrefixes] the runner gave the driver, other than those the
// subject pins, through [receipt.ObserveEnv] with this host's identity.
func ObserveEnv(info *Info, pinned map[string]string) (*receipt.EnvObserved, error) {
	id, err := HostIdentity()
	if err != nil {
		return nil, err
	}
	return receipt.ObserveEnv(info.Env, EnvPrefixes, receipt.Env(pinned), id)
}

// HostIdentity returns what env_norm_v1 and the residual check remove
// on this host: the home directory and its real path, the username and
// the hostname. It fails rather than return an identity with a part
// missing, since a missing part would let it leak.
func HostIdentity() (receipt.Identity, error) {
	var id receipt.Identity
	home, err := os.UserHomeDir()
	if err != nil {
		return id, fmt.Errorf("host identity: %w", err)
	}
	real, err := filepath.EvalSymlinks(home)
	if errors.Is(err, fs.ErrNotExist) {
		real = home
	} else if err != nil {
		return id, fmt.Errorf("host identity: %w", err)
	}
	u, err := user.Current()
	if err != nil {
		return id, fmt.Errorf("host identity: %w", err)
	}
	host, err := os.Hostname()
	if err != nil {
		return id, fmt.Errorf("host identity: %w", err)
	}
	return receipt.Identity{Home: home, RealHome: real, User: u.Username, Host: host}, nil
}
