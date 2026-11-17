package ncclboot

import (
	"errors"
	"fmt"
	"net"
	"strconv"
	"time"
)

// DefaultTimeout bounds the bootstrap when Config.Timeout is zero.
const DefaultTimeout = 2 * time.Minute

// maxLaunchID is the longest launch id a frame can carry.
const maxLaunchID = 255

// ErrNoConfig reports that NCCLBOOT_NRANKS is unset: the process was not
// started as one rank of a multi-process launch.
var ErrNoConfig = errors.New("ncclboot: NCCLBOOT_NRANKS not set")

// Config describes this process's place in a launch.
type Config struct {
	Rank      int // rank in the communicator
	NRanks    int // ranks in the communicator
	LocalRank int // CUDA device ordinal on this host

	// RootAddr is the host:port where rank 0 serves the unique id.
	RootAddr string
	// ListenAddr is the address rank 0 listens on. If empty, rank 0
	// listens on all interfaces at RootAddr's port.
	ListenAddr string
	// IDFile, set instead of RootAddr, is a path on a filesystem all ranks
	// share. It must be unique to the launch unless LaunchID is set.
	IDFile string
	// LaunchID, if set, must be the same on every rank. Frames from another
	// launch are refused (TCP) or ignored (IDFile).
	LaunchID string
	// Timeout bounds ShareID and InitComm. Zero means DefaultTimeout.
	Timeout time.Duration
}

// ConfigFromEnv returns the Config described by the NCCLBOOT_* variables,
// looked up with getenv (normally os.Getenv). If NCCLBOOT_NRANKS is unset,
// it returns ErrNoConfig.
func ConfigFromEnv(getenv func(string) string) (Config, error) {
	if getenv("NCCLBOOT_NRANKS") == "" {
		return Config{}, ErrNoConfig
	}
	var cfg Config
	var err error
	if cfg.NRanks, err = envInt(getenv, "NCCLBOOT_NRANKS"); err != nil {
		return Config{}, err
	}
	if cfg.Rank, err = envInt(getenv, "NCCLBOOT_RANK"); err != nil {
		return Config{}, err
	}
	if cfg.LocalRank, err = envInt(getenv, "NCCLBOOT_LOCAL_RANK"); err != nil {
		return Config{}, err
	}
	cfg.RootAddr = getenv("NCCLBOOT_ROOT_ADDR")
	cfg.ListenAddr = getenv("NCCLBOOT_LISTEN_ADDR")
	cfg.IDFile = getenv("NCCLBOOT_ID_FILE")
	cfg.LaunchID = getenv("NCCLBOOT_LAUNCH_ID")
	if s := getenv("NCCLBOOT_TIMEOUT"); s != "" {
		if cfg.Timeout, err = time.ParseDuration(s); err != nil {
			return Config{}, fmt.Errorf("ncclboot: NCCLBOOT_TIMEOUT: %w", err)
		}
	}
	if err := cfg.Validate(); err != nil {
		return Config{}, err
	}
	return cfg, nil
}

func envInt(getenv func(string) string, key string) (int, error) {
	s := getenv(key)
	if s == "" {
		return 0, fmt.Errorf("ncclboot: %s not set", key)
	}
	n, err := strconv.Atoi(s)
	if err != nil {
		return 0, fmt.Errorf("ncclboot: %s: %w", key, err)
	}
	return n, nil
}

// Validate reports whether c describes a usable rank.
func (c Config) Validate() error {
	switch {
	case c.NRanks < 1 || c.NRanks > 1<<30:
		return fmt.Errorf("ncclboot: nranks %d out of range", c.NRanks)
	case c.Rank < 0 || c.Rank >= c.NRanks:
		return fmt.Errorf("ncclboot: rank %d out of range [0, %d)", c.Rank, c.NRanks)
	case c.LocalRank < 0:
		return fmt.Errorf("ncclboot: local rank %d is negative", c.LocalRank)
	case c.Timeout < 0:
		return fmt.Errorf("ncclboot: timeout %v is negative", c.Timeout)
	case len(c.LaunchID) > maxLaunchID:
		return fmt.Errorf("ncclboot: launch id is %d bytes, max %d", len(c.LaunchID), maxLaunchID)
	case c.RootAddr != "" && c.IDFile != "":
		return errors.New("ncclboot: both root address and id file set")
	case c.IDFile != "":
		return nil
	case c.RootAddr == "":
		if c.NRanks == 1 {
			return nil
		}
		return errors.New("ncclboot: neither root address nor id file set")
	}
	if _, err := rootPort(c.RootAddr); err != nil {
		return err
	}
	if c.ListenAddr != "" {
		if _, _, err := net.SplitHostPort(c.ListenAddr); err != nil {
			return fmt.Errorf("ncclboot: listen address: %w", err)
		}
	}
	return nil
}

func rootPort(addr string) (string, error) {
	_, port, err := net.SplitHostPort(addr)
	if err != nil {
		return "", fmt.Errorf("ncclboot: root address: %w", err)
	}
	if n, err := strconv.Atoi(port); err != nil || n <= 0 || n > 65535 {
		return "", fmt.Errorf("ncclboot: root address %q: bad port", addr)
	}
	return port, nil
}

func (c Config) timeout() time.Duration {
	if c.Timeout == 0 {
		return DefaultTimeout
	}
	return c.Timeout
}

func (c Config) listenAddr() string {
	if c.ListenAddr != "" {
		return c.ListenAddr
	}
	port, _ := rootPort(c.RootAddr)
	return net.JoinHostPort("", port)
}
