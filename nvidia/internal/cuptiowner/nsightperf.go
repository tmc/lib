package cuptiowner

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// ErrCountersOwnedByNsightPerf reports that the NVIDIA Nsight Perf SDK daemon
// (nvidia-nsight-perf) has bound its router.observer socket and exclusively
// owns the GPU hardware performance counters.
var ErrCountersOwnedByNsightPerf = errors.New("counters owned by nvidia-nsight-perf")

// DefaultNsightPerfGlobalRuntimeDirs lists the system-wide runtime directories
// where nvidia-nsight-perf places its router.observer socket.
var DefaultNsightPerfGlobalRuntimeDirs = []string{
	"/run/nvidia/nsight-perf",
}

// CheckNsightPerfCoexistence inspects NVIDIA_NSIGHT_PERF_OBSERVER_SOCKET and the
// global and user-local ($XDG_RUNTIME_DIR) nvidia-nsight-perf runtime directories
// for an active router.observer socket. When detected, it returns an error
// wrapping ErrCountersOwnedByNsightPerf and the conflicting socket path before
// any CUPTI hardware counter API is called.
func CheckNsightPerfCoexistence(pkgPrefix string, getenv func(string) string, globalRuntimeDirs []string) error {
	if getenv == nil {
		getenv = os.Getenv
	}
	if globalRuntimeDirs == nil {
		globalRuntimeDirs = DefaultNsightPerfGlobalRuntimeDirs
	}

	if override := strings.TrimSpace(getenv("NVIDIA_NSIGHT_PERF_OBSERVER_SOCKET")); override != "" {
		for _, candidate := range []string{override, filepath.Join(override, ".sock")} {
			info, err := os.Lstat(candidate)
			if err != nil || info.IsDir() {
				continue
			}
			if pkgPrefix != "" {
				return fmt.Errorf("%s: %w (%s)", pkgPrefix, ErrCountersOwnedByNsightPerf, candidate)
			}
			return fmt.Errorf("%w (%s)", ErrCountersOwnedByNsightPerf, candidate)
		}
	}

	dirs := make([]string, 0, len(globalRuntimeDirs)+1)
	for _, d := range globalRuntimeDirs {
		if d = strings.TrimSpace(d); d != "" {
			dirs = append(dirs, d)
		}
	}
	if xdg := strings.TrimSpace(getenv("XDG_RUNTIME_DIR")); xdg != "" {
		dirs = append(dirs, filepath.Join(xdg, "nvidia", "nsight-perf"))
	}

	for _, runtimeDir := range dirs {
		candidates := []string{
			filepath.Join(runtimeDir, "router.observer", ".sock"),
			filepath.Join(runtimeDir, "router.observer"),
		}
		for _, candidate := range candidates {
			info, err := os.Lstat(candidate)
			if err != nil {
				continue
			}
			if info.IsDir() {
				continue
			}
			if pkgPrefix != "" {
				return fmt.Errorf("%s: %w (%s)", pkgPrefix, ErrCountersOwnedByNsightPerf, candidate)
			}
			return fmt.Errorf("%w (%s)", ErrCountersOwnedByNsightPerf, candidate)
		}
	}
	return nil
}
