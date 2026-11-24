package cudaprof

import (
	"fmt"
	"os"
)

// Open reads a capture from a .pprof file or extracted capture directory at
// path, honoring any size limits recorded in the capture itself. Use
// [OpenLimits] to enforce explicit bounds on untrusted inputs.
func Open(path string) (*Capture, error) {
	return OpenLimits(path, Limits{Recorded: true})
}

// OpenLimits reads a capture from a .pprof file or extracted capture directory
// at path under limits. When limits.Recorded is true and limits.InputBytes is
// zero, a file larger than [MaxCaptureInputBytes] is read up to its size on
// disk so captures written under a raised producer budget open without
// restating the budget.
func OpenLimits(path string, limits Limits) (*Capture, error) {
	fi, err := os.Stat(path)
	if err != nil {
		return nil, fmt.Errorf("open capture %s: %w", path, err)
	}
	if fi.IsDir() {
		cap, err := ReadDirLimits(path, limits)
		if err != nil {
			return nil, fmt.Errorf("read capture dir %s: %w", path, err)
		}
		return cap, nil
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open capture %s: %w", path, err)
	}
	defer f.Close()

	if limits.Recorded && limits.InputBytes <= 0 && fi.Size() > MaxCaptureInputBytes {
		limits.InputBytes = fi.Size()
	}
	cap, err := ReadLimits(f, limits)
	if err != nil {
		return nil, fmt.Errorf("read capture %s: %w", path, err)
	}
	return cap, nil
}
