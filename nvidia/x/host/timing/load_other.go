//go:build !darwin && !linux

package timing

import (
	"errors"
	"runtime"
)

func readLoad(s *State) error { return errors.New("load average not supported on " + runtime.GOOS) }

func cpuModel() string { return "" }
