//go:build !darwin && !linux

package hoststate

import (
	"errors"
	"runtime"
)

func readLoad(s *State) error { return errors.New("load average not supported on " + runtime.GOOS) }

func cpuModel() string { return "" }
