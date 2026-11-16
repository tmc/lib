package main

import (
	"fmt"

	"golang.org/x/sys/unix"
)

// setAffinity sets the calling OS thread's CPU affinity to cpus. The
// caller must have locked its goroutine to the thread.
func setAffinity(cpus []int) error {
	var set unix.CPUSet
	for _, c := range cpus {
		set.Set(c)
	}
	if err := unix.SchedSetaffinity(0, &set); err != nil {
		return fmt.Errorf("set affinity to cpus %s: %w", formatCPUList(cpus), err)
	}
	return nil
}
