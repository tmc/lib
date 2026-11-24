package main

import (
	"strconv"
	"strings"
)

// schedstatSample holds raw counters read from Linux /proc/<pid>/schedstat.
type schedstatSample struct {
	CPUNs          uint64
	RunqueueWaitNs uint64
	Timeslices     uint64
}

// processSchedstat records the Linux /proc/<pid>/schedstat delta observed
// for one process generation between discovery and capture stop.
type processSchedstat struct {
	CPUNs          uint64 `json:"cpu_ns"`
	RunqueueWaitNs uint64 `json:"runqueue_wait_ns"`
	Timeslices     uint64 `json:"timeslices"`
}

// parseSchedstat parses the three whitespace-separated unsigned integers of
// Linux /proc/<pid>/schedstat: sum_exec_runtime (ns), run_delay (ns), pcount.
func parseSchedstat(data []byte) (schedstatSample, bool) {
	fields := strings.Fields(string(data))
	if len(fields) < 3 {
		return schedstatSample{}, false
	}
	cpuNs, err1 := strconv.ParseUint(fields[0], 10, 64)
	waitNs, err2 := strconv.ParseUint(fields[1], 10, 64)
	slices, err3 := strconv.ParseUint(fields[2], 10, 64)
	if err1 != nil || err2 != nil || err3 != nil {
		return schedstatSample{}, false
	}
	return schedstatSample{
		CPUNs:          cpuNs,
		RunqueueWaitNs: waitNs,
		Timeslices:     slices,
	}, true
}

// diffSchedstat returns the non-negative counter delta from start to end.
func diffSchedstat(start, end schedstatSample) *processSchedstat {
	sub := func(a, b uint64) uint64 {
		if b >= a {
			return b - a
		}
		return 0
	}
	return &processSchedstat{
		CPUNs:          sub(start.CPUNs, end.CPUNs),
		RunqueueWaitNs: sub(start.RunqueueWaitNs, end.RunqueueWaitNs),
		Timeslices:     sub(start.Timeslices, end.Timeslices),
	}
}
