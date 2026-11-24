//go:build linux

package main

import (
	"os"
	"strconv"
)

// processSchedstatRead reads /proc/<pid>/schedstat for a running process.
func processSchedstatRead(pid int) (schedstatSample, bool) {
	if pid <= 0 {
		return schedstatSample{}, false
	}
	data, err := os.ReadFile("/proc/" + strconv.Itoa(pid) + "/schedstat")
	if err != nil {
		return schedstatSample{}, false
	}
	return parseSchedstat(data)
}
