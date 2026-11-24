//go:build !linux

package main

// processSchedstatRead returns false on platforms without /proc/<pid>/schedstat.
func processSchedstatRead(pid int) (schedstatSample, bool) {
	return schedstatSample{}, false
}
