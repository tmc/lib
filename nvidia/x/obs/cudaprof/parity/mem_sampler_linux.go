//go:build linux

package parity

import (
	"fmt"
	"os"
)

const procSupported = true

func readProcSample(pid int) (memAvail, rssFile *float64, majFlt *int64) {
	readKiB := func(path, prefix string) *float64 {
		if b, err := os.ReadFile(path); err == nil {
			if v, err := parseProcKiB(string(b), prefix); err == nil {
				return &v
			}
		}
		return nil
	}
	memAvail = readKiB("/proc/meminfo", "MemAvailable:")
	if pid > 0 {
		rssFile = readKiB(fmt.Sprintf("/proc/%d/status", pid), "RssFile:")
		if b, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid)); err == nil {
			if v, err := parseProcStatMajFlt(string(b)); err == nil {
				majFlt = &v
			}
		}
	}
	return memAvail, rssFile, majFlt
}
