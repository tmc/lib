//go:build linux

package parity

import (
	"fmt"
	"os"
)

const procSupported = true

func readProcSample(pid int) (memAvail, rssFile *float64, majFlt *int64) {
	if b, err := os.ReadFile("/proc/meminfo"); err == nil {
		if v, err := parseProcKiB(string(b), "MemAvailable:"); err == nil {
			memAvail = &v
		}
	}
	if pid > 0 {
		if b, err := os.ReadFile(fmt.Sprintf("/proc/%d/status", pid)); err == nil {
			if v, err := parseProcKiB(string(b), "RssFile:"); err == nil {
				rssFile = &v
			}
		}
		if b, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid)); err == nil {
			if v, err := parseProcStatMajFlt(string(b)); err == nil {
				majFlt = &v
			}
		}
	}
	return memAvail, rssFile, majFlt
}
