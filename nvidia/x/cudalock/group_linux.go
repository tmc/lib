package cudalock

import (
	"bytes"
	"os"
	"strconv"
)

// groupAlive reports whether any non-zombie process is in process group pgid.
// It scans /proc, matching the gpu-lock script's ps-based check, and falls
// back to kill(-pgid, 0) when /proc cannot be read.
func groupAlive(pgid int) bool {
	entries, err := os.ReadDir("/proc")
	if err != nil {
		return killGroupAlive(pgid)
	}
	for _, e := range entries {
		if _, err := strconv.Atoi(e.Name()); err != nil {
			continue
		}
		data, err := os.ReadFile("/proc/" + e.Name() + "/stat")
		if err != nil {
			continue // exited during the scan
		}
		// Fields after the parenthesized command: state ppid pgrp ...
		i := bytes.LastIndexByte(data, ')')
		if i < 0 {
			continue
		}
		f := bytes.Fields(data[i+1:])
		if len(f) < 3 || string(f[0]) == "Z" {
			continue
		}
		if g, err := strconv.Atoi(string(f[2])); err == nil && g == pgid {
			return true
		}
	}
	return false
}
