package main

import (
	"os"
	"strconv"
	"strings"
)

// commandsAreCheap says reading a command line costs one small file read,
// so every capture does it.
const commandsAreCheap = true

// processCommand returns the command line of a running process, its
// arguments joined by spaces, or "" when it cannot be read.
func processCommand(pid int) string {
	data, err := os.ReadFile("/proc/" + strconv.Itoa(pid) + "/cmdline")
	if err != nil {
		return ""
	}
	return strings.TrimSpace(strings.ReplaceAll(string(data), "\x00", " "))
}

// processStarted returns the start time of a running process in clock
// ticks since boot, field 22 of /proc/PID/stat, or "" when it cannot be
// read. Two processes that held the same pid have different start times.
func processStarted(pid int) string {
	data, err := os.ReadFile("/proc/" + strconv.Itoa(pid) + "/stat")
	if err != nil {
		return ""
	}
	// The command name, field 2, is parenthesized and may hold spaces and
	// parentheses, so the fields are counted after its last ')'.
	i := strings.LastIndexByte(string(data), ')')
	if i < 0 {
		return ""
	}
	fields := strings.Fields(string(data[i+1:]))
	// fields[0] is field 3, so field 22 is fields[19].
	if len(fields) < 20 {
		return ""
	}
	return fields[19]
}
