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
