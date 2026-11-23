//go:build !linux

package main

import (
	"os/exec"
	"strconv"
	"strings"
)

// commandsAreCheap is false where a command line costs a ps(1) run, so only
// a capture that selects by command reads them.
const commandsAreCheap = false

// processCommand returns the command line of a running process as ps
// prints it, or "" when it cannot be read.
func processCommand(pid int) string {
	out, err := exec.Command("ps", "-o", "command=", "-p", strconv.Itoa(pid)).Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
}

// processStarted returns "": where a command line costs a ps(1) run, the
// watch reads each one once and does not read it again.
func processStarted(pid int) string { return "" }
