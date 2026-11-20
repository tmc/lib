//go:build !unix

package main

import "os/exec"

func setGroup(cmd *exec.Cmd) {}

// signalGroup kills cmd's process; without process groups its children
// are not reached.
func signalGroup(cmd *exec.Cmd, kill bool) {
	cmd.Process.Kill()
}

func groupAlive(cmd *exec.Cmd) bool { return false }
