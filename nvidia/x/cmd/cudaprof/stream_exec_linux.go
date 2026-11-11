package main

import "syscall"

// Replace the launcher so target signals, exit status, and resource accounting
// do not depend on a supervising Go process in the measured cgroup.
func execStreamTarget(path string, args, env []string) error {
	return syscall.Exec(path, args, env)
}
