//go:build !linux

package nvl72

import "runtime"

// pinC2CWorkerThread reports that the thread was not pinned: this GOOS has
// no sched_setaffinity. The caller holds the thread with
// runtime.LockOSThread.
func pinC2CWorkerThread(cpu int) (pinned bool, note string) {
	return false, "runtime.LockOSThread only: no sched_setaffinity on " + runtime.GOOS
}
