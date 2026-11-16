//go:build linux

package nvl72

import (
	"fmt"

	"golang.org/x/sys/unix"
)

// pinC2CWorkerThread pins the calling OS thread to cpu and reports what it
// did. The caller must hold the thread with runtime.LockOSThread and must
// not unlock it, so that the pinned thread exits with its goroutine rather
// than returning to the scheduler with a narrowed affinity.
func pinC2CWorkerThread(cpu int) (pinned bool, note string) {
	if cpu < 0 {
		return false, "runtime.LockOSThread only: no cpu chosen (no cpufreq in sysfs and CUDA_NVL72_DOORBELL_CPU unset)"
	}
	var set unix.CPUSet
	set.Set(cpu)
	if err := unix.SchedSetaffinity(0, &set); err != nil {
		return false, fmt.Sprintf("runtime.LockOSThread only: sched_setaffinity cpu %d: %v", cpu, err)
	}
	var got unix.CPUSet
	if err := unix.SchedGetaffinity(0, &got); err != nil {
		return false, fmt.Sprintf("runtime.LockOSThread only: sched_getaffinity after pinning cpu %d: %v", cpu, err)
	}
	if got.Count() != 1 || !got.IsSet(cpu) {
		return false, fmt.Sprintf("runtime.LockOSThread only: affinity after pinning cpu %d has %d cpus", cpu, got.Count())
	}
	return true, fmt.Sprintf("sched_setaffinity: thread pinned to cpu %d", cpu)
}
