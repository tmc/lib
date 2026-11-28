// Package gpulease checks inherited Linux GPU lease process custody.
package gpulease

import "github.com/tmc/lib/nvidia/x/cuda/lock"

// Identity binds the raw owner record and process generations.
type Identity = lock.JobIdentity

// Observe checks that the current process belongs to the inherited GPU lease job.
func Observe() (lock.Owner, Identity, error) {
	return lock.ObserveInheritedJob()
}
