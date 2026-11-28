//go:build !linux

package lock

import "errors"

// ObserveInheritedJob checks that the current process belongs to the inherited GPU lease job.
func ObserveInheritedJob() (Owner, JobIdentity, error) {
	return Owner{}, JobIdentity{}, errors.New("requires an inherited Linux GPU lease")
}
