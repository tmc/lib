//go:build !darwin && !linux

package lock

import (
	"errors"
	"os"
)

type leaseProbe uint8

const (
	leaseAbsent leaseProbe = iota
	leaseHeld
	leaseDead
	leaseUnsupported
)

func leasePath(dir string) string {
	return dir + ".lease"
}

func acquireLeaseFile(string) (*os.File, error) {
	return nil, errors.New("advisory lease requires Linux or Darwin")
}

func closeLeaseFile(*os.File) error {
	return nil
}

func probeLeaseFile(string) leaseProbe {
	return leaseUnsupported
}

func dirOwnedByCurrentUser(os.FileInfo) bool {
	return true
}
