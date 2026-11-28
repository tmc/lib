package lock

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"syscall"
)

// ObserveInheritedJob checks the current process is in the inherited GPU lease job.
func ObserveInheritedJob() (Owner, JobIdentity, error) {
	owner, err := Inherited(os.Getenv)
	if err != nil {
		return Owner{}, JobIdentity{}, errors.New("cannot establish inherited GPU lease")
	}
	group, err := syscall.Getpgid(0)
	if err != nil {
		return Owner{}, JobIdentity{}, fmt.Errorf("read GPU lease process group: %w", err)
	}
	ownerDigest, err := readOwnerDigest(filepath.Join(DefaultDir(), "owner"), owner)
	if err != nil {
		return Owner{}, JobIdentity{}, err
	}
	current, err := checkProcessGroup(owner, os.Getpid(), group, readProcess)
	if err != nil {
		return Owner{}, JobIdentity{}, err
	}
	if again, err := readOwnerDigest(filepath.Join(DefaultDir(), "owner"), owner); err != nil || again != ownerDigest {
		return Owner{}, JobIdentity{}, errors.New("GPU lease owner record changed while checking ancestry")
	}
	current.ownerDigest = ownerDigest
	return owner, current, nil
}
