//go:build darwin || linux

package lock

import (
	"errors"
	"os"
	"syscall"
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

func acquireLeaseFile(dir string) (*os.File, error) {
	path := leasePath(dir)
	fd, err := syscall.Open(path, syscall.O_RDWR|syscall.O_CREAT|syscall.O_CLOEXEC|syscall.O_NOFOLLOW, 0600)
	if err != nil {
		return nil, err
	}
	f := os.NewFile(uintptr(fd), path)
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		_ = f.Close()
		return nil, err
	}
	return f, nil
}

func closeLeaseFile(f *os.File) error {
	if f == nil {
		return nil
	}
	unlockErr := syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
	closeErr := f.Close()
	return errors.Join(unlockErr, closeErr)
}

func probeLeaseFile(dir string) leaseProbe {
	path := leasePath(dir)
	fd, err := syscall.Open(path, syscall.O_RDWR|syscall.O_CLOEXEC|syscall.O_NOFOLLOW, 0)
	if err != nil {
		if errors.Is(err, syscall.ENOENT) || errors.Is(err, os.ErrNotExist) {
			return leaseAbsent
		}
		return leaseUnsupported
	}
	f := os.NewFile(uintptr(fd), path)
	defer func() { _ = f.Close() }()

	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		if guardBusy(err) {
			return leaseHeld
		}
		return leaseUnsupported
	}
	_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
	return leaseDead
}

func dirOwnedByCurrentUser(info os.FileInfo) bool {
	st, ok := info.Sys().(*syscall.Stat_t)
	return ok && int(st.Uid) == os.Getuid()
}
