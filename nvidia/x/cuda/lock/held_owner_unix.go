//go:build darwin || linux

package lock

import (
	"errors"
	"io"
	"os"
	"syscall"
)

const maxHeldOwnerSize = 64 << 10

func readHeldOwner(path string) ([]byte, error) {
	// Follow symlinks as before, but check the opened record before reading.
	fd, err := syscall.Open(path, syscall.O_RDONLY|syscall.O_NONBLOCK|syscall.O_CLOEXEC, 0)
	if err != nil {
		return nil, err
	}
	f := os.NewFile(uintptr(fd), path)
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Size() > maxHeldOwnerSize {
		return nil, errors.New("owner is not a bounded regular file")
	}
	data, err := io.ReadAll(io.LimitReader(f, maxHeldOwnerSize+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) != info.Size() {
		return nil, errors.New("owner size changed during read")
	}
	return data, nil
}
