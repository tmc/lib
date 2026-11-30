//go:build linux

package scoredartifact

import (
	"fmt"
	"os"

	"golang.org/x/sys/unix"
)

const readOnlySeals = unix.F_SEAL_SEAL | unix.F_SEAL_WRITE | unix.F_SEAL_SHRINK | unix.F_SEAL_GROW

func canSeal() error {
	f, err := seal("gate7-probe", []byte("probe"))
	if err != nil {
		return err
	}
	return f.Close()
}

func seal(name string, raw []byte) (*os.File, error) {
	fd, err := unix.MemfdCreate(name, unix.MFD_CLOEXEC|unix.MFD_ALLOW_SEALING|unix.MFD_EXEC)
	if err != nil {
		return nil, fmt.Errorf("create sealed artifact %s: %w", name, err)
	}
	f := os.NewFile(uintptr(fd), name)
	defer f.Close()
	if _, err := f.Write(raw); err != nil {
		return nil, err
	}
	if err := f.Chmod(0o500); err != nil {
		return nil, err
	}
	if _, err := unix.FcntlInt(f.Fd(), unix.F_ADD_SEALS, readOnlySeals); err != nil {
		return nil, err
	}
	return reopen(f)
}

func verifySeals(f *os.File) error {
	got, err := unix.FcntlInt(f.Fd(), unix.F_GET_SEALS, 0)
	if err != nil {
		return fmt.Errorf("check seals on %s: %w", f.Name(), err)
	}
	if got&readOnlySeals != readOnlySeals {
		return fmt.Errorf("artifact %s is writable", f.Name())
	}
	return nil
}

func reopen(f *os.File) (*os.File, error) {
	return os.Open(fmt.Sprintf("/proc/self/fd/%d", f.Fd()))
}
