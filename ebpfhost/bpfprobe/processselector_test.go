package bpfprobe

import (
	"errors"
	"syscall"
	"testing"
)

type fakeProcessHandle struct {
	fd     uintptr
	closed int
}

func (h *fakeProcessHandle) Fd() uintptr  { return h.fd }
func (h *fakeProcessHandle) Close() error { h.closed++; return nil }

type fakeTaskAuthorization struct {
	insertErr, deleteErr error
	insertFD, deleteFD   int
	cookie               uint64
}

func (a *fakeTaskAuthorization) InsertTaskStorage(fd int, cookie uint64) error {
	a.insertFD = fd
	a.cookie = cookie
	return a.insertErr
}
func (a *fakeTaskAuthorization) DeleteTaskStorage(fd int) error { a.deleteFD = fd; return a.deleteErr }
func TestProcessSelectorOwnedHandle(t *testing.T) {
	caller := &fakeProcessHandle{fd: 11}
	duplicate := &fakeProcessHandle{fd: 71}
	storage := &fakeTaskAuthorization{}
	owner := &processSelector{storage: storage, duplicate: func(fd int) (processHandle, error) {
		if fd != int(caller.fd) {
			t.Fatal(fd)
		}
		return duplicate, nil
	}}
	if err := owner.allow(11, 123); err != nil {
		t.Fatal(err)
	}
	if storage.insertFD != 71 || storage.cookie != 123 || caller.closed != 0 {
		t.Fatal("borrowed caller descriptor")
	}
	caller.fd = 99 // Caller closed/reused its original descriptor number.
	if err := owner.remove(11); err != nil {
		t.Fatal(err)
	}
	if storage.deleteFD != 71 || duplicate.closed != 1 || caller.closed != 0 {
		t.Fatal("revocation followed reused caller fd")
	}
	if err := owner.close(); err != nil {
		t.Fatal(err)
	}
	if err := owner.close(); err != nil {
		t.Fatal(err)
	}
	if duplicate.closed != 1 {
		t.Fatal("duplicate closed twice")
	}
}
func TestProcessSelectorFailures(t *testing.T) {
	for _, failure := range []string{"duplicate", "insert", "delete", "dead_task"} {
		t.Run(failure, func(t *testing.T) {
			handle := &fakeProcessHandle{fd: 71}
			storage := &fakeTaskAuthorization{}
			owner := &processSelector{storage: storage, duplicate: func(int) (processHandle, error) {
				if failure == "duplicate" {
					return nil, syscall.EBADF
				}
				return handle, nil
			}}
			if failure == "insert" {
				storage.insertErr = syscall.EPERM
			}
			err := owner.allow(11, 123)
			if failure == "duplicate" || failure == "insert" {
				if err == nil || len(owner.handles) != 0 {
					t.Fatal("retained refused admission", err)
				}
				if failure == "insert" && handle.closed != 1 {
					t.Fatal("leaked duplicate")
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if failure == "delete" {
				storage.deleteErr = syscall.EPERM
				if err := owner.remove(11); err == nil || handle.closed != 0 || len(owner.handles) != 1 {
					t.Fatal("lost failed-revocation ownership", err)
				}
			}
			if failure == "dead_task" {
				storage.deleteErr = syscall.ENOENT
				if err := owner.remove(11); err != nil || handle.closed != 1 {
					t.Fatal("dead task cleanup", err)
				}
			}
			if err := owner.close(); err != nil && !errors.Is(err, syscall.ENOENT) {
				t.Fatal(err)
			}
			if handle.closed != 1 {
				t.Fatal("owner failed to close duplicate")
			}
		})
	}
}
