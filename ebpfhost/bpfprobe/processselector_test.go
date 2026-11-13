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
	lookupErr            error
	lookupFD             int
	deleteCalls          int
	insertFD, deleteFD   int
	cookie               uint64
}

func (a *fakeTaskAuthorization) InsertTaskStorage(fd int, cookie uint64) error {
	a.insertFD = fd
	a.cookie = cookie
	return a.insertErr
}
func (a *fakeTaskAuthorization) DeleteTaskStorage(fd int) error {
	a.deleteFD = fd
	a.deleteCalls++
	if a.deleteErr == nil {
		a.cookie = 0
	}
	return a.deleteErr
}
func (a *fakeTaskAuthorization) LookupTaskStorage(fd int) (uint64, error) {
	a.lookupFD = fd
	return a.cookie, a.lookupErr
}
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
	if err := owner.remove(11, 123); err != nil {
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
				if err := owner.remove(11, 123); err == nil || handle.closed != 0 || len(owner.handles) != 1 {
					t.Fatal("lost failed-revocation ownership", err)
				}
			}
			if failure == "dead_task" {
				storage.deleteErr = syscall.ENOENT
				if err := owner.remove(11, 123); err != nil || handle.closed != 1 {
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

func TestProcessSelectorQueryPinnedHandle(t *testing.T) {
	caller := &fakeProcessHandle{fd: 11}
	duplicate := &fakeProcessHandle{fd: 71}
	storage := &fakeTaskAuthorization{}
	owner := &processSelector{storage: storage, duplicate: func(int) (processHandle, error) { return duplicate, nil }}
	if err := owner.allow(11, 123); err != nil {
		t.Fatal(err)
	}
	caller.fd = 99 // A replacement process acquired a reused caller fd number.
	cookie, err := owner.cookie(11)
	if err != nil || cookie != 123 || storage.lookupFD != 71 || caller.closed != 0 {
		t.Fatal("query did not use canonical duplicate", cookie, err, storage.lookupFD)
	}
	storage.lookupErr = syscall.ENOENT // New TGID leader has no old task storage.
	if _, err := owner.cookie(11); !errors.Is(err, syscall.ENOENT) {
		t.Fatal("lost missing-leader result", err)
	}
	storage.lookupErr = syscall.EBADF
	if _, err := owner.cookie(11); !errors.Is(err, syscall.EBADF) {
		t.Fatal("lost lookup failure", err)
	}
	if _, err := owner.cookie(99); err == nil {
		t.Fatal("queried unowned caller descriptor")
	}
	if err := owner.close(); err != nil {
		t.Fatal(err)
	}
	if _, err := owner.cookie(11); err == nil {
		t.Fatal("queried closed selector")
	}
	if duplicate.closed != 1 || caller.closed != 0 {
		t.Fatal("query changed descriptor ownership")
	}
}

func TestProcessSelectorRemoveCookieOwnership(t *testing.T) {
	for _, mode := range []string{"owned", "replacement", "zero_cookie", "missing", "lookup_error"} {
		t.Run(mode, func(t *testing.T) {
			caller := &fakeProcessHandle{fd: 11}
			duplicate := &fakeProcessHandle{fd: 71}
			storage := &fakeTaskAuthorization{}
			owner := &processSelector{storage: storage, duplicate: func(int) (processHandle, error) { return duplicate, nil }}
			if err := owner.allow(11, 123); err != nil {
				t.Fatal(err)
			}
			caller.fd = 99 // Original descriptor number can now refer to another process.
			switch mode {
			case "replacement":
				storage.cookie = 456
			case "zero_cookie":
				storage.cookie = 0
			case "missing":
				storage.lookupErr = syscall.ENOENT
			case "lookup_error":
				storage.lookupErr = syscall.EPERM
			}
			err := owner.remove(11, 123)
			if storage.lookupFD != 71 {
				t.Fatal("lookup followed caller fd reuse", storage.lookupFD)
			}
			if mode == "lookup_error" {
				if !errors.Is(err, syscall.EPERM) || duplicate.closed != 0 || len(owner.handles) != 1 || storage.deleteCalls != 0 {
					t.Fatal("uncertain lookup discarded ownership", err, duplicate.closed, len(owner.handles), storage.deleteCalls)
				}
			} else {
				if err != nil || duplicate.closed != 1 || len(owner.handles) != 0 {
					t.Fatal("old admission cleanup", err, duplicate.closed, len(owner.handles))
				}
				if mode == "owned" {
					if storage.deleteCalls != 1 || storage.deleteFD != 71 || storage.cookie != 0 {
						t.Fatal("owned storage not revoked")
					}
				} else if storage.deleteCalls != 0 {
					t.Fatal("deleted unowned replacement storage", mode)
				}
				if mode == "replacement" && storage.cookie != 456 {
					t.Fatal("replacement admission destroyed")
				}
			}
			if caller.closed != 0 {
				t.Fatal("caller descriptor was closed")
			}
			if err := owner.close(); err != nil {
				t.Fatal(err)
			}
			if duplicate.closed != 1 {
				t.Fatal("cleanup closed duplicate more than once")
			}
		})
	}
}
