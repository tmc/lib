package bpfprobe

import (
	"errors"
	"syscall"
)

type processHandle interface {
	Fd() uintptr
	Close() error
}
type taskAuthorization interface {
	InsertTaskStorage(int, uint64) error
	DeleteTaskStorage(int) error
	LookupTaskStorage(int) (uint64, error)
}

// processSelector owns only duplicate pidfds. Injecting the duplicate and map
// operations makes descriptor ownership and syscall failure paths testable
// without opening pidfds or creating BPF objects on the host.
type processSelector struct {
	duplicate func(int) (processHandle, error)
	storage   taskAuthorization
	handles   map[int]processHandle
	closed    bool
	closeErr  error
}

func (s *processSelector) allow(pidfd int, cookie uint64) error {
	if s.closed || s.storage == nil || s.duplicate == nil {
		return errors.New("bpf probe: inactive process selector")
	}
	if _, ok := s.handles[pidfd]; ok {
		return errors.New("bpf probe: pidfd handle already owned")
	}
	handle, err := s.duplicate(pidfd)
	if err != nil {
		return err
	}
	if err := s.storage.InsertTaskStorage(int(handle.Fd()), cookie); err != nil {
		return errors.Join(err, handle.Close())
	}
	if s.handles == nil {
		s.handles = make(map[int]processHandle)
	}
	s.handles[pidfd] = handle
	return nil
}
func (s *processSelector) remove(pidfd int, expected uint64) error {
	if s.closed || s.storage == nil {
		return errors.New("bpf probe: inactive process selector")
	}
	handle, ok := s.handles[pidfd]
	if !ok {
		return errors.New("bpf probe: unowned pidfd handle")
	}
	if expected == 0 {
		return errors.New("bpf probe: zero expected process cookie")
	}
	cookie, err := s.storage.LookupTaskStorage(int(handle.Fd()))
	if err != nil && !errors.Is(err, syscall.ENOENT) {
		return err
	}
	// A pidfd can follow a TGID replacement after nonleader exec. Never delete
	// storage belonging to a separately admitted replacement leader.
	if err == nil && cookie == expected {
		err = s.storage.DeleteTaskStorage(int(handle.Fd()))
		if err != nil && !errors.Is(err, syscall.ENOENT) {
			return err
		}
	}
	if err := handle.Close(); err != nil {
		return err
	}
	delete(s.handles, pidfd)
	return nil
}
func (s *processSelector) cookie(pidfd int) (uint64, error) {
	if s.closed || s.storage == nil {
		return 0, errors.New("bpf probe: inactive process selector")
	}
	handle, ok := s.handles[pidfd]
	if !ok {
		return 0, errors.New("bpf probe: unowned pidfd handle")
	}
	return s.storage.LookupTaskStorage(int(handle.Fd()))
}
func (s *processSelector) close() error {
	if s == nil {
		return nil
	}
	if s.closed {
		return s.closeErr
	}
	s.closed = true
	var errs []error
	for _, handle := range s.handles {
		errs = append(errs, handle.Close())
	}
	s.handles = nil
	s.closeErr = errors.Join(errs...)
	return s.closeErr
}
