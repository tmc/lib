//go:build linux && (amd64 || arm64)

package bpfload

import (
	"encoding/binary"
	"errors"
	"fmt"
	"runtime"
	"unsafe"
)

// CreateTaskStorage creates a private PID-fd-keyed BPF_MAP_TYPE_TASK_STORAGE
// map with u64 values and mandatory local BTF. Entries follow task lifetime;
// MaxEntries is zero as required by Linux. Callers must bound insertions.
// Unsupported kernels and privilege refusals are returned without fallback.
func CreateTaskStorage() (object *Object, err error) {
	defer func() {
		if err != nil && object != nil {
			err = errors.Join(err, object.Close())
			object = nil
		}
	}()
	btf, _, err := LoadBTF(taskStorageBTF(), 0)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, btf.Close()) }()
	file, err := btf.File()
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, file.Close()) }()
	attr := taskStorageAttr(int(file.Fd()))
	fd, err := call(0, unsafe.Pointer(&attr), unsafe.Sizeof(attr))
	if err != nil {
		return nil, fmt.Errorf("bpf create task storage: %w", err)
	}
	object = newObject(fd)
	return object, nil
}

// InsertTaskStorage inserts a nonzero cookie using a pidfd, never a numeric
// PID. The caller retains descriptor ownership. An existing task entry is
// refused with BPF_NOEXIST, including through another pidfd for the same task.
func (o *Object) InsertTaskStorage(pidfd int, cookie uint64) error {
	if cookie == 0 {
		return errors.New("bpf task storage: zero cookie")
	}
	value := make([]byte, 8)
	binary.LittleEndian.PutUint64(value, cookie)
	return o.taskStorageOp(2, pidfd, value)
}

// LookupTaskStorage reads the cookie for a live task selected by pidfd. It
// reads map authorization state only, not user process memory. Missing task
// storage or an exited task returns an error wrapping syscall.ENOENT.
// The caller retains descriptor ownership.
func (o *Object) LookupTaskStorage(pidfd int) (uint64, error) {
	value := make([]byte, 8)
	if err := o.taskStorageOp(1, pidfd, value); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(value), nil
}

// DeleteTaskStorage removes the task selected by pidfd. A dead task or absent
// entry returns an error wrapping syscall.ENOENT; ownership is unchanged.
func (o *Object) DeleteTaskStorage(pidfd int) error { return o.taskStorageOp(3, pidfd, nil) }
func (o *Object) taskStorageOp(command uintptr, pidfd int, value []byte) error {
	key, err := taskStorageKey(pidfd)
	if err != nil {
		return err
	}
	if o == nil {
		return ErrClosed
	}
	o.mu.Lock()
	defer o.mu.Unlock()
	if !o.open {
		return ErrClosed
	}
	info, err := mapInfo(o.fd)
	if err != nil {
		return err
	}
	if info.Type != 29 || info.KeySize != 4 || info.ValueSize != 8 {
		return errors.New("bpf task storage: incompatible map")
	}
	flags := uint64(0)
	if command == 2 {
		flags = 1
	}
	attr := struct {
		FD, Padding       uint32
		Key, Value, Flags uint64
	}{uint32(o.fd), 0, pointer(key), pointer(value), flags}
	_, err = call(command, unsafe.Pointer(&attr), unsafe.Sizeof(attr))
	runtime.KeepAlive(key)
	runtime.KeepAlive(value)
	if err != nil {
		return fmt.Errorf("bpf task storage: map operation: %w", err)
	}
	return nil
}
