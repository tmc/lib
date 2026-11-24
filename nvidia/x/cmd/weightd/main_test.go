//go:build !windows

package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"golang.org/x/sys/unix"

	"github.com/tmc/lib/nvidia/x/cuda/weightipc"
	"github.com/tmc/lib/nvidia/x/host/safetensors"
)

type cmdFakeDriver struct {
	mu         sync.Mutex
	nextHandle uint64
	nextPtr    weightipc.DevicePtr
	vmmBacking map[uint64][]byte
	vmmByIno   map[uint64]uint64
	ipcBacking map[weightipc.IPCHandle][]byte
	mappings   map[weightipc.DevicePtr][]byte
}

func newCmdFakeDriver() *cmdFakeDriver {
	return &cmdFakeDriver{
		nextHandle: 1,
		nextPtr:    0x20000000,
		vmmBacking: make(map[uint64][]byte),
		vmmByIno:   make(map[uint64]uint64),
		ipcBacking: make(map[weightipc.IPCHandle][]byte),
		mappings:   make(map[weightipc.DevicePtr][]byte),
	}
}

func (f *cmdFakeDriver) DeviceUUID(device int) (string, error) {
	return fmt.Sprintf("GPU-00000000-0000-0000-0000-%012d", device), nil
}

func (f *cmdFakeDriver) VMMGranularity(int) (int64, error) { return 4096, nil }

func (f *cmdFakeDriver) CreateVMM(device int, size int64) (uint64, int, weightipc.DevicePtr, error) {
	tmp, err := os.CreateTemp("", "weightd-fake-*")
	if err != nil {
		return 0, -1, 0, err
	}
	path := tmp.Name()
	fd, err := unix.Dup(int(tmp.Fd()))
	_ = tmp.Close()
	_ = os.Remove(path)
	if err != nil {
		return 0, -1, 0, err
	}
	var st unix.Stat_t
	if err := unix.Fstat(fd, &st); err != nil {
		_ = unix.Close(fd)
		return 0, -1, 0, err
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	h := f.nextHandle
	f.nextHandle++
	buf := make([]byte, size)
	f.vmmBacking[h] = buf
	f.vmmByIno[st.Ino] = h
	ptr := f.nextPtr
	f.nextPtr += weightipc.DevicePtr(size + 0x10000)
	f.mappings[ptr] = buf
	return h, fd, ptr, nil
}

func (f *cmdFakeDriver) ImportVMM(device int, fd int, size int64, access weightipc.Access) (weightipc.DevicePtr, error) {
	var st unix.Stat_t
	if err := unix.Fstat(fd, &st); err != nil {
		return 0, err
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	buf := f.vmmBacking[f.vmmByIno[st.Ino]]
	ptr := f.nextPtr
	f.nextPtr += weightipc.DevicePtr(size + 0x10000)
	f.mappings[ptr] = buf
	return ptr, nil
}

func (f *cmdFakeDriver) UnmapVMM(ptr weightipc.DevicePtr, size int64) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	delete(f.mappings, ptr)
	return nil
}

func (f *cmdFakeDriver) ReleaseVMM(handle uint64) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	delete(f.vmmBacking, handle)
	return nil
}

func (f *cmdFakeDriver) AllocIPC(device int, size int64) (weightipc.DevicePtr, int64, weightipc.IPCHandle, error) {
	aligned, err := weightipc.RoundUp(size, 4096)
	if err != nil {
		return 0, 0, weightipc.IPCHandle{}, err
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	var h weightipc.IPCHandle
	binary.LittleEndian.PutUint64(h[:8], f.nextHandle)
	f.nextHandle++
	buf := make([]byte, aligned)
	f.ipcBacking[h] = buf
	ptr := f.nextPtr
	f.nextPtr += weightipc.DevicePtr(aligned + 0x10000)
	f.mappings[ptr] = buf
	return ptr, aligned, h, nil
}

func (f *cmdFakeDriver) FreeIPC(ptr weightipc.DevicePtr) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	delete(f.mappings, ptr)
	return nil
}

func (f *cmdFakeDriver) OpenIPC(device int, handle weightipc.IPCHandle) (weightipc.DevicePtr, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	buf, ok := f.ipcBacking[handle]
	if !ok {
		return 0, errors.New("unknown ipc handle")
	}
	ptr := f.nextPtr
	f.nextPtr += weightipc.DevicePtr(int64(len(buf)) + 0x10000)
	f.mappings[ptr] = buf
	return ptr, nil
}

func (f *cmdFakeDriver) CloseIPC(ptr weightipc.DevicePtr) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	delete(f.mappings, ptr)
	return nil
}

func (f *cmdFakeDriver) CopyHtoD(dst weightipc.DevicePtr, src []byte) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	for base, buf := range f.mappings {
		if dst >= base && int(dst-base)+len(src) <= len(buf) {
			copy(buf[int(dst-base):], src)
			return nil
		}
	}
	return errors.New("unmapped dst")
}

func (f *cmdFakeDriver) CopyDtoH(dst []byte, src weightipc.DevicePtr) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	for base, buf := range f.mappings {
		if src >= base && int(src-base)+len(dst) <= len(buf) {
			copy(dst, buf[int(src-base):])
			return nil
		}
	}
	return errors.New("unmapped src")
}

func TestWeightdServeAndCheck(t *testing.T) {
	drv := newCmdFakeDriver()
	modelDir := t.TempDir()
	f, err := os.Create(filepath.Join(modelDir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	err = safetensors.Write(f, []safetensors.Tensor{
		{Name: "model.layers.0.weight", Dtype: safetensors.F32, Shape: []int{16}, Data: bytes.Repeat([]byte{0x42}, 64)},
		{Name: "model.layers.1.weight", Dtype: safetensors.F32, Shape: []int{16}, Data: bytes.Repeat([]byte{0x24}, 64)},
	}, nil)
	_ = f.Close()
	if err != nil {
		t.Fatal(err)
	}

	sockDir, err := os.MkdirTemp("", "wd-")
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(sockDir)
	sock := filepath.Join(sockDir, "w.sock")

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	var srvOut, srvErr bytes.Buffer
	done := make(chan error, 1)
	go func() {
		done <- run(ctx, []string{
			"-model", modelDir,
			"-filter", "model.layers.0.*",
			"-mode", "vmm",
			"-sock", sock,
		}, &srvOut, &srvErr, drv)
	}()

	// Wait for socket to appear with 0600 permissions.
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if fi, err := os.Stat(sock); err == nil && fi.Mode()&os.ModeSocket != 0 {
			if perm := fi.Mode().Perm(); perm != 0o600 {
				t.Fatalf("socket perm = %#o, want 0600", perm)
			}
			break
		}
		time.Sleep(10 * time.Millisecond)
	}

	var checkOut, checkErr bytes.Buffer
	if err := run(context.Background(), []string{"-check", sock}, &checkOut, &checkErr, drv); err != nil {
		t.Fatalf("weightd -check failed: %v (stderr=%s)", err, checkErr.String())
	}
	if !strings.Contains(checkOut.String(), "ok mode=vmm") || !strings.Contains(checkOut.String(), "tensors=1") {
		t.Fatalf("unexpected -check output: %q", checkOut.String())
	}

	cancel()
	if err := <-done; err != nil {
		t.Fatalf("weightd serve returned error: %v", err)
	}
}
