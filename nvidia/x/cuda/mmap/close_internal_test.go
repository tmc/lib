package mmap

import (
	"errors"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func mappedWeights(t *testing.T) *MappedFile {
	t.Helper()
	path := writeSyntheticSafetensors(t, t.TempDir(), "w.safetensors",
		`{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`, make([]byte, 4))
	mf, err := MapReadOnly(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { mf.Close() })
	return mf
}

func TestCloseKeepsMappingWhenUnregisterFails(t *testing.T) {
	mf := mappedWeights(t)
	fail := errors.New("unregister failed")
	mf.unregister = func() error { return fail }
	if err := mf.Close(); !errors.Is(err, fail) {
		t.Fatalf("Close err = %v, want %v", err, fail)
	}
	if mf.closed || mf.fm == nil || mf.data == nil {
		t.Fatal("host mapping released although unregister failed")
	}
	_ = mf.data[0] // must still be mapped
	mf.unregister = func() error { return nil }
	if err := mf.Close(); err != nil {
		t.Fatalf("retry Close: %v", err)
	}
	if !mf.closed || mf.fm != nil {
		t.Fatal("retry did not release mapping")
	}
}

type failedRegistration struct {
	error
	close func() error
}

func (e *failedRegistration) Close() error { return e.close() }

func TestDevicePtrAfterUnregister(t *testing.T) {
	m := mappedWeights(t)
	defer m.Close()
	// Model a successful registration whose device slice was closed
	// through an alias. Ptr reports zero for such a slice.
	attr := func(driver.DeviceAttribute) (int, error) { return 1, nil }
	err := m.register(new(cuda.Device), attr, func(*cuda.Device, []byte, uint32) (cuda.Slice[byte], error) {
		return cuda.Slice[byte]{}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if ptr, err := m.DevicePtr("w"); ptr != 0 || !errors.Is(err, cuda.ErrHardwarePending) {
		t.Fatalf("DevicePtr after unregister = %#x, %v, want 0, ErrHardwarePending", ptr, err)
	}
}

func TestRegisterRetainsPendingCleanup(t *testing.T) {
	m := mappedWeights(t)
	fm := m.fm
	dev := new(cuda.Device)
	attr := func(driver.DeviceAttribute) (int, error) { return 1, nil }
	register := func(result error) error {
		return m.register(dev, attr, func(*cuda.Device, []byte, uint32) (cuda.Slice[byte], error) {
			return cuda.Slice[byte]{}, result
		})
	}
	// A failure before registration leaves the file available for retry.
	failed := errors.New("registration failed")
	if err := register(failed); !errors.Is(err, failed) {
		t.Fatalf("Register = %v, want %v", err, failed)
	}
	if _, _, err := m.TensorBytes("w"); err != nil {
		t.Fatalf("TensorBytes after registration failure: %v", err)
	}

	unregisterErr := errors.New("unregister failed")
	attempts := 0
	pending := &failedRegistration{failed, func() error {
		if fm.Len() == 0 {
			t.Fatal("file unmapped before unregister")
		}
		attempts++
		if attempts == 1 {
			return unregisterErr
		}
		return nil
	}}
	if err := register(errors.Join(failed, pending)); !errors.Is(err, pending) {
		t.Fatalf("Register = %v, want pending cleanup", err)
	}
	if err := register(failed); err == nil || errors.Is(err, failed) {
		t.Fatalf("Register reused the mapping with cleanup pending: %v", err)
	}
	if err := m.BindDevice(uint64(m.layout.PageSize), MemHostRegisterDeviceMap|MemHostRegisterReadOnly); err == nil {
		t.Fatal("BindDevice reused the mapping with cleanup pending")
	}
	if err := m.Close(); !errors.Is(err, unregisterErr) {
		t.Fatalf("Close = %v, want %v", err, unregisterErr)
	}
	if fm.Len() == 0 || m.closed {
		t.Fatal("failed Close released the mapping")
	}
	if _, _, err := m.TensorBytes("w"); err == nil {
		t.Fatal("TensorBytes reused the mapping after failed Close")
	}
	if err := m.Close(); err != nil {
		t.Fatalf("retry Close: %v", err)
	}
	if err := m.Close(); err != nil {
		t.Fatalf("repeat Close: %v", err)
	}
	if fm.Len() != 0 || m.unregister != nil || attempts != 2 {
		t.Fatalf("mapped bytes = %d, cleanup pending = %t, attempts = %d, want 0, false, 2", fm.Len(), m.unregister != nil, attempts)
	}
}
