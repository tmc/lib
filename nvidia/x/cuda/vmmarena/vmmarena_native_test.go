package vmmarena_test

import (
	"errors"
	"io"
	"os"
	"syscall"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/vmmarena"
)

func requireNativeVMMGate(t *testing.T) {
	t.Helper()
	if os.Getenv("LIB_NVIDIA_NATIVE_VMMARENA") != "1" {
		t.Skip("set LIB_NVIDIA_NATIVE_VMMARENA=1 to run native GPU VMM tests")
	}
	cudatest.EnsureLock(t)
}

func TestVMMArenaDMABufNative(t *testing.T) {
	requireNativeVMMGate(t)

	backend, err := vmmarena.DefaultBackend(0)
	if backend == nil {
		t.Fatalf("DefaultBackend(0): %v", err)
	}
	owner := backend.(io.Closer)
	t.Cleanup(func() {
		if err := owner.Close(); err != nil {
			t.Errorf("Close: %v", err)
		}
	})
	if err != nil {
		t.Fatalf("DefaultBackend(0): %v", err)
	}
	gran, err := backend.Granularity()
	if err != nil {
		t.Fatalf("Granularity: %v", err)
	}
	arena, err := vmmarena.New(4*gran, backend)
	if arena != nil {
		owner = arena
	}
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	p1, err := arena.Alloc(gran)
	if err != nil {
		t.Fatalf("Alloc 1: %v", err)
	}
	fd, err := arena.ExportDMABuf(false)
	if err != nil {
		t.Fatalf("ExportDMABuf(single): %v", err)
	}
	if err := syscall.Close(fd); err != nil {
		t.Errorf("close dma-buf: %v", err)
	}

	if err := arena.Free(p1); err != nil {
		t.Fatalf("Free(p1): %v", err)
	}
}

func TestDiscoverAllocationsNative(t *testing.T) {
	requireNativeVMMGate(t)

	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := dev.Close(); err != nil {
			t.Errorf("Close: %v", err)
		}
	})
	err = dev.WithContext(func() (err error) {
		ptr1, err := driver.MemAllocBytes(4096)
		if err != nil {
			return err
		}
		defer func() { err = errors.Join(err, ptr1.Free()) }()
		ptr2, err := driver.MemAllocBytes(4096)
		if err != nil {
			return err
		}
		defer func() { err = errors.Join(err, ptr2.Free()) }()

		allocs, err := vmmarena.DiscoverAllocations(vmmarena.DefaultAddressRangeProber(), []vmmarena.Range{
			{Name: "a", Base: ptr1, Size: 4096},
			{Name: "b", Base: ptr2, Size: 4096},
		})
		if err == nil && len(allocs) != 2 {
			t.Errorf("len(allocs) = %d, want 2", len(allocs))
		}
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
}
