package vmmarena_test

import (
	"os"
	"syscall"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda/vmmarena"
)

func requireNativeVMMGate(t *testing.T) {
	t.Helper()
	if os.Getenv("LIB_NVIDIA_NATIVE_VMMARENA") != "1" {
		t.Skip("set LIB_NVIDIA_NATIVE_VMMARENA=1 to run native GPU VMM tests")
	}
	if os.Getenv("GPU_LOCK_HELD") == "" {
		t.Fatal("LIB_NVIDIA_NATIVE_VMMARENA=1 requires GPU_LOCK_HELD (run under gpu-lock)")
	}
}

func TestVMMArenaDMABufNative(t *testing.T) {
	requireNativeVMMGate(t)

	backend, err := vmmarena.DefaultBackend(0)
	if err != nil {
		t.Fatalf("DefaultBackend(0): %v", err)
	}
	gran, err := backend.Granularity()
	if err != nil {
		t.Fatalf("Granularity: %v", err)
	}
	arena, err := vmmarena.New(4*gran, backend)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer func() {
		if err := arena.Close(); err != nil {
			t.Errorf("Close: %v", err)
		}
	}()

	p1, err := arena.Alloc(gran)
	if err != nil {
		t.Fatalf("Alloc 1: %v", err)
	}
	fd, err := arena.ExportDMABuf(false)
	if err != nil {
		t.Fatalf("ExportDMABuf(single): %v", err)
	}
	_ = syscall.Close(fd)

	if err := arena.Free(p1); err != nil {
		t.Fatalf("Free(p1): %v", err)
	}
}

func TestDiscoverAllocationsNative(t *testing.T) {
	requireNativeVMMGate(t)

	if _, err := vmmarena.DefaultBackend(0); err != nil {
		t.Fatalf("DefaultBackend(0): %v", err)
	}
	ptr1, err := driver.MemAllocBytes(4096)
	if err != nil {
		t.Fatalf("MemAllocBytes 1: %v", err)
	}
	defer func() { _ = ptr1.Free() }()

	ptr2, err := driver.MemAllocBytes(4096)
	if err != nil {
		t.Fatalf("MemAllocBytes 2: %v", err)
	}
	defer func() { _ = ptr2.Free() }()

	allocs, err := vmmarena.DiscoverAllocations(vmmarena.DefaultAddressRangeProber(), []vmmarena.Range{
		{Name: "a", Base: ptr1, Size: 4096},
		{Name: "b", Base: ptr2, Size: 4096},
	})
	if err != nil {
		t.Fatalf("DiscoverAllocations: %v", err)
	}
	if len(allocs) != 2 {
		t.Fatalf("len(allocs) = %d, want 2", len(allocs))
	}
}
