package mmap

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

func requireNativeMmap(t *testing.T) {
	t.Helper()
	if os.Getenv("LIB_NVIDIA_NATIVE_MMAP") != "1" {
		t.Skip("set LIB_NVIDIA_NATIVE_MMAP=1 to run native cuFile batch GDS tests")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate open without inherited gpu lock: %v", err)
	}
}

func TestCuFileBatchNative(t *testing.T) {
	requireNativeMmap(t)
	tr, err := ProbeGDS()
	t.Logf("ProbeGDS: transport=%+v err=%v", tr, err)

	dev := cudatest.RequireDevice(t)

	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("new stream: %v", err)
	}
	defer stream.Close()

	const size = 64 * 1024
	dst, err := cuda.Alloc[byte](dev, size)
	if err != nil {
		t.Fatalf("alloc device memory: %v", err)
	}
	defer dst.Close()

	mem, err := NewMemory(dst, stream)
	if err != nil {
		t.Fatalf("NewMemory: %v", err)
	}
	defer mem.Close()

	data := pattern(99, size)
	path := filepath.Join(t.TempDir(), "weights.bin")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatalf("write fixture: %v", err)
	}

	res, err := Load(context.Background(), mem, []Range{{Name: "w", File: path, Offset: 0, Len: size, Dst: 0}}, Options{
		Backend:   CuFile,
		Verify:    VerifyAll,
		Chunk:     16 * 1024,
		BatchSize: 4,
	})
	if err != nil {
		t.Fatalf("Load(CuFile, BatchSize=4): %v", err)
	}
	t.Logf("native cuFile batch result: %s (%s)", res, res.ModeEvidence)
}
