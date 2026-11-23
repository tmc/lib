package tier_test

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/nn/kv/tier"
)

// TestNVMeThreeTierNative qualifies CUDAMover + NVMeStore + Manager on a real
// CUDA GPU across all three tiers (VRAM -> pinned CPU RAM -> NVMe SSD -> RAM ->
// VRAM). It stays skipped on host builds unless KVTIER_NATIVE=1 is set under
// gpu-lock.
func TestNVMeThreeTierNative(t *testing.T) {
	if os.Getenv("KVTIER_NATIVE") != "1" {
		t.Skip("native qualification pending: set KVTIER_NATIVE=1 under gpu-lock to run on GPU")
	}
	if os.Getenv("GPU_LOCK_DISABLED") != "" || os.Getenv("CUDATEST_NO_LOCK") != "" {
		t.Fatal("native gate refuses GPU lock bypass flags")
	}
	lockOwner, err := lock.Inherited(os.Getenv)
	if err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}
	t.Cleanup(func() {
		current, err := lock.Inherited(os.Getenv)
		if err != nil || current.PID != lockOwner.PID || current.Epoch != lockOwner.Epoch {
			t.Errorf("inherited GPU lock owner changed during native test: %v", err)
		}
	})

	_, _ = cudatest.NVCC(t)

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	dev, owner := cudatest.RequireOwned(ctx, t)
	name, err := dev.Name()
	if err != nil {
		t.Fatalf("device name: %v", err)
	}
	maj, min, err := dev.ComputeCapability()
	if err != nil {
		t.Fatalf("compute capability: %v", err)
	}
	t.Logf("device=%q sm_%d%d", name, maj, min)

	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatalf("user home dir: %v", err)
	}
	tmpBase := filepath.Join(home, "tmp")
	if err := os.MkdirAll(tmpBase, 0o700); err != nil {
		t.Fatalf("mkdir %s: %v", tmpBase, err)
	}
	dir, err := os.MkdirTemp(tmpBase, "kvtier-native-")
	if err != nil {
		t.Fatalf("mkdirtemp under ~/tmp: %v", err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })

	const blockBytes = 4096
	cudaMover, err := tier.NewCUDAMover(tier.CUDAMoverConfig{
		Device:       dev,
		Slots:        2,
		BlockBytes:   blockBytes,
		StagingSlabs: 2,
	})
	if cudaMover != nil {
		owner.Defer(cudaMover.Close)
	}
	if err != nil {
		t.Fatalf("NewCUDAMover: %v", err)
	}

	nvme, err := tier.NewNVMeStore(dir, 4, blockBytes)
	if err != nil {
		t.Fatalf("NewNVMeStore: %v", err)
	}
	t.Cleanup(func() { _ = nvme.Close() })

	mgr, err := tier.NewManager(tier.Config{
		VRAMBlocks:    2,
		RAMBlocks:     1,
		NVMeBlocks:    4,
		BlockBytes:    blockBytes,
		HighWatermark: 0.75,
		LowWatermark:  0.5,
		Mover:         cudaMover,
		NVMe:          nvme,
	})
	if err != nil {
		t.Fatalf("NewManager: %v", err)
	}
	owner.Defer(mgr.Close)

	want := blockPayload(7, blockBytes)
	p7, err := mgr.Alloc(7)
	if err != nil {
		t.Fatalf("Alloc(7): %v", err)
	}
	if err := cudaMover.WriteVRAM(p7.VRAMSlot, want); err != nil {
		t.Fatalf("WriteVRAM(7): %v", err)
	}
	if err := mgr.Unpin(p7); err != nil {
		t.Fatalf("Unpin(7): %v", err)
	}

	// Drive block 7 from VRAM -> pinned CPU RAM -> NVMe SSD.
	for k := tier.BlockKey(8); k <= 10; k++ {
		p, err := mgr.Alloc(k)
		if err != nil {
			t.Fatalf("Alloc(%d): %v", k, err)
		}
		if err := cudaMover.WriteVRAM(p.VRAMSlot, blockPayload(k, blockBytes)); err != nil {
			t.Fatalf("WriteVRAM(%d): %v", k, err)
		}
		if err := mgr.Unpin(p); err != nil {
			t.Fatalf("Unpin(%d): %v", k, err)
		}
		if err := mgr.FlushBackground(ctx); err != nil {
			t.Fatalf("FlushBackground(%d): %v", k, err)
		}
	}
	if got, ok := mgr.LookupTier(7); !ok || got != tier.TierNVMe {
		t.Fatalf("LookupTier(7) = (%v, %v), want (NVMe, true)", got, ok)
	}

	// Prefetch block 7 back to GPU VRAM and verify bit-exact parity.
	fut, err := mgr.Prefetch(7)
	if err != nil {
		t.Fatalf("Prefetch(7): %v", err)
	}
	restored, err := fut.Wait(ctx)
	if err != nil {
		t.Fatalf("Prefetch(7).Wait: %v", err)
	}
	got := make([]byte, blockBytes)
	if err := cudaMover.ReadVRAM(restored.VRAMSlot, got); err != nil {
		t.Fatalf("ReadVRAM(7): %v", err)
	}
	if !bytes.Equal(got, want) {
		t.Fatal("native 3-tier round-trip payload mismatch")
	}
	if err := mgr.Unpin(restored); err != nil {
		t.Fatalf("Unpin(restored): %v", err)
	}

	// Native planted corruption control: flip 1 bit on disk in NVMe slab for key 8.
	if gotTier, ok := mgr.LookupTier(8); ok && gotTier == tier.TierNVMe {
		slab, err := os.ReadFile(nvme.Path())
		if err != nil {
			t.Fatal(err)
		}
		pos := bytes.Index(slab, blockPayload(8, blockBytes))
		if pos < 0 {
			t.Fatal("could not locate block 8 in NVMe slab")
		}
		f, err := os.OpenFile(nvme.Path(), os.O_RDWR, 0)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := f.WriteAt([]byte{slab[pos] ^ 0x01}, int64(pos)); err != nil {
			_ = f.Close()
			t.Fatal(err)
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
		fCorrupt, err := mgr.Prefetch(8)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := fCorrupt.Wait(ctx); !errors.Is(err, tier.ErrCorruptBlock) {
			t.Fatalf("native corrupt prefetch err = %v, want ErrCorruptBlock", err)
		}
	}
}
