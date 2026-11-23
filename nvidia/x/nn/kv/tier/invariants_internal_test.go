package tier

import (
	"context"
	"errors"
	"testing"
	"time"
)

// TestSlotConservationAfterFaultsAndClose verifies internal free-list slot
// conservation across injected DMA and NVMe failures so no VRAM, RAM, or NVMe
// slot can silently leak.
func TestSlotConservationAfterFaultsAndClose(t *testing.T) {
	const blockBytes = 64
	dir := t.TempDir()

	mover, err := NewMemoryMover(MemoryMoverConfig{Slots: 3, BlockBytes: blockBytes})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mover.Close() })

	nvme, err := NewNVMeStore(dir, 4, blockBytes)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = nvme.Close() })

	mgr, err := NewManager(Config{
		VRAMBlocks:    3,
		RAMBlocks:     2,
		NVMeBlocks:    4,
		BlockBytes:    blockBytes,
		HighWatermark: 0.66,
		LowWatermark:  0.33,
		Mover:         mover,
		NVMe:          nvme,
	})
	if err != nil {
		t.Fatal(err)
	}

	assertConserved := func(stage string) {
		t.Helper()
		mgr.mu.Lock()
		defer mgr.mu.Unlock()
		if got := mgr.stats.VRAMUsed + len(mgr.vramFree); got != mgr.cfg.VRAMBlocks {
			t.Fatalf("%s: VRAM slot leak: used=%d free=%d want=%d", stage, mgr.stats.VRAMUsed, len(mgr.vramFree), mgr.cfg.VRAMBlocks)
		}
		if got := mgr.stats.RAMUsed + len(mgr.ramFree); got != mgr.cfg.RAMBlocks {
			t.Fatalf("%s: RAM slot leak: used=%d free=%d want=%d", stage, mgr.stats.RAMUsed, len(mgr.ramFree), mgr.cfg.RAMBlocks)
		}
		if got := mgr.stats.NVMeUsed + len(mgr.nvmeFree); got != mgr.cfg.NVMeBlocks {
			t.Fatalf("%s: NVMe slot leak: used=%d free=%d want=%d", stage, mgr.stats.NVMeUsed, len(mgr.nvmeFree), mgr.cfg.NVMeBlocks)
		}
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	// Trigger DMA failure, then NVMe failure, then full recovery.
	mover.SetFailToHost(func(int) error { return errors.New("dma fault") })
	for k := BlockKey(1); k <= 3; k++ {
		p, err := mgr.Alloc(k)
		if err != nil {
			t.Fatal(err)
		}
		if err := mgr.Unpin(p); err != nil {
			t.Fatal(err)
		}
	}
	if err := mgr.FlushBackground(ctx); err != nil {
		t.Fatal(err)
	}
	assertConserved("after DMA fault")

	mover.SetFailToHost(nil)
	nvme.SetWriteFault(func(int) error { return errors.New("nvme fault") })
	if err := mgr.FlushBackground(ctx); err != nil {
		t.Fatal(err)
	}
	for k := BlockKey(4); k <= 5; k++ {
		p, err := mgr.Alloc(k)
		if err != nil {
			t.Fatal(err)
		}
		if err := mgr.Unpin(p); err != nil {
			t.Fatal(err)
		}
	}
	if err := mgr.FlushBackground(ctx); err != nil {
		t.Fatal(err)
	}
	assertConserved("after NVMe fault")

	nvme.SetWriteFault(nil)
	if err := mgr.FlushBackground(ctx); err != nil {
		t.Fatal(err)
	}
	assertConserved("after recovery")

	if err := mgr.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	assertConserved("after Close")
}
