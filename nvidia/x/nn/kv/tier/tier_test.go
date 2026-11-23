package tier_test

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"math"
	"os"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/nn/kv/tier"
)

func blockPayload(key tier.BlockKey, size int) []byte {
	buf := make([]byte, size)
	for i := 0; i < size; i++ {
		buf[i] = byte((uint64(key)*131 + uint64(i)*17 + 0x5A) & 0xFF)
	}
	if size >= 8 {
		binary.LittleEndian.PutUint64(buf[:8], uint64(key))
	}
	return buf
}

func TestConfigValidation(t *testing.T) {
	dir := t.TempDir()
	mover, err := tier.NewMemoryMover(tier.MemoryMoverConfig{Slots: 2, BlockBytes: 64})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mover.Close() })

	nvme, err := tier.NewNVMeStore(dir, 2, 64)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = nvme.Close() })

	tests := []struct {
		name    string
		cfg     tier.Config
		wantErr bool
	}{
		{
			name: "valid defaults",
			cfg: tier.Config{
				VRAMBlocks: 4,
				RAMBlocks:  4,
				NVMeBlocks: 8,
				BlockBytes: 64,
				NVMeDir:    dir,
			},
		},
		{
			name: "zero VRAMBlocks",
			cfg: tier.Config{
				VRAMBlocks: 0,
				RAMBlocks:  4,
				NVMeBlocks: 8,
				BlockBytes: 64,
				NVMeDir:    dir,
			},
			wantErr: true,
		},
		{
			name: "zero RAMBlocks",
			cfg: tier.Config{
				VRAMBlocks: 4,
				RAMBlocks:  0,
				NVMeBlocks: 8,
				BlockBytes: 64,
				NVMeDir:    dir,
			},
			wantErr: true,
		},
		{
			name: "zero NVMeBlocks",
			cfg: tier.Config{
				VRAMBlocks: 4,
				RAMBlocks:  4,
				NVMeBlocks: 0,
				BlockBytes: 64,
				NVMeDir:    dir,
			},
			wantErr: true,
		},
		{
			name: "zero BlockBytes",
			cfg: tier.Config{
				VRAMBlocks: 4,
				RAMBlocks:  4,
				NVMeBlocks: 4,
				BlockBytes: 0,
				NVMeDir:    dir,
			},
			wantErr: true,
		},
		{
			name: "HighWatermark above 1",
			cfg: tier.Config{
				VRAMBlocks:    4,
				RAMBlocks:     4,
				NVMeBlocks:    4,
				BlockBytes:    64,
				HighWatermark: 1.1,
				NVMeDir:       dir,
			},
			wantErr: true,
		},
		{
			name: "HighWatermark NaN",
			cfg: tier.Config{
				VRAMBlocks:    4,
				RAMBlocks:     4,
				NVMeBlocks:    4,
				BlockBytes:    64,
				HighWatermark: math.NaN(),
				NVMeDir:       dir,
			},
			wantErr: true,
		},
		{
			name: "LowWatermark exceeds HighWatermark",
			cfg: tier.Config{
				VRAMBlocks:    4,
				RAMBlocks:     4,
				NVMeBlocks:    4,
				BlockBytes:    64,
				HighWatermark: 0.5,
				LowWatermark:  0.75,
				NVMeDir:       dir,
			},
			wantErr: true,
		},
		{
			name: "missing NVMeDir and NVMe",
			cfg: tier.Config{
				VRAMBlocks: 4,
				RAMBlocks:  4,
				NVMeBlocks: 4,
				BlockBytes: 64,
			},
			wantErr: true,
		},
		{
			name: "mover block size mismatch",
			cfg: tier.Config{
				VRAMBlocks: 2,
				RAMBlocks:  2,
				NVMeBlocks: 2,
				BlockBytes: 128,
				Mover:      mover,
				NVMeDir:    dir,
			},
			wantErr: true,
		},
		{
			name: "nvme block size mismatch",
			cfg: tier.Config{
				VRAMBlocks: 2,
				RAMBlocks:  2,
				NVMeBlocks: 2,
				BlockBytes: 128,
				NVMe:       nvme,
			},
			wantErr: true,
		},
		{
			name: "nvme slots smaller than config",
			cfg: tier.Config{
				VRAMBlocks: 2,
				RAMBlocks:  2,
				NVMeBlocks: 4,
				BlockBytes: 64,
				NVMe:       nvme,
			},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.cfg.Validate()
			if tc.wantErr && err == nil {
				t.Fatalf("Validate() = nil, want error")
			}
			if !tc.wantErr && err != nil {
				t.Fatalf("Validate() = %v, want nil", err)
			}
		})
	}
}

func TestCUDAMoverValidation(t *testing.T) {
	if _, err := tier.NewCUDAMover(tier.CUDAMoverConfig{Slots: 2, BlockBytes: 64}); err == nil {
		t.Fatal("NewCUDAMover(nil device) succeeded, want error")
	}
	if _, err := tier.NewNVMeStore("", 2, 64); err == nil {
		t.Fatal("NewNVMeStore(empty dir) succeeded, want error")
	}
	if _, err := tier.NewMemoryMover(tier.MemoryMoverConfig{Slots: 0, BlockBytes: 64}); err == nil {
		t.Fatal("NewMemoryMover(0 slots) succeeded, want error")
	}
}

func TestThreeTierRoundTrip(t *testing.T) {
	const blockBytes = 256
	dir := t.TempDir()

	mover, err := tier.NewMemoryMover(tier.MemoryMoverConfig{
		Slots:         2,
		BlockBytes:    blockBytes,
		ToHostDelay:   1 * time.Millisecond,
		FromHostDelay: 1 * time.Millisecond,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mover.Close() })

	nvme, err := tier.NewNVMeStore(dir, 4, blockBytes)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = nvme.Close() })

	mgr, err := tier.NewManager(tier.Config{
		VRAMBlocks:    2,
		RAMBlocks:     2,
		NVMeBlocks:    4,
		BlockBytes:    blockBytes,
		HighWatermark: 0.75,
		LowWatermark:  0.5,
		Mover:         mover,
		NVMe:          nvme,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := mgr.Close(); err != nil {
			t.Errorf("Close: %v", err)
		}
	})

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	oracle := make(map[tier.BlockKey][]byte)
	allocWriteUnpin := func(k tier.BlockKey) {
		t.Helper()
		p, err := mgr.Alloc(k)
		if err != nil {
			t.Fatalf("Alloc(%d): %v", k, err)
		}
		data := blockPayload(k, blockBytes)
		oracle[k] = data
		if err := mover.WriteVRAM(p.VRAMSlot, data); err != nil {
			t.Fatalf("WriteVRAM(%d): %v", k, err)
		}
		if err := mgr.Unpin(p); err != nil {
			t.Fatalf("Unpin(%d): %v", k, err)
		}
	}

	// Step 1: K1 starts in VRAM.
	allocWriteUnpin(1)
	if got, ok := mgr.LookupTier(1); !ok || got != tier.TierVRAM {
		t.Fatalf("LookupTier(1) = (%v, %v), want (VRAM, true)", got, ok)
	}

	// Step 2: K2 triggers HighWatermark (2/2 >= 0.75), spilling K1 -> RAM.
	allocWriteUnpin(2)
	if err := mgr.FlushBackground(ctx); err != nil {
		t.Fatalf("FlushBackground after K2: %v", err)
	}
	if got, ok := mgr.LookupTier(1); !ok || got != tier.TierRAM {
		t.Fatalf("LookupTier(1) after K2 = (%v, %v), want (RAM, true)", got, ok)
	}

	// Fast-path Pin must return ErrNotInVRAM with TierRAM hint without blocking.
	if _, err := mgr.Pin(1); !errors.Is(err, tier.ErrNotInVRAM) {
		t.Fatalf("Pin(1) in RAM err = %v, want ErrNotInVRAM", err)
	} else {
		var nerr *tier.NotInVRAMError
		if !errors.As(err, &nerr) || nerr.Tier != tier.TierRAM {
			t.Fatalf("Pin(1) hint = %#v, want TierRAM", nerr)
		}
	}

	// Step 3: Allocate K3 and K4 so RAM fills and spills K1 -> NVMe.
	allocWriteUnpin(3)
	if err := mgr.FlushBackground(ctx); err != nil {
		t.Fatalf("FlushBackground after K3: %v", err)
	}
	allocWriteUnpin(4)
	if err := mgr.FlushBackground(ctx); err != nil {
		t.Fatalf("FlushBackground after K4: %v", err)
	}
	if got, ok := mgr.LookupTier(1); !ok || got != tier.TierNVMe {
		t.Fatalf("LookupTier(1) after K4 = (%v, %v), want (NVMe, true)", got, ok)
	}

	// Fast-path Pin must return ErrNotInVRAM with TierNVMe hint.
	if _, err := mgr.Pin(1); !errors.Is(err, tier.ErrNotInVRAM) {
		t.Fatalf("Pin(1) in NVMe err = %v, want ErrNotInVRAM", err)
	} else {
		var nerr *tier.NotInVRAMError
		if !errors.As(err, &nerr) || nerr.Tier != tier.TierNVMe {
			t.Fatalf("Pin(1) hint = %#v, want TierNVMe", nerr)
		}
	}

	// Step 4: Prefetch K1 back through NVMe -> RAM -> VRAM and verify bit-exact bytes.
	fut, err := mgr.Prefetch(1)
	if err != nil {
		t.Fatalf("Prefetch(1): %v", err)
	}
	pin1, err := fut.Wait(ctx)
	if err != nil {
		t.Fatalf("Prefetch(1).Wait: %v", err)
	}
	if !fut.Ready() {
		t.Fatal("PrefetchFuture.Ready() = false after Wait")
	}
	if got, ok := mgr.LookupTier(1); !ok || got != tier.TierVRAM {
		t.Fatalf("LookupTier(1) after Prefetch = (%v, %v), want (VRAM, true)", got, ok)
	}
	gotBuf := make([]byte, blockBytes)
	if err := mover.ReadVRAM(pin1.VRAMSlot, gotBuf); err != nil {
		t.Fatalf("ReadVRAM(1): %v", err)
	}
	if !bytes.Equal(gotBuf, oracle[1]) {
		t.Fatalf("K1 round-trip payload mismatch")
	}
	if err := mgr.Unpin(pin1); err != nil {
		t.Fatalf("Unpin(1): %v", err)
	}

	// Step 5: Verify every block across all 3 tiers prefetches bit-exact.
	for k := tier.BlockKey(1); k <= 4; k++ {
		f, err := mgr.Prefetch(k)
		if err != nil {
			t.Fatalf("Prefetch(%d): %v", k, err)
		}
		p, err := f.Wait(ctx)
		if err != nil {
			t.Fatalf("Prefetch(%d).Wait: %v", k, err)
		}
		if err := mover.ReadVRAM(p.VRAMSlot, gotBuf); err != nil {
			t.Fatalf("ReadVRAM(%d): %v", k, err)
		}
		if !bytes.Equal(gotBuf, oracle[k]) {
			t.Fatalf("block %d payload mismatch after full 3-tier round-trip", k)
		}
		if err := mgr.Unpin(p); err != nil {
			t.Fatalf("Unpin(%d): %v", k, err)
		}
	}

	st := mgr.Stats()
	if st.SpillsVRAMToRAM == 0 || st.SpillsRAMToNVMe == 0 || st.PrefetchesToRAM == 0 || st.PrefetchesToVRAM == 0 {
		t.Fatalf("unexpected zero tier transition counters: %+v", st)
	}
	if st.ActivePins != 0 {
		t.Fatalf("ActivePins = %d, want 0", st.ActivePins)
	}
	if v := mover.InFlightViolations(); v != 0 {
		t.Fatalf("InFlightViolations = %d, want 0", v)
	}
}

func TestWatermarkCascadingSpillAndNVMeEviction(t *testing.T) {
	const blockBytes = 128
	dir := t.TempDir()

	mgr, err := tier.NewManager(tier.Config{
		VRAMBlocks:    4,
		RAMBlocks:     4,
		NVMeBlocks:    6,
		BlockBytes:    blockBytes,
		HighWatermark: 0.75,
		LowWatermark:  0.5,
		NVMeDir:       dir,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mgr.Close() })

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	oracle := make(map[tier.BlockKey][]byte)
	const totalBlocks = 20
	for k := tier.BlockKey(1); k <= totalBlocks; k++ {
		p, err := mgr.Alloc(k)
		if errors.Is(err, tier.ErrVRAMExhausted) {
			if err := mgr.FlushBackground(ctx); err != nil {
				t.Fatalf("FlushBackground(%d): %v", k, err)
			}
			p, err = mgr.Alloc(k)
		}
		if err != nil {
			t.Fatalf("Alloc(%d): %v", k, err)
		}
		data := blockPayload(k, blockBytes)
		oracle[k] = data
		if err := mgr.Mover().WriteVRAM(p.VRAMSlot, data); err != nil {
			t.Fatalf("WriteVRAM(%d): %v", k, err)
		}
		if err := mgr.Unpin(p); err != nil {
			t.Fatalf("Unpin(%d): %v", k, err)
		}
		if err := mgr.FlushBackground(ctx); err != nil {
			t.Fatalf("FlushBackground post-unpin %d: %v", k, err)
		}
	}

	st := mgr.Stats()
	if st.SpillsVRAMToRAM == 0 || st.SpillsRAMToNVMe == 0 || st.EvictionsFromNVMe == 0 {
		t.Fatalf("expected cascading spills and NVMe evictions, got %+v", st)
	}
	if st.VRAMUsed > 2 {
		t.Fatalf("VRAMUsed = %d, want <= 2 (LowWatermark 0.5 of 4)", st.VRAMUsed)
	}

	// Verify oldest evicted key is gone and all surviving keys read bit-exact.
	if _, ok := mgr.LookupTier(1); ok {
		t.Fatalf("expected key 1 to have been evicted from NVMe")
	}
	if _, err := mgr.Pin(1); !errors.Is(err, tier.ErrNotFound) {
		t.Fatalf("Pin(evicted key 1) err = %v, want ErrNotFound", err)
	}

	survived := 0
	buf := make([]byte, blockBytes)
	for k := tier.BlockKey(1); k <= totalBlocks; k++ {
		if _, ok := mgr.LookupTier(k); !ok {
			continue
		}
		survived++
		fut, err := mgr.Prefetch(k)
		if err != nil {
			t.Fatalf("Prefetch(%d): %v", k, err)
		}
		p, err := fut.Wait(ctx)
		if err != nil {
			t.Fatalf("Prefetch(%d).Wait: %v", k, err)
		}
		if err := mgr.Mover().ReadVRAM(p.VRAMSlot, buf); err != nil {
			t.Fatalf("ReadVRAM(%d): %v", k, err)
		}
		if !bytes.Equal(buf, oracle[k]) {
			t.Fatalf("surviving key %d payload mismatch", k)
		}
		if err := mgr.Unpin(p); err != nil {
			t.Fatalf("Unpin(%d): %v", k, err)
		}
	}
	if survived < 8 {
		t.Fatalf("too few surviving blocks: %d", survived)
	}
}

func TestCoalescedDuplicatePrefetch(t *testing.T) {
	const blockBytes = 128
	dir := t.TempDir()

	mover, err := tier.NewMemoryMover(tier.MemoryMoverConfig{
		Slots:         2,
		BlockBytes:    blockBytes,
		FromHostDelay: 5 * time.Millisecond,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mover.Close() })

	nvme, err := tier.NewNVMeStore(dir, 4, blockBytes)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = nvme.Close() })

	mgr, err := tier.NewManager(tier.Config{
		VRAMBlocks:    2,
		RAMBlocks:     1,
		NVMeBlocks:    4,
		BlockBytes:    blockBytes,
		HighWatermark: 0.75,
		LowWatermark:  0.5,
		Mover:         mover,
		NVMe:          nvme,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mgr.Close() })

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	want := blockPayload(42, blockBytes)
	p42, err := mgr.Alloc(42)
	if err != nil {
		t.Fatal(err)
	}
	if err := mover.WriteVRAM(p42.VRAMSlot, want); err != nil {
		t.Fatal(err)
	}
	if err := mgr.Unpin(p42); err != nil {
		t.Fatal(err)
	}
	for k := tier.BlockKey(100); k <= 102; k++ {
		p, err := mgr.Alloc(k)
		if err != nil {
			t.Fatal(err)
		}
		if err := mgr.Unpin(p); err != nil {
			t.Fatal(err)
		}
		if err := mgr.FlushBackground(ctx); err != nil {
			t.Fatal(err)
		}
	}
	if got, ok := mgr.LookupTier(42); !ok || got != tier.TierNVMe {
		t.Fatalf("LookupTier(42) = (%v, %v), want (NVMe, true)", got, ok)
	}

	// Add noticeable NVMe read latency so concurrent prefetches overlap cleanly.
	nvme.SetDelays(0, 15*time.Millisecond)

	const callers = 8
	futures := make([]*tier.PrefetchFuture, callers)
	for i := 0; i < callers; i++ {
		f, err := mgr.Prefetch(42)
		if err != nil {
			t.Fatalf("Prefetch #%d: %v", i, err)
		}
		futures[i] = f
	}

	pins := make([]*tier.Pin, callers)
	var wg sync.WaitGroup
	var firstErr atomic.Value
	for i := 0; i < callers; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			p, err := futures[idx].Wait(ctx)
			if err != nil {
				firstErr.CompareAndSwap(nil, err)
				return
			}
			pins[idx] = p
		}(i)
	}
	wg.Wait()
	if v := firstErr.Load(); v != nil {
		t.Fatalf("coalesced Wait failed: %v", v.(error))
	}

	st := mgr.Stats()
	if st.PrefetchesToRAM != 1 || st.PrefetchesToVRAM != 1 {
		t.Fatalf("expected coalesced single promotion (1 NVMe->RAM, 1 RAM->VRAM), got %+v", st)
	}
	if st.ActivePins != callers {
		t.Fatalf("ActivePins = %d, want %d", st.ActivePins, callers)
	}

	slot := pins[0].VRAMSlot
	gen := pins[0].Generation
	gotBuf := make([]byte, blockBytes)
	if err := mover.ReadVRAM(slot, gotBuf); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(gotBuf, want) {
		t.Fatal("coalesced prefetch payload mismatch")
	}
	for i, p := range pins {
		if p.VRAMSlot != slot || p.Generation != gen {
			t.Fatalf("pin[%d] = (slot=%d, gen=%d), want (%d, %d)", i, p.VRAMSlot, p.Generation, slot, gen)
		}
		if err := mgr.Unpin(p); err != nil {
			t.Fatalf("Unpin(pin[%d]): %v", i, err)
		}
	}
	if got := mgr.Stats().ActivePins; got != 0 {
		t.Fatalf("ActivePins after unpin all = %d, want 0", got)
	}
}

func runDecodeLatencyHarness(t *testing.T, syncSpillMutant bool) (p99 time.Duration, st tier.Stats, violations int64) {
	t.Helper()
	const (
		blockBytes = 512
		ticks      = 200
		hotKeys    = 4
	)
	dir := t.TempDir()

	mover, err := tier.NewMemoryMover(tier.MemoryMoverConfig{
		Slots:         16,
		BlockBytes:    blockBytes,
		ToHostDelay:   5 * time.Millisecond,
		FromHostDelay: 5 * time.Millisecond,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer mover.Close()

	nvme, err := tier.NewNVMeStore(dir, 64, blockBytes)
	if err != nil {
		t.Fatal(err)
	}
	defer nvme.Close()
	nvme.SetDelays(25*time.Millisecond, 25*time.Millisecond)

	mgr, err := tier.NewManager(tier.Config{
		VRAMBlocks:    16,
		RAMBlocks:     4,
		NVMeBlocks:    64,
		BlockBytes:    blockBytes,
		HighWatermark: 0.75,
		LowWatermark:  0.5,
		Mover:         mover,
		NVMe:          nvme,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer mgr.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	// Pre-fill cold blocks first so cold blocks occupy LRU / RAM slots and
	// the next VRAM spill cascades into 25ms NVMe writes during decode ticks.
	nextCold := tier.BlockKey(1000)
	for i := 0; i < 12; i++ {
		p, err := mgr.Alloc(nextCold)
		if errors.Is(err, tier.ErrVRAMExhausted) {
			if err := mgr.FlushBackground(ctx); err != nil {
				t.Fatal(err)
			}
			p, err = mgr.Alloc(nextCold)
		}
		if err != nil {
			t.Fatal(err)
		}
		nextCold++
		if err := mgr.Unpin(p); err != nil {
			t.Fatal(err)
		}
	}
	if err := mgr.FlushBackground(ctx); err != nil {
		t.Fatal(err)
	}

	// Seed 4 hot blocks at the MRU front of VRAM so decode ticks continuously
	// pin/read/unpin them while colder blocks spill across all 3 tiers.
	for k := tier.BlockKey(1); k <= hotKeys; k++ {
		p, err := mgr.Alloc(k)
		if err != nil {
			t.Fatal(err)
		}
		if err := mover.WriteVRAM(p.VRAMSlot, blockPayload(k, blockBytes)); err != nil {
			t.Fatal(err)
		}
		if err := mgr.Unpin(p); err != nil {
			t.Fatal(err)
		}
	}
	if err := mgr.FlushBackground(ctx); err != nil {
		t.Fatal(err)
	}

	readBuf := make([]byte, blockBytes)
	coldPayload := blockPayload(9999, blockBytes)
	latencies := make([]time.Duration, 0, ticks)

	// Pin hot blocks across decode ticks while feeding cold blocks to trigger
	// active 5ms DMA + 25ms NVMe spills in the background.
	for i := 0; i < ticks; i++ {
		hotKey := tier.BlockKey((i % hotKeys) + 1)

		t0 := time.Now()
		p, err := mgr.Pin(hotKey)
		if err != nil {
			t.Fatalf("tick %d Pin(%d): %v", i, hotKey, err)
		}
		if err := mover.ReadVRAM(p.VRAMSlot, readBuf); err != nil {
			t.Fatalf("tick %d ReadVRAM: %v", i, err)
		}
		if err := mgr.Unpin(p); err != nil {
			t.Fatalf("tick %d Unpin: %v", i, err)
		}

		// Periodically allocate a cold block to keep VRAM above HighWatermark
		// and drive both DMA and NVMe background spills.
		if i%5 == 0 {
			cp, err := mgr.Alloc(nextCold)
			if err == nil {
				nextCold++
				_ = mover.WriteVRAM(cp.VRAMSlot, coldPayload)
				if err := mgr.Unpin(cp); err != nil {
					t.Fatalf("tick %d Unpin cold: %v", i, err)
				}
				if syncSpillMutant {
					// Planted Mutant 1: synchronously waits on DMA + NVMe
					// spill inline on the decode hot path.
					if err := mgr.FlushBackground(ctx); err != nil {
						t.Fatalf("mutant FlushBackground: %v", err)
					}
				}
			} else if !errors.Is(err, tier.ErrVRAMExhausted) {
				t.Fatalf("tick %d Alloc cold: %v", i, err)
			}
		}
		latencies = append(latencies, time.Since(t0))

		// Pace ticks slightly so background 5ms DMA / 25ms NVMe workers overlap
		// actively across the full 200-tick decode window.
		if !syncSpillMutant && i%25 == 24 {
			time.Sleep(6 * time.Millisecond)
		}
	}

	if err := mgr.FlushBackground(ctx); err != nil {
		t.Fatalf("final FlushBackground: %v", err)
	}

	slices.Sort(latencies)
	p99Idx := int(math.Ceil(float64(len(latencies))*0.99)) - 1
	if p99Idx < 0 {
		p99Idx = 0
	}
	return latencies[p99Idx], mgr.Stats(), mover.InFlightViolations()
}

func TestDecodeNonStallingLatency(t *testing.T) {
	const threshold = 2 * time.Millisecond

	p99, st, violations := runDecodeLatencyHarness(t, false)
	t.Logf("non-stalling decode p99=%v spills(VRAM->RAM=%d RAM->NVMe=%d)", p99, st.SpillsVRAMToRAM, st.SpillsRAMToNVMe)

	if st.SpillsVRAMToRAM == 0 || st.SpillsRAMToNVMe == 0 {
		t.Fatalf("expected active 3-tier spilling during decode ticks, got %+v", st)
	}
	if p99 >= threshold {
		t.Fatalf("decode hot-path p99 = %v, want < %v (must not stall on 5ms DMA / 25ms NVMe)", p99, threshold)
	}
	if violations != 0 {
		t.Fatalf("InFlightViolations = %d, want 0", violations)
	}
}

func TestPinnedBlockNeverEvicted(t *testing.T) {
	const blockBytes = 64
	dir := t.TempDir()

	mgr, err := tier.NewManager(tier.Config{
		VRAMBlocks:    4,
		RAMBlocks:     4,
		NVMeBlocks:    4,
		BlockBytes:    blockBytes,
		HighWatermark: 0.5,
		LowWatermark:  0.25,
		NVMeDir:       dir,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mgr.Close() })

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	// Spill one block K100 to RAM first so we can also test Prefetch under full pins.
	p100, err := mgr.Alloc(100)
	if err != nil {
		t.Fatal(err)
	}
	if err := mgr.Unpin(p100); err != nil {
		t.Fatal(err)
	}

	// Pin all 4 VRAM blocks: first 3 allocations trigger HighWatermark spilling K100 to RAM.
	var pins []*tier.Pin
	for k := tier.BlockKey(1); k <= 4; k++ {
		if k == 4 {
			if err := mgr.FlushBackground(ctx); err != nil {
				t.Fatal(err)
			}
		}
		p, err := mgr.Alloc(k)
		if err != nil {
			t.Fatalf("Alloc(%d): %v", k, err)
		}
		pins = append(pins, p)
	}

	// K100 should now be in RAM, while K1..K4 occupy all 4 VRAM slots pinned.
	if got, ok := mgr.LookupTier(100); !ok || got != tier.TierRAM {
		t.Fatalf("LookupTier(100) = (%v, %v), want (RAM, true)", got, ok)
	}
	if _, err := mgr.Alloc(5); !errors.Is(err, tier.ErrVRAMExhausted) {
		t.Fatalf("Alloc(5) with all VRAM pinned err = %v, want ErrVRAMExhausted", err)
	}

	// Background flush must NOT evict any pinned block.
	if err := mgr.FlushBackground(ctx); err != nil {
		t.Fatal(err)
	}
	for k := tier.BlockKey(1); k <= 4; k++ {
		if got, ok := mgr.LookupTier(k); !ok || got != tier.TierVRAM {
			t.Fatalf("pinned key %d evicted to (%v, %v)", k, got, ok)
		}
	}

	// Prefetch of K100 while all VRAM slots are pinned must fail cleanly with ErrVRAMExhausted.
	fut, err := mgr.Prefetch(100)
	if err != nil {
		t.Fatalf("Prefetch(100): %v", err)
	}
	if _, err := fut.Wait(ctx); !errors.Is(err, tier.ErrVRAMExhausted) {
		t.Fatalf("Prefetch(100).Wait under full VRAM pins = %v, want ErrVRAMExhausted", err)
	}

	for _, p := range pins {
		if err := mgr.Unpin(p); err != nil {
			t.Fatalf("Unpin(%d): %v", p.Key, err)
		}
	}
}

func TestNVMeCorruptionControl(t *testing.T) {
	const blockBytes = 256
	dir := t.TempDir()

	mover, err := tier.NewMemoryMover(tier.MemoryMoverConfig{
		Slots:      2,
		BlockBytes: blockBytes,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mover.Close() })

	nvme, err := tier.NewNVMeStore(dir, 6, blockBytes)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = nvme.Close() })

	mgr, err := tier.NewManager(tier.Config{
		VRAMBlocks:    2,
		RAMBlocks:     1,
		NVMeBlocks:    6,
		BlockBytes:    blockBytes,
		HighWatermark: 0.75,
		LowWatermark:  0.5,
		Mover:         mover,
		NVMe:          nvme,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mgr.Close() })

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	// Spill K1, K2, K3 to NVMe.
	want := make(map[tier.BlockKey][]byte)
	for k := tier.BlockKey(1); k <= 6; k++ {
		p, err := mgr.Alloc(k)
		if err != nil {
			t.Fatalf("Alloc(%d): %v", k, err)
		}
		data := blockPayload(k, blockBytes)
		want[k] = data
		if err := mover.WriteVRAM(p.VRAMSlot, data); err != nil {
			t.Fatal(err)
		}
		if err := mgr.Unpin(p); err != nil {
			t.Fatal(err)
		}
		if err := mgr.FlushBackground(ctx); err != nil {
			t.Fatal(err)
		}
	}
	for _, k := range []tier.BlockKey{1, 2, 3} {
		if got, ok := mgr.LookupTier(k); !ok || got != tier.TierNVMe {
			t.Fatalf("LookupTier(%d) = (%v, %v), want (NVMe, true)", k, got, ok)
		}
	}

	// Locate K1's on-disk slot in the NVMe slab file by finding K1's payload bytes.
	slabBytes, err := os.ReadFile(nvme.Path())
	if err != nil {
		t.Fatal(err)
	}
	k1Pos := bytes.Index(slabBytes, want[1])
	if k1Pos < 0 {
		t.Fatal("could not locate K1 payload in NVMe slab file")
	}

	// Flip 1 single bit in K1's payload on disk while leaving K2 untouched.
	f, err := os.OpenFile(nvme.Path(), os.O_RDWR, 0)
	if err != nil {
		t.Fatal(err)
	}
	flipped := []byte{slabBytes[k1Pos+37] ^ 0x01}
	if _, err := f.WriteAt(flipped, int64(k1Pos+37)); err != nil {
		_ = f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}

	// Snapshot VRAM contents before prefetching corrupt K1 to verify corrupt
	// bytes are NEVER published into VRAM.
	vramBefore := make([][]byte, mover.Slots())
	for s := 0; s < mover.Slots(); s++ {
		vramBefore[s] = make([]byte, blockBytes)
		if err := mover.ReadVRAM(s, vramBefore[s]); err != nil {
			t.Fatal(err)
		}
	}

	corruptDetected := 0
	fut1, err := mgr.Prefetch(1)
	if err != nil {
		t.Fatalf("Prefetch(1): %v", err)
	}
	if _, err := fut1.Wait(ctx); !errors.Is(err, tier.ErrCorruptBlock) {
		t.Fatalf("Prefetch(corrupt K1).Wait err = %v, want ErrCorruptBlock", err)
	} else {
		corruptDetected++
	}
	if got, ok := mgr.LookupTier(1); !ok || got != tier.TierNVMe {
		t.Fatalf("corrupt K1 moved out of NVMe to (%v, %v)", got, ok)
	}
	if st := mgr.Stats(); st.CorruptReads != 1 {
		t.Fatalf("Stats().CorruptReads = %d, want 1", st.CorruptReads)
	}

	// Verify corrupt payload was NOT written into any VRAM slot.
	corruptPayload := append([]byte(nil), want[1]...)
	corruptPayload[37] ^= 0x01
	checkBuf := make([]byte, blockBytes)
	for s := 0; s < mover.Slots(); s++ {
		if err := mover.ReadVRAM(s, checkBuf); err != nil {
			t.Fatal(err)
		}
		if bytes.Equal(checkBuf, corruptPayload) {
			t.Fatalf("corrupt bytes leaked into VRAM slot %d", s)
		}
	}

	// Adjacent control: untouched K2 on NVMe must still prefetch cleanly bit-exact.
	adjacentErrors := 0
	fut2, err := mgr.Prefetch(2)
	if err != nil {
		t.Fatalf("Prefetch(adjacent K2): %v", err)
	}
	pin2, err := fut2.Wait(ctx)
	if err != nil {
		adjacentErrors++
		t.Fatalf("Prefetch(adjacent K2).Wait: %v", err)
	}
	if err := mover.ReadVRAM(pin2.VRAMSlot, checkBuf); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(checkBuf, want[2]) {
		adjacentErrors++
		t.Fatal("adjacent K2 payload mismatch")
	}
	if err := mgr.Unpin(pin2); err != nil {
		t.Fatal(err)
	}
	if err := mgr.FlushBackground(ctx); err != nil {
		t.Fatal(err)
	}

	if err := cudatest.Assert(
		cudatest.Planted{Site: "NVMe slab 1-bit flip on K1", Reported: corruptDetected, Ran: true},
		cudatest.Adjacent{Site: "untouched NVMe neighbor K2", Reported: adjacentErrors, Ran: true},
	); err != nil {
		t.Fatal(err)
	}

	// Truncation control: truncate slab file so K3 cannot read a full frame.
	if err := os.Truncate(nvme.Path(), 8); err != nil {
		t.Fatal(err)
	}
	fut3, err := mgr.Prefetch(3)
	if err != nil {
		t.Fatalf("Prefetch(truncated K3): %v", err)
	}
	if _, err := fut3.Wait(ctx); !errors.Is(err, tier.ErrCorruptBlock) {
		t.Fatalf("Prefetch(truncated K3).Wait err = %v, want ErrCorruptBlock", err)
	}
	if st := mgr.Stats(); st.CorruptReads != 2 {
		t.Fatalf("Stats().CorruptReads after truncation = %d, want 2", st.CorruptReads)
	}

	// Generation mismatch control directly on a fresh NVMeStore.
	store2, err := tier.NewNVMeStore(dir, 2, blockBytes)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = store2.Close() })
	if err := store2.WriteSlot(ctx, 0, 7, want[1]); err != nil {
		t.Fatal(err)
	}
	sentinel := bytes.Repeat([]byte{0xCC}, blockBytes)
	dst := append([]byte(nil), sentinel...)
	if err := store2.ReadSlot(ctx, 0, 8, dst); !errors.Is(err, tier.ErrCorruptBlock) {
		t.Fatalf("ReadSlot(wrong gen) err = %v, want ErrCorruptBlock", err)
	}
	if !bytes.Equal(dst, sentinel) {
		t.Fatal("ReadSlot modified dst on generation mismatch")
	}
}

func TestStaleAndDoubleUnpinRejected(t *testing.T) {
	dir := t.TempDir()
	mgr, err := tier.NewManager(tier.Config{
		VRAMBlocks:    2,
		RAMBlocks:     2,
		NVMeBlocks:    4,
		BlockBytes:    64,
		HighWatermark: 0.75,
		LowWatermark:  0.5,
		NVMeDir:       dir,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mgr.Close() })

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	// Nil and forged pins must be rejected.
	if err := mgr.Unpin(nil); !errors.Is(err, tier.ErrInvalidPin) {
		t.Fatalf("Unpin(nil) = %v, want ErrInvalidPin", err)
	}
	if err := mgr.Unpin(&tier.Pin{Key: 1, VRAMSlot: 0, Generation: 1}); !errors.Is(err, tier.ErrInvalidPin) {
		t.Fatalf("Unpin(forged) = %v, want ErrInvalidPin", err)
	}
	if err := (*tier.Pin)(nil).Unpin(); !errors.Is(err, tier.ErrInvalidPin) {
		t.Fatalf("nil Pin.Unpin() = %v, want ErrInvalidPin", err)
	}

	// Double Unpin must fail without corrupting ActivePins.
	p1, err := mgr.Alloc(1)
	if err != nil {
		t.Fatal(err)
	}
	if err := p1.Unpin(); err != nil {
		t.Fatalf("first Unpin: %v", err)
	}
	if err := mgr.Unpin(p1); !errors.Is(err, tier.ErrInvalidPin) {
		t.Fatalf("second Unpin = %v, want ErrInvalidPin", err)
	}
	if st := mgr.Stats(); st.ActivePins != 0 {
		t.Fatalf("ActivePins = %d, want 0", st.ActivePins)
	}

	// Cross-manager pin rejection.
	mgr2, err := tier.NewManager(tier.Config{
		VRAMBlocks: 2,
		RAMBlocks:  2,
		NVMeBlocks: 2,
		BlockBytes: 64,
		NVMeDir:    dir,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mgr2.Close() })
	otherPin, err := mgr2.Alloc(1)
	if err != nil {
		t.Fatal(err)
	}
	if err := mgr.Unpin(otherPin); !errors.Is(err, tier.ErrInvalidPin) {
		t.Fatalf("cross-manager Unpin = %v, want ErrInvalidPin", err)
	}
	if err := mgr2.Unpin(otherPin); err != nil {
		t.Fatalf("owner Unpin: %v", err)
	}

	// Spill K1 to RAM and prefetch back: residency generation MUST advance,
	// and old pin remains rejected.
	p2, err := mgr.Alloc(2)
	if err != nil {
		t.Fatal(err)
	}
	if err := mgr.Unpin(p2); err != nil {
		t.Fatal(err)
	}
	if err := mgr.FlushBackground(ctx); err != nil {
		t.Fatal(err)
	}
	fut, err := mgr.Prefetch(1)
	if err != nil {
		t.Fatal(err)
	}
	p1New, err := fut.Wait(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if p1New.Generation == p1.Generation {
		t.Fatalf("prefetched pin reused generation %d", p1.Generation)
	}
	if err := mgr.Unpin(p1); !errors.Is(err, tier.ErrInvalidPin) {
		t.Fatalf("stale Unpin after prefetch = %v, want ErrInvalidPin", err)
	}
	if err := mgr.Unpin(p1New); err != nil {
		t.Fatalf("Unpin(p1New): %v", err)
	}
}

func TestInjectedDMAAndNVMeFaultsNoLeaks(t *testing.T) {
	const blockBytes = 128
	dir := t.TempDir()

	mover, err := tier.NewMemoryMover(tier.MemoryMoverConfig{
		Slots:      2,
		BlockBytes: blockBytes,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mover.Close() })

	nvme, err := tier.NewNVMeStore(dir, 4, blockBytes)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = nvme.Close() })

	mgr, err := tier.NewManager(tier.Config{
		VRAMBlocks:    2,
		RAMBlocks:     1,
		NVMeBlocks:    4,
		BlockBytes:    blockBytes,
		HighWatermark: 0.75,
		LowWatermark:  0.5,
		Mover:         mover,
		NVMe:          nvme,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mgr.Close() })

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	// 1. Injected DMA D2H fault: VRAM must remain authoritative with bit-exact bytes.
	errDMA := errors.New("injected dma d2h fault")
	mover.SetFailToHost(func(int) error { return errDMA })

	want1 := blockPayload(1, blockBytes)
	p1, err := mgr.Alloc(1)
	if err != nil {
		t.Fatal(err)
	}
	if err := mover.WriteVRAM(p1.VRAMSlot, want1); err != nil {
		t.Fatal(err)
	}
	if err := mgr.Unpin(p1); err != nil {
		t.Fatal(err)
	}

	p2, err := mgr.Alloc(2)
	if err != nil {
		t.Fatal(err)
	}
	if err := mover.WriteVRAM(p2.VRAMSlot, blockPayload(2, blockBytes)); err != nil {
		t.Fatal(err)
	}
	if err := mgr.Unpin(p2); err != nil {
		t.Fatal(err)
	}
	if err := mgr.FlushBackground(ctx); err != nil {
		t.Fatal(err)
	}

	if st := mgr.Stats(); st.SpillErrors == 0 || st.VRAMUsed != 2 || st.RAMUsed != 0 {
		t.Fatalf("after DMA D2H fault, expected SpillErrors>0 and VRAM authoritative, got %+v", st)
	}
	if got, ok := mgr.LookupTier(1); !ok || got != tier.TierVRAM {
		t.Fatalf("LookupTier(1) after DMA fault = (%v, %v), want (VRAM, true)", got, ok)
	}
	// Verify K1 is still pinnable & bit-exact in VRAM.
	checkPin, err := mgr.Pin(1)
	if err != nil {
		t.Fatalf("Pin(1) after DMA fault: %v", err)
	}
	gotBuf := make([]byte, blockBytes)
	if err := mover.ReadVRAM(checkPin.VRAMSlot, gotBuf); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(gotBuf, want1) {
		t.Fatal("K1 corrupted after DMA D2H fault")
	}
	if err := mgr.Unpin(checkPin); err != nil {
		t.Fatal(err)
	}

	// Clear DMA fault: spilling to RAM now succeeds.
	mover.SetFailToHost(nil)
	if err := mgr.FlushBackground(ctx); err != nil {
		t.Fatal(err)
	}
	if st := mgr.Stats(); st.RAMUsed != 1 || st.VRAMUsed != 1 {
		t.Fatalf("after clearing DMA fault, stats = %+v, want VRAM=1 RAM=1", st)
	}

	// 2. Injected NVMe write fault: RAM must remain authoritative when RAM is full.
	errNVMe := errors.New("injected nvme write fault")
	nvme.SetWriteFault(func(int) error { return errNVMe })

	prevErrs := mgr.Stats().SpillErrors
	p3, err := mgr.Alloc(3)
	if err != nil {
		t.Fatal(err)
	}
	if err := mover.WriteVRAM(p3.VRAMSlot, blockPayload(3, blockBytes)); err != nil {
		t.Fatal(err)
	}
	if err := mgr.Unpin(p3); err != nil {
		t.Fatal(err)
	}
	if err := mgr.FlushBackground(ctx); err != nil {
		t.Fatal(err)
	}
	if st := mgr.Stats(); st.SpillErrors <= prevErrs || st.NVMeUsed != 0 || st.RAMUsed != 1 {
		t.Fatalf("after NVMe write fault, expected RAM authoritative and NVMeUsed=0, got %+v", st)
	}

	// 3. Injected DMA H2D fault: RAM remains authoritative on failed prefetch,
	// and retry after clearing fault succeeds bit-exact.
	nvme.SetWriteFault(nil)
	if err := mgr.FlushBackground(ctx); err != nil {
		t.Fatal(err)
	}
	// Find whichever key is currently in RAM.
	var ramKey tier.BlockKey
	for k := tier.BlockKey(1); k <= 3; k++ {
		if tt, ok := mgr.LookupTier(k); ok && tt == tier.TierRAM {
			ramKey = k
			break
		}
	}
	if ramKey == 0 {
		t.Fatalf("expected one block in RAM, stats=%+v", mgr.Stats())
	}

	errH2D := errors.New("injected dma h2d fault")
	mover.SetFailFromHost(func(int) error { return errH2D })
	futFail, err := mgr.Prefetch(ramKey)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := futFail.Wait(ctx); !errors.Is(err, errH2D) {
		t.Fatalf("Prefetch under H2D fault err = %v, want %v", err, errH2D)
	}
	if got, ok := mgr.LookupTier(ramKey); !ok || got != tier.TierRAM {
		t.Fatalf("LookupTier(%d) after H2D fault = (%v, %v), want (RAM, true)", ramKey, got, ok)
	}

	mover.SetFailFromHost(nil)
	futOK, err := mgr.Prefetch(ramKey)
	if err != nil {
		t.Fatal(err)
	}
	pOK, err := futOK.Wait(ctx)
	if err != nil {
		t.Fatalf("Prefetch retry after clearing H2D fault: %v", err)
	}
	if err := mover.ReadVRAM(pOK.VRAMSlot, gotBuf); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(gotBuf, blockPayload(ramKey, blockBytes)) {
		t.Fatalf("key %d payload mismatch after fault recovery", ramKey)
	}
	if err := mgr.Unpin(pOK); err != nil {
		t.Fatal(err)
	}
}

func TestMinimalSingleSlotGeometryNoDeadlock(t *testing.T) {
	const blockBytes = 64
	dir := t.TempDir()

	mgr, err := tier.NewManager(tier.Config{
		VRAMBlocks:    1,
		RAMBlocks:     1,
		NVMeBlocks:    4,
		BlockBytes:    blockBytes,
		HighWatermark: 1.0,
		LowWatermark:  0.0,
		NVMeDir:       dir,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mgr.Close() })

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	// Allocate 3 blocks through a 1-VRAM, 1-RAM geometry, driving K1 to NVMe.
	for k := tier.BlockKey(1); k <= 3; k++ {
		p, err := mgr.Alloc(k)
		if err != nil {
			t.Fatalf("Alloc(%d): %v", k, err)
		}
		if err := mgr.Mover().WriteVRAM(p.VRAMSlot, blockPayload(k, blockBytes)); err != nil {
			t.Fatal(err)
		}
		if err := mgr.Unpin(p); err != nil {
			t.Fatal(err)
		}
		if err := mgr.FlushBackground(ctx); err != nil {
			t.Fatalf("FlushBackground(%d): %v", k, err)
		}
	}

	// Prefetch K1 back through 1-slot RAM and 1-slot VRAM without deadlocking.
	fut, err := mgr.Prefetch(1)
	if err != nil {
		t.Fatal(err)
	}
	p1, err := fut.Wait(ctx)
	if err != nil {
		t.Fatalf("Prefetch(1).Wait on 1x1 geometry: %v", err)
	}
	buf := make([]byte, blockBytes)
	if err := mgr.Mover().ReadVRAM(p1.VRAMSlot, buf); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(buf, blockPayload(1, blockBytes)) {
		t.Fatal("1x1 geometry payload mismatch")
	}
	if err := mgr.Unpin(p1); err != nil {
		t.Fatal(err)
	}
}

func TestConcurrentRaceStress(t *testing.T) {
	const blockBytes = 128
	dir := t.TempDir()

	mover, err := tier.NewMemoryMover(tier.MemoryMoverConfig{
		Slots:         8,
		BlockBytes:    blockBytes,
		ToHostDelay:   200 * time.Microsecond,
		FromHostDelay: 200 * time.Microsecond,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mover.Close() })

	nvme, err := tier.NewNVMeStore(dir, 32, blockBytes)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = nvme.Close() })
	nvme.SetDelays(300*time.Microsecond, 300*time.Microsecond)

	mgr, err := tier.NewManager(tier.Config{
		VRAMBlocks:    8,
		RAMBlocks:     8,
		NVMeBlocks:    32,
		BlockBytes:    blockBytes,
		HighWatermark: 0.75,
		LowWatermark:  0.5,
		Mover:         mover,
		NVMe:          nvme,
	})
	if err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	// Seed 24 blocks so all three tiers are populated.
	for k := tier.BlockKey(1); k <= 24; k++ {
		var p *tier.Pin
		for {
			var err error
			p, err = mgr.Alloc(k)
			if errors.Is(err, tier.ErrVRAMExhausted) {
				if err := mgr.FlushBackground(ctx); err != nil {
					t.Fatal(err)
				}
				continue
			}
			if err != nil {
				t.Fatalf("seed Alloc(%d): %v", k, err)
			}
			break
		}
		if err := mover.WriteVRAM(p.VRAMSlot, blockPayload(k, blockBytes)); err != nil {
			t.Fatal(err)
		}
		if err := mgr.Unpin(p); err != nil {
			t.Fatal(err)
		}
	}

	var wg sync.WaitGroup
	var errCount atomic.Int64
	const workers = 6
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			buf := make([]byte, blockBytes)
			for step := 0; step < 30; step++ {
				k := tier.BlockKey(((id*7 + step) % 24) + 1)
				_, _ = mgr.LookupTier(k)
				_ = mgr.Stats()

				p, err := mgr.Pin(k)
				if errors.Is(err, tier.ErrNotInVRAM) {
					fut, perr := mgr.Prefetch(k)
					if perr != nil {
						if !errors.Is(perr, tier.ErrNotFound) && !errors.Is(perr, tier.ErrQueueFull) {
							errCount.Add(1)
						}
						continue
					}
					p, err = fut.Wait(ctx)
					if err != nil {
						if !errors.Is(err, tier.ErrVRAMExhausted) && !errors.Is(err, tier.ErrNotFound) {
							errCount.Add(1)
						}
						continue
					}
				} else if err != nil {
					if !errors.Is(err, tier.ErrNotFound) {
						errCount.Add(1)
					}
					continue
				}

				if err := mover.ReadVRAM(p.VRAMSlot, buf); err != nil {
					errCount.Add(1)
				} else if !bytes.Equal(buf, blockPayload(k, blockBytes)) {
					errCount.Add(1)
				}
				if err := mgr.Unpin(p); err != nil {
					errCount.Add(1)
				}
			}
		}(w)
	}
	wg.Wait()

	if err := mgr.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if n := errCount.Load(); n != 0 {
		t.Fatalf("concurrent stress observed %d unexpected errors/mismatches", n)
	}
	if v := mover.InFlightViolations(); v != 0 {
		t.Fatalf("InFlightViolations = %d, want 0", v)
	}
}

func TestPlantedMutants(t *testing.T) {
	t.Run("Mutant1_SyncSpillOnDecodePath", func(t *testing.T) {
		const threshold = 2 * time.Millisecond

		normalP99, _, _ := runDecodeLatencyHarness(t, false)
		mutantP99, _, _ := runDecodeLatencyHarness(t, true)
		t.Logf("mutant1 normal p99=%v, sync-spill mutant p99=%v (threshold=%v)", normalP99, mutantP99, threshold)

		normalExceeded := 0
		if normalP99 >= threshold {
			normalExceeded = 1
		}
		mutantCaught := 0
		if mutantP99 >= threshold {
			mutantCaught = 1
		}
		if err := cudatest.Assert(
			cudatest.Planted{Site: "synchronous spill on decode path", Reported: mutantCaught, Ran: true},
			cudatest.Adjacent{Site: "async non-stalling decode path", Reported: normalExceeded, Ran: true},
		); err != nil {
			t.Fatal(err)
		}
	})

	t.Run("Mutant2_PrematureVRAMReleaseBeforeWait", func(t *testing.T) {
		const blockBytes = 128
		mover, err := tier.NewMemoryMover(tier.MemoryMoverConfig{
			Slots:       2,
			BlockBytes:  blockBytes,
			ToHostDelay: 10 * time.Millisecond,
		})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = mover.Close() })

		// Adjacent control: wait for Completion.Wait before reusing slot 0.
		if err := mover.WriteVRAM(0, blockPayload(1, blockBytes)); err != nil {
			t.Fatal(err)
		}
		hostDst := make([]byte, blockBytes)
		compOK, err := mover.CopyToHostAsync(context.Background(), 0, hostDst)
		if err != nil {
			t.Fatal(err)
		}
		if err := compOK.Wait(context.Background()); err != nil {
			t.Fatal(err)
		}
		if err := mover.WriteVRAM(0, blockPayload(2, blockBytes)); err != nil {
			t.Fatalf("clean reuse after Completion.Wait failed: %v", err)
		}
		cleanViolations := int(mover.InFlightViolations())

		// Planted mutant: release and overwrite slot 1 BEFORE Completion.Wait finishes.
		if err := mover.WriteVRAM(1, blockPayload(3, blockBytes)); err != nil {
			t.Fatal(err)
		}
		compMutant, err := mover.CopyToHostAsync(context.Background(), 1, hostDst)
		if err != nil {
			t.Fatal(err)
		}
		overwriteErr := mover.WriteVRAM(1, blockPayload(4, blockBytes))
		if err := compMutant.Wait(context.Background()); err != nil {
			t.Fatal(err)
		}

		mutantCaught := 0
		if errors.Is(overwriteErr, tier.ErrSlotInFlight) && mover.InFlightViolations() > 0 {
			mutantCaught = 1
		}
		if err := cudatest.Assert(
			cudatest.Planted{Site: "premature VRAM slot reuse before Completion.Wait", Reported: mutantCaught, Ran: true},
			cudatest.Adjacent{Site: "VRAM slot reuse after Completion.Wait", Reported: cleanViolations, Ran: true},
		); err != nil {
			t.Fatal(err)
		}
	})
}
