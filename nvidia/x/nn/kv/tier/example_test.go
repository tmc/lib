package tier_test

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"time"

	"github.com/tmc/lib/nvidia/x/nn/kv/tier"
)

func Example() {
	dir, err := os.MkdirTemp("", "kvtier-example-*")
	if err != nil {
		panic(err)
	}
	defer os.RemoveAll(dir)

	mgr, err := tier.NewManager(tier.Config{
		VRAMBlocks:    2,
		RAMBlocks:     1,
		NVMeBlocks:    4,
		BlockBytes:    64,
		HighWatermark: 0.75,
		LowWatermark:  0.5,
		NVMeDir:       dir,
	})
	if err != nil {
		panic(err)
	}
	defer mgr.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	want := bytes.Repeat([]byte("kv-block"), 8)
	pin1, err := mgr.Alloc(1)
	if err != nil {
		panic(err)
	}
	if err := mgr.Mover().WriteVRAM(pin1.VRAMSlot, want); err != nil {
		panic(err)
	}
	if err := mgr.Unpin(pin1); err != nil {
		panic(err)
	}

	// Allocating more blocks drives key 1 down through RAM to NVMe.
	for k := tier.BlockKey(2); k <= 4; k++ {
		p, err := mgr.Alloc(k)
		if err != nil {
			panic(err)
		}
		if err := mgr.Unpin(p); err != nil {
			panic(err)
		}
		if err := mgr.FlushBackground(ctx); err != nil {
			panic(err)
		}
	}

	t1, _ := mgr.LookupTier(1)
	fut, err := mgr.Prefetch(1)
	if err != nil {
		panic(err)
	}
	restored, err := fut.Wait(ctx)
	if err != nil {
		panic(err)
	}
	got := make([]byte, 64)
	if err := mgr.Mover().ReadVRAM(restored.VRAMSlot, got); err != nil {
		panic(err)
	}
	if err := mgr.Unpin(restored); err != nil {
		panic(err)
	}
	t2, _ := mgr.LookupTier(1)

	fmt.Printf("spilled=%s restored=%s match=%v\n", t1, t2, bytes.Equal(got, want))
	// Output:
	// spilled=NVMe restored=VRAM match=true
}
