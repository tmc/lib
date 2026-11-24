package weightipc_test

import (
	"bytes"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda/weightipc"
)

func ExampleMatchManifest() {
	src := []weightipc.TensorDesc{
		{Name: "embed.weight", Dtype: "bf16", NBytes: 4096, Addr: 0x1000, DeviceID: 0, MemType: weightipc.MemTypeVRAM},
	}
	dst := []weightipc.TensorDesc{
		{Name: "embed.weight", Dtype: "bf16", NBytes: 4096, Addr: 0x8000, DeviceID: 1, MemType: weightipc.MemTypeVRAM},
	}
	plan, err := weightipc.MatchManifest(src, dst, weightipc.MatchOptions{RequireExactMatch: true})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("matched=%d bytes=%d partial=%v\n", plan.MatchedTensors, plan.TotalBytes, plan.Partial)
	// Output:
	// matched=1 bytes=4096 partial=false
}

func ExamplePositionChecksum() {
	sum, err := weightipc.PositionChecksum(bytes.NewReader([]byte("modelexpress")))
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("0x%08x\n", sum)
	// Output:
	// 0x15f6d926
}

func ExampleValidateNoOverlap() {
	err := weightipc.ValidateNoOverlap(
		[]weightipc.ByteRange{{Name: "weight", Start: 0x1000, End: 0x2000}},
		[]weightipc.ByteRange{{Name: "kv_cache", Start: 0x2000, End: 0x3000}},
		nil,
	)
	fmt.Println("ok:", err == nil)
	// Output:
	// ok: true
}
