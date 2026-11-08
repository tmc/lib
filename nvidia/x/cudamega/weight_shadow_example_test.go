package cudamega_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudamega"
)

func ExampleNewWeightShadowRing() {
	cfg := cudamega.WeightShadowConfig{
		FuncPrefix:  "cudamega_shadow",
		TotalParams: 4,
		ElemBytes:   4,
		Banks:       2,
	}
	ring, err := cudamega.NewWeightShadowRing(cfg)
	if err != nil {
		panic(err)
	}

	epoch1, bank1, err := ring.PublishStep([]float32{1.0, 2.0, 3.0, 4.0})
	if err != nil {
		panic(err)
	}
	snapEpoch, snapBank, snap := ring.AcquireSnapshot()
	src, err := cudamega.EmitWeightShadowSource(cfg)
	if err != nil {
		panic(err)
	}

	fmt.Printf("bank_bytes=%d total_bytes=%d epoch=%d bank=%d snap_epoch=%d snap_bank=%d snap0=%.1f next_write=%d has_select=%t\n",
		cfg.BankBytes(),
		cfg.TotalShadowBytes(),
		epoch1,
		bank1,
		snapEpoch,
		snapBank,
		snap[0],
		ring.StagingWriteBank(),
		strings.Contains(src, "cudamega_shadow_select_bank_f32"),
	)
	// Output:
	// bank_bytes=16 total_bytes=32 epoch=1 bank=1 snap_epoch=1 snap_bank=1 snap0=1.0 next_write=0 has_select=true
}
