package layout_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func ExampleNewUnicastRingPlan() {
	plan, err := layout.NewUnicastRingPlan(layout.UnicastRingConfig{
		Stages:       3,
		TileWidth:    64,
		TileHeight:   32,
		ElementBytes: 2,
		SwizzleBytes: 128,
		TargetArch:   "sm_121a",
	})
	if err != nil {
		panic(err)
	}
	src, err := plan.EmitCUDA("tma_unicast_stage_ring")
	if err != nil {
		panic(err)
	}
	fmt.Printf("target=%s stages=%d tile=%dB shared=%dB bulk2d=%t\n",
		plan.Config().TargetArch,
		plan.Config().Stages,
		plan.Config().TileBytes(),
		plan.Config().SharedBytes(),
		strings.Contains(src, "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"),
	)
	// Output:
	// target=sm_121a stages=3 tile=4096B shared=12312B bulk2d=true
}
