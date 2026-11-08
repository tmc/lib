package cudamega_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudamega"
)

func ExampleSimulateWorkSteal() {
	cfg := cudamega.WorkStealConfig{
		EntryName:           "cudamega_worksteal_entry",
		TotalSMs:            48,
		TrainSMs:            36,
		ServeSMs:            8,
		SimSMs:              4,
		FrameIntervalNs:     28571429,
		FrameWorkEstimateNs: 2500000,
		GuardMarginNs:       500000,
		ServeSlots:          8,
	}

	stats, err := cudamega.SimulateWorkSteal(cfg, 1_000_000_000, 250_000)
	if err != nil {
		panic(err)
	}
	src, err := cudamega.EmitWorkStealDispatchSource(cfg)
	if err != nil {
		panic(err)
	}

	fmt.Printf("frames=%d stolen_tiles=%d serve_streams=%d effective_train_sms=%.2f has_steal_helper=%t\n",
		stats.SimFramesRendered,
		stats.StolenTrainTiles,
		stats.ActiveServeStreams,
		stats.EffectiveTrainSMs,
		strings.Contains(src, "cudamega_sim_can_steal_tile"),
	)
	// Output:
	// frames=35 stolen_tiles=14280 serve_streams=8 effective_train_sms=39.57 has_steal_helper=true
}
