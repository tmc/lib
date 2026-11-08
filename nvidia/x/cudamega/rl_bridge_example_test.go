package cudamega_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudamega"
)

func ExampleNewRLBridge() {
	bridge, err := cudamega.NewRLBridge(cudamega.RLBridgeConfig{
		FrameWidth:   320,
		FrameHeight:  200,
		ObsWidth:     16,
		ObsHeight:    10,
		NumActions:   8,
		GroupSize:    4,
		ClipEps:      0.2,
		LearningRate: 0.25,
	})
	if err != nil {
		panic(err)
	}

	fb := make([]byte, 320*200)
	for i := range fb {
		fb[i] = 255
	}
	obs, err := bridge.DownsampleFrame(fb)
	if err != nil {
		panic(err)
	}

	weights := make([]float32, 8*bridge.Config().ObsDim())
	records := []cudamega.RLStepRecord{
		{Obs: obs, Action: cudamega.DoomActionIdle, LogProb: -2.0794, Reward: 0.0},
		{Obs: obs, Action: cudamega.DoomActionForward, LogProb: -2.0794, Reward: 2.0},
		{Obs: obs, Action: cudamega.DoomActionFire, LogProb: -2.0794, Reward: 1.0},
		{Obs: obs, Action: cudamega.DoomActionForwardFire, LogProb: -2.0794, Reward: 10.0},
	}
	rewards := []float32{0.0, 2.0, 1.0, 10.0}
	for range 8 {
		if _, _, err := bridge.UpdateGRPO(rewards, records, weights); err != nil {
			panic(err)
		}
	}

	cmd, act, _, err := bridge.SelectAction(obs, weights, 7)
	if err != nil {
		panic(err)
	}
	src, err := bridge.EmitCUDA("cudamega_rl_bridge_step")
	if err != nil {
		panic(err)
	}

	fmt.Printf("obs_dim=%d action=%d forward=%d buttons=%d has_cuda=%t\n",
		len(obs),
		act,
		cmd.ForwardMove,
		cmd.Buttons,
		strings.Contains(src, "rl_grpo_update_l2"),
	)
	// Output:
	// obs_dim=160 action=7 forward=50 buttons=1 has_cuda=true
}
