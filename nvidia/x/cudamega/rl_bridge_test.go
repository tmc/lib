package cudamega

import (
	"math"
	"strings"
	"testing"
)

func TestDiscreteActionToTicCmd(t *testing.T) {
	tests := []struct {
		name   string
		action int
		want   DoomTicCmd
	}{
		{
			name:   "idle",
			action: DoomActionIdle,
			want:   DoomTicCmd{},
		},
		{
			name:   "forward",
			action: DoomActionForward,
			want:   DoomTicCmd{ForwardMove: 50},
		},
		{
			name:   "strafe left",
			action: DoomActionStrafeLeft,
			want:   DoomTicCmd{SideMove: -40},
		},
		{
			name:   "strafe right",
			action: DoomActionStrafeRight,
			want:   DoomTicCmd{SideMove: 40},
		},
		{
			name:   "turn left",
			action: DoomActionTurnLeft,
			want:   DoomTicCmd{AngleTurn: 512},
		},
		{
			name:   "turn right",
			action: DoomActionTurnRight,
			want:   DoomTicCmd{AngleTurn: -512},
		},
		{
			name:   "fire",
			action: DoomActionFire,
			want:   DoomTicCmd{Buttons: DoomButtonFire},
		},
		{
			name:   "forward and fire",
			action: DoomActionForwardFire,
			want:   DoomTicCmd{ForwardMove: 50, Buttons: DoomButtonFire},
		},
		{
			name:   "negative action defaults to idle",
			action: -1,
			want:   DoomTicCmd{},
		},
		{
			name:   "out of range action defaults to idle",
			action: 99,
			want:   DoomTicCmd{},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := DiscreteActionToTicCmd(tc.action)
			if got != tc.want {
				t.Errorf("DiscreteActionToTicCmd(%d) = %+v, want %+v", tc.action, got, tc.want)
			}
		})
	}
}

func TestRLBridgeConfigValidate(t *testing.T) {
	base := RLBridgeConfig{
		FrameWidth:   320,
		FrameHeight:  200,
		ObsWidth:     16,
		ObsHeight:    10,
		NumActions:   8,
		GroupSize:    4,
		ClipEps:      0.2,
		LearningRate: 0.1,
	}

	if got := base.ObsDim(); got != 160 {
		t.Fatalf("ObsDim() = %d, want 160", got)
	}

	tests := []struct {
		name    string
		mutate  func(*RLBridgeConfig)
		wantErr bool
	}{
		{
			name:    "valid default",
			mutate:  func(*RLBridgeConfig) {},
			wantErr: false,
		},
		{
			name:    "zero FrameWidth",
			mutate:  func(c *RLBridgeConfig) { c.FrameWidth = 0 },
			wantErr: true,
		},
		{
			name:    "zero FrameHeight",
			mutate:  func(c *RLBridgeConfig) { c.FrameHeight = 0 },
			wantErr: true,
		},
		{
			name:    "zero ObsWidth",
			mutate:  func(c *RLBridgeConfig) { c.ObsWidth = 0 },
			wantErr: true,
		},
		{
			name:    "zero ObsHeight",
			mutate:  func(c *RLBridgeConfig) { c.ObsHeight = 0 },
			wantErr: true,
		},
		{
			name:    "ObsWidth exceeds FrameWidth",
			mutate:  func(c *RLBridgeConfig) { c.ObsWidth = 640 },
			wantErr: true,
		},
		{
			name:    "ObsHeight exceeds FrameHeight",
			mutate:  func(c *RLBridgeConfig) { c.ObsHeight = 400 },
			wantErr: true,
		},
		{
			name:    "NumActions less than 2",
			mutate:  func(c *RLBridgeConfig) { c.NumActions = 1 },
			wantErr: true,
		},
		{
			name:    "GroupSize less than 2",
			mutate:  func(c *RLBridgeConfig) { c.GroupSize = 1 },
			wantErr: true,
		},
		{
			name:    "non-positive ClipEps",
			mutate:  func(c *RLBridgeConfig) { c.ClipEps = 0 },
			wantErr: true,
		},
		{
			name:    "ClipEps >= 1",
			mutate:  func(c *RLBridgeConfig) { c.ClipEps = 1.0 },
			wantErr: true,
		},
		{
			name:    "non-positive LearningRate",
			mutate:  func(c *RLBridgeConfig) { c.LearningRate = 0 },
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg := base
			tc.mutate(&cfg)
			_, err := NewRLBridge(cfg)
			if (err != nil) != tc.wantErr {
				t.Fatalf("NewRLBridge(%+v) error = %v, wantErr %v", cfg, err, tc.wantErr)
			}
		})
	}
}

func TestRLBridgeDownsampleFrame(t *testing.T) {
	cfg := RLBridgeConfig{
		FrameWidth:   4,
		FrameHeight:  4,
		ObsWidth:     2,
		ObsHeight:    2,
		NumActions:   8,
		GroupSize:    4,
		ClipEps:      0.2,
		LearningRate: 0.1,
	}
	bridge, err := NewRLBridge(cfg)
	if err != nil {
		t.Fatalf("NewRLBridge: %v", err)
	}
	if bridge.Config() != cfg {
		t.Fatalf("Config() = %+v, want %+v", bridge.Config(), cfg)
	}

	tests := []struct {
		name    string
		fb      []byte
		want    []float32
		wantErr bool
	}{
		{
			name: "quadrant levels",
			fb: []byte{
				0, 0, 255, 255,
				0, 0, 255, 255,
				51, 51, 102, 102,
				51, 51, 102, 102,
			},
			want:    []float32{0.0, 1.0, 0.2, 0.4},
			wantErr: false,
		},
		{
			name:    "wrong framebuffer size",
			fb:      []byte{1, 2, 3},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := bridge.DownsampleFrame(tc.fb)
			if (err != nil) != tc.wantErr {
				t.Fatalf("DownsampleFrame error = %v, wantErr %v", err, tc.wantErr)
			}
			if tc.wantErr {
				return
			}
			if len(got) != len(tc.want) {
				t.Fatalf("len(got) = %d, want %d", len(got), len(tc.want))
			}
			for i := range tc.want {
				if math.Abs(float64(got[i]-tc.want[i])) > 1e-5 {
					t.Errorf("obs[%d] = %f, want %f", i, got[i], tc.want[i])
				}
			}
		})
	}
}

func TestRLBridgeSelectActionAndUpdateGRPO(t *testing.T) {
	cfg := RLBridgeConfig{
		FrameWidth:   320,
		FrameHeight:  200,
		ObsWidth:     16,
		ObsHeight:    10,
		NumActions:   8,
		GroupSize:    8,
		ClipEps:      0.2,
		LearningRate: 0.5,
	}
	bridge, err := NewRLBridge(cfg)
	if err != nil {
		t.Fatalf("NewRLBridge: %v", err)
	}

	fb := make([]byte, cfg.FrameWidth*cfg.FrameHeight)
	for i := range fb {
		fb[i] = 204 // 0.8 normalized intensity
	}
	obs, err := bridge.DownsampleFrame(fb)
	if err != nil {
		t.Fatalf("DownsampleFrame: %v", err)
	}

	obsDim := cfg.ObsDim()
	weights := make([]float32, cfg.NumActions*obsDim)

	initProbs := bridge.actionProbs(obs, weights)
	initForwardFireProb := initProbs[DoomActionForwardFire]
	if math.Abs(float64(initForwardFireProb-0.125)) > 1e-5 {
		t.Fatalf("initial uniform prob = %f, want 0.125", initForwardFireProb)
	}

	for step := 0; step < 6; step++ {
		records := make([]RLStepRecord, cfg.GroupSize)
		rewards := make([]float32, cfg.GroupSize)
		for g := 0; g < cfg.GroupSize; g++ {
			act := g % cfg.NumActions
			probs := bridge.actionProbs(obs, weights)
			lp := float32(math.Log(float64(probs[act])))
			rew := float32(0.0)
			if act == DoomActionForwardFire {
				rew = 10.0
			} else if act == DoomActionForward {
				rew = 2.0
			} else {
				rew = -1.0
			}
			records[g] = RLStepRecord{
				Obs:     obs,
				Action:  act,
				LogProb: lp,
				Reward:  rew,
			}
			rewards[g] = rew
		}

		meanAdv, loss, err := bridge.UpdateGRPO(rewards, records, weights)
		if err != nil {
			t.Fatalf("UpdateGRPO step %d: %v", step, err)
		}
		if math.Abs(float64(meanAdv)) > 1e-4 {
			t.Errorf("step %d meanAdvantage = %f, want ~0", step, meanAdv)
		}
		if math.IsNaN(float64(loss)) || math.IsInf(float64(loss), 0) {
			t.Errorf("step %d policyLoss = %v, want finite", step, loss)
		}
	}

	trainedProbs := bridge.actionProbs(obs, weights)
	trainedForwardFireProb := trainedProbs[DoomActionForwardFire]
	if trainedForwardFireProb <= initForwardFireProb {
		t.Fatalf("trainedForwardFireProb = %f <= initForwardFireProb = %f",
			trainedForwardFireProb, initForwardFireProb)
	}

	cmd, act, lp, err := bridge.SelectAction(obs, weights, 42)
	if err != nil {
		t.Fatalf("SelectAction: %v", err)
	}
	if act != DoomActionForwardFire {
		t.Errorf("SelectAction action = %d, want %d (prob=%f)", act, DoomActionForwardFire, trainedForwardFireProb)
	}
	if cmd != DiscreteActionToTicCmd(DoomActionForwardFire) {
		t.Errorf("SelectAction cmd = %+v, want %+v", cmd, DiscreteActionToTicCmd(DoomActionForwardFire))
	}
	if lp > 0 || math.IsNaN(float64(lp)) {
		t.Errorf("SelectAction logProb = %f, want <= 0 and finite", lp)
	}
}

func TestRLBridgeEmitCUDA(t *testing.T) {
	cfg := RLBridgeConfig{
		FrameWidth:   320,
		FrameHeight:  200,
		ObsWidth:     16,
		ObsHeight:    10,
		NumActions:   8,
		GroupSize:    4,
		ClipEps:      0.2,
		LearningRate: 0.05,
	}
	bridge, err := NewRLBridge(cfg)
	if err != nil {
		t.Fatalf("NewRLBridge: %v", err)
	}

	if _, err := bridge.EmitCUDA("9invalid"); err == nil {
		t.Fatal("EmitCUDA with invalid C identifier succeeded, want error")
	}

	src, err := bridge.EmitCUDA("cudamega_rl_step")
	if err != nil {
		t.Fatalf("EmitCUDA: %v", err)
	}

	wantSubstrings := []string{
		"DoomTicCmd",
		"rl_downsample_frame_l2",
		"rl_policy_act_l2",
		"rl_grpo_update_l2",
		"cudamega_rl_step",
		"#define CUDAMEGA_RL_FRAME_W 320",
		"#define CUDAMEGA_RL_FRAME_H 200",
		"#define CUDAMEGA_RL_OBS_DIM 160",
	}
	for _, want := range wantSubstrings {
		if !strings.Contains(src, want) {
			t.Errorf("EmitCUDA missing %q\nsource:\n%s", want, src)
		}
	}
}
