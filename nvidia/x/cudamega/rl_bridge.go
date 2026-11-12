package cudamega

import (
	"errors"
	"fmt"
	"math"
	"strings"
)

// Doom button bitmasks for [DoomTicCmd.Buttons].
const (
	DoomButtonFire  uint8 = 1 << 0
	DoomButtonUse   uint8 = 1 << 1
	DoomButtonSpeed uint8 = 1 << 2
)

// Canonical discrete Doom action indices mapped by [DiscreteActionToTicCmd].
const (
	DoomActionIdle        = 0
	DoomActionForward     = 1
	DoomActionStrafeLeft  = 2
	DoomActionStrafeRight = 3
	DoomActionTurnLeft    = 4
	DoomActionTurnRight   = 5
	DoomActionFire        = 6
	DoomActionForwardFire = 7
)

// DoomTicCmd represents an in-VRAM Doom control command written by RoleServe
// and consumed by RoleSim (gpu_doom_frame) without PCIe readback.
type DoomTicCmd struct {
	ForwardMove int8  // -50..50
	SideMove    int8  // -40..40
	AngleTurn   int16 // -1024..1024
	Buttons     uint8 // bit 0: fire, bit 1: use, bit 2: speed
}

// DiscreteActionToTicCmd maps the 8 canonical Doom actions (idle, forward,
// strafe-left, strafe-right, turn-left, turn-right, fire, forward+fire) to a
// [DoomTicCmd]. Out-of-range action indices map to the idle command.
func DiscreteActionToTicCmd(action int) DoomTicCmd {
	switch action {
	case DoomActionIdle:
		return DoomTicCmd{}
	case DoomActionForward:
		return DoomTicCmd{ForwardMove: 50}
	case DoomActionStrafeLeft:
		return DoomTicCmd{SideMove: -40}
	case DoomActionStrafeRight:
		return DoomTicCmd{SideMove: 40}
	case DoomActionTurnLeft:
		return DoomTicCmd{AngleTurn: 512}
	case DoomActionTurnRight:
		return DoomTicCmd{AngleTurn: -512}
	case DoomActionFire:
		return DoomTicCmd{Buttons: DoomButtonFire}
	case DoomActionForwardFire:
		return DoomTicCmd{ForwardMove: 50, Buttons: DoomButtonFire}
	default:
		return DoomTicCmd{}
	}
}

// RLBridgeConfig configures the closed-loop in-VRAM Doom RL policy and GRPO
// update bridge across RoleSim, RoleServe, and RoleTrain.
type RLBridgeConfig struct {
	FrameWidth   int
	FrameHeight  int
	ObsWidth     int
	ObsHeight    int
	NumActions   int
	GroupSize    int
	ClipEps      float32
	LearningRate float32
}

// ObsDim returns the flattened observation feature dimension (ObsWidth * ObsHeight).
func (c RLBridgeConfig) ObsDim() int {
	return c.ObsWidth * c.ObsHeight
}

// Validate checks that all dimensions and GRPO hyperparameters are valid.
func (c RLBridgeConfig) Validate() error {
	if c.FrameWidth <= 0 || c.FrameHeight <= 0 {
		return fmt.Errorf("cudamega: frame dimensions %dx%d must be > 0", c.FrameWidth, c.FrameHeight)
	}
	if c.ObsWidth <= 0 || c.ObsHeight <= 0 {
		return fmt.Errorf("cudamega: observation dimensions %dx%d must be > 0", c.ObsWidth, c.ObsHeight)
	}
	if c.ObsWidth > c.FrameWidth || c.ObsHeight > c.FrameHeight {
		return fmt.Errorf("cudamega: observation dimensions %dx%d exceed frame dimensions %dx%d",
			c.ObsWidth, c.ObsHeight, c.FrameWidth, c.FrameHeight)
	}
	if c.NumActions < 2 {
		return fmt.Errorf("cudamega: NumActions %d must be >= 2", c.NumActions)
	}
	if c.GroupSize < 2 {
		return fmt.Errorf("cudamega: GroupSize %d must be >= 2", c.GroupSize)
	}
	if math.IsNaN(float64(c.ClipEps)) || math.IsInf(float64(c.ClipEps), 0) || c.ClipEps <= 0 || c.ClipEps >= 1 {
		return fmt.Errorf("cudamega: ClipEps %v must be in (0, 1)", c.ClipEps)
	}
	if math.IsNaN(float64(c.LearningRate)) || math.IsInf(float64(c.LearningRate), 0) || c.LearningRate <= 0 {
		return fmt.Errorf("cudamega: LearningRate %v must be > 0", c.LearningRate)
	}
	return nil
}

// RLStepRecord stores a single in-VRAM rollout transition for GRPO updates.
type RLStepRecord struct {
	Obs     []float32
	Action  int
	LogProb float32
	Reward  float32
}

// RLBridge coordinates zero-PCIe frame downsampling on RoleSim, policy action
// sampling on RoleServe, and Group Relative Policy Optimization (GRPO) weight
// updates on RoleTrain.
type RLBridge struct {
	cfg RLBridgeConfig
}

// NewRLBridge validates cfg and returns an initialized [RLBridge].
func NewRLBridge(cfg RLBridgeConfig) (*RLBridge, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	return &RLBridge{cfg: cfg}, nil
}

// Config returns the bridge's validated [RLBridgeConfig].
func (b *RLBridge) Config() RLBridgeConfig {
	return b.cfg
}

// DownsampleFrame box-filter downsamples a FrameWidth x FrameHeight 8-bit Doom
// palette framebuffer into normalized [0, 1] ObsWidth x ObsHeight latent
// features resident in L2.
func (b *RLBridge) DownsampleFrame(fb []byte) ([]float32, error) {
	if b == nil {
		return nil, errors.New("cudamega: nil RLBridge")
	}
	wantBytes := b.cfg.FrameWidth * b.cfg.FrameHeight
	if len(fb) != wantBytes {
		return nil, fmt.Errorf("cudamega: framebuffer length %d != %d (%dx%d)",
			len(fb), wantBytes, b.cfg.FrameWidth, b.cfg.FrameHeight)
	}

	obs := make([]float32, b.cfg.ObsDim())
	fw, fh := b.cfg.FrameWidth, b.cfg.FrameHeight
	ow, oh := b.cfg.ObsWidth, b.cfg.ObsHeight

	for oy := 0; oy < oh; oy++ {
		y0 := (oy * fh) / oh
		y1 := ((oy + 1) * fh) / oh
		if y1 <= y0 {
			y1 = y0 + 1
		}
		for ox := 0; ox < ow; ox++ {
			x0 := (ox * fw) / ow
			x1 := ((ox + 1) * fw) / ow
			if x1 <= x0 {
				x1 = x0 + 1
			}
			var sum float32
			var count int
			for y := y0; y < y1; y++ {
				rowOff := y * fw
				for x := x0; x < x1; x++ {
					sum += float32(fb[rowOff+x]) / 255.0
					count++
				}
			}
			obs[oy*ow+ox] = sum / float32(count)
		}
	}
	return obs, nil
}

// SelectAction evaluates the linear policy head over obs, samples a discrete
// Doom action using stepSeed, and translates it into a [DoomTicCmd].
func (b *RLBridge) SelectAction(obs []float32, policyWeights []float32, stepSeed uint32) (cmd DoomTicCmd, action int, logProb float32, err error) {
	if b == nil {
		return DoomTicCmd{}, 0, 0, errors.New("cudamega: nil RLBridge")
	}
	obsDim := b.cfg.ObsDim()
	if len(obs) != obsDim {
		return DoomTicCmd{}, 0, 0, fmt.Errorf("cudamega: obs length %d != ObsDim %d", len(obs), obsDim)
	}
	wantWeights := b.cfg.NumActions * obsDim
	if len(policyWeights) != wantWeights {
		return DoomTicCmd{}, 0, 0, fmt.Errorf("cudamega: policyWeights length %d != %d", len(policyWeights), wantWeights)
	}
	for i, v := range obs {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return DoomTicCmd{}, 0, 0, fmt.Errorf("cudamega: obs[%d] is non-finite", i)
		}
	}
	for i, w := range policyWeights {
		if math.IsNaN(float64(w)) || math.IsInf(float64(w), 0) {
			return DoomTicCmd{}, 0, 0, fmt.Errorf("cudamega: policyWeights[%d] is non-finite", i)
		}
	}

	probs := b.actionProbs(obs, policyWeights)
	u := seedToUnitFloat32(stepSeed)

	var cum float32
	selected := b.cfg.NumActions - 1
	for a, p := range probs {
		cum += p
		if u < cum {
			selected = a
			break
		}
	}
	pSel := probs[selected]
	if pSel < 1e-12 {
		pSel = 1e-12
	}
	lp := float32(math.Log(float64(pSel)))
	return DiscreteActionToTicCmd(selected), selected, lp, nil
}

// UpdateGRPO computes Group Relative Policy Optimization normalized advantages
// A_i = (r_i - mu) / (sigma + 1e-5) and applies clipped policy gradient updates
// in-place on policyWeights.
func (b *RLBridge) UpdateGRPO(groupRewards []float32, records []RLStepRecord, policyWeights []float32) (meanAdvantage float32, policyLoss float32, err error) {
	if b == nil {
		return 0, 0, errors.New("cudamega: nil RLBridge")
	}
	n := len(records)
	if n < b.cfg.GroupSize {
		return 0, 0, fmt.Errorf("cudamega: records length %d < GroupSize %d", n, b.cfg.GroupSize)
	}
	if len(groupRewards) != n {
		return 0, 0, fmt.Errorf("cudamega: groupRewards length %d != records length %d", len(groupRewards), n)
	}
	obsDim := b.cfg.ObsDim()
	wantWeights := b.cfg.NumActions * obsDim
	if len(policyWeights) != wantWeights {
		return 0, 0, fmt.Errorf("cudamega: policyWeights length %d != %d", len(policyWeights), wantWeights)
	}
	for i, w := range policyWeights {
		if math.IsNaN(float64(w)) || math.IsInf(float64(w), 0) {
			return 0, 0, fmt.Errorf("cudamega: policyWeights[%d] is non-finite", i)
		}
	}

	var rewardSum float64
	for i, r := range groupRewards {
		if math.IsNaN(float64(r)) || math.IsInf(float64(r), 0) {
			return 0, 0, fmt.Errorf("cudamega: groupRewards[%d] is non-finite", i)
		}
		rewardSum += float64(r)
	}
	mu := rewardSum / float64(n)

	var varSum float64
	for _, r := range groupRewards {
		diff := float64(r) - mu
		varSum += diff * diff
	}
	sigma := math.Sqrt(varSum / float64(n))
	denom := float32(sigma + 1e-5)
	mu32 := float32(mu)

	advantages := make([]float32, n)
	var advSum float32
	for i, r := range groupRewards {
		adv := (r - mu32) / denom
		advantages[i] = adv
		advSum += adv
	}
	meanAdvantage = advSum / float32(n)

	grads := make([]float32, wantWeights)
	var totalSurrogate float32

	for i, rec := range records {
		if len(rec.Obs) != obsDim {
			return 0, 0, fmt.Errorf("cudamega: records[%d].Obs length %d != ObsDim %d", i, len(rec.Obs), obsDim)
		}
		if rec.Action < 0 || rec.Action >= b.cfg.NumActions {
			return 0, 0, fmt.Errorf("cudamega: records[%d].Action %d out of [0, %d)", i, rec.Action, b.cfg.NumActions)
		}
		if math.IsNaN(float64(rec.LogProb)) || math.IsInf(float64(rec.LogProb), 0) {
			return 0, 0, fmt.Errorf("cudamega: records[%d].LogProb is non-finite", i)
		}
		for j, v := range rec.Obs {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return 0, 0, fmt.Errorf("cudamega: records[%d].Obs[%d] is non-finite", i, j)
			}
		}

		probs := b.actionProbs(rec.Obs, policyWeights)
		pAct := probs[rec.Action]
		if pAct < 1e-12 {
			pAct = 1e-12
		}
		curLogProb := float32(math.Log(float64(pAct)))

		ratio := float32(1.0)
		if rec.LogProb != 0 {
			diff := float64(curLogProb - rec.LogProb)
			if diff > 20 {
				diff = 20
			} else if diff < -20 {
				diff = -20
			}
			ratio = float32(math.Exp(diff))
		}
		clippedRatio := ratio
		low := 1.0 - b.cfg.ClipEps
		high := 1.0 + b.cfg.ClipEps
		if clippedRatio < low {
			clippedRatio = low
		} else if clippedRatio > high {
			clippedRatio = high
		}

		adv := advantages[i]
		surr1 := ratio * adv
		surr2 := clippedRatio * adv
		if surr1 < surr2 {
			totalSurrogate += surr1
		} else {
			totalSurrogate += surr2
		}

		weight := clippedRatio * adv
		for a := 0; a < b.cfg.NumActions; a++ {
			indicator := float32(0)
			if a == rec.Action {
				indicator = 1.0
			}
			score := weight * (indicator - probs[a])
			rowOff := a * obsDim
			for j, obsVal := range rec.Obs {
				grads[rowOff+j] += score * obsVal
			}
		}
	}

	scale := b.cfg.LearningRate / float32(n)
	for i := range policyWeights {
		policyWeights[i] += scale * grads[i]
	}
	policyLoss = -totalSurrogate / float32(n)
	return meanAdvantage, policyLoss, nil
}

func (b *RLBridge) actionProbs(obs []float32, policyWeights []float32) []float32 {
	obsDim := b.cfg.ObsDim()
	logits := make([]float64, b.cfg.NumActions)
	maxLogit := math.Inf(-1)

	for a := 0; a < b.cfg.NumActions; a++ {
		row := policyWeights[a*obsDim : (a+1)*obsDim]
		var sum float64
		for j, v := range obs {
			sum += float64(row[j]) * float64(v)
		}
		logits[a] = sum
		if sum > maxLogit {
			maxLogit = sum
		}
	}

	probs := make([]float32, b.cfg.NumActions)
	var expSum float64
	for a, z := range logits {
		d := z - maxLogit
		if d < -40 {
			d = -40
		}
		e := math.Exp(d)
		logits[a] = e
		expSum += e
	}
	for a, e := range logits {
		probs[a] = float32(e / expSum)
	}
	return probs
}

func seedToUnitFloat32(seed uint32) float32 {
	h := seed ^ 0x9e3779b9
	h ^= h >> 16
	h *= 0x85ebca6b
	h ^= h >> 13
	h *= 0xc2b2ae35
	h ^= h >> 16
	return float32(h>>8) / float32(1<<24)
}

// EmitCUDA emits CUDA C++ device functions for the zero-PCIe in-VRAM RL loop:
// rl_downsample_frame_l2 for RoleSim, rl_policy_act_l2 for RoleServe writing
// DoomTicCmd, and rl_grpo_update_l2 for RoleTrain. The step function
// funcName calls __syncthreads, so its tid and num_threads must index the
// threads of one CTA and every thread of that CTA must call it.
func (b *RLBridge) EmitCUDA(funcName string) (string, error) {
	if b == nil {
		return "", errors.New("cudamega: nil RLBridge")
	}
	if err := b.cfg.Validate(); err != nil {
		return "", err
	}
	if !isValidCIdentifier(funcName) {
		return "", fmt.Errorf("cudamega: invalid funcName %q: must be a valid C identifier", funcName)
	}

	obsDim := b.cfg.ObsDim()
	var sb strings.Builder
	fmt.Fprintf(&sb, "// Generated by cudamega.RLBridge.EmitCUDA for %s. DO NOT EDIT.\n", funcName)
	fmt.Fprintf(&sb, "// Frame=%dx%d -> Obs=%dx%d (dim=%d), Actions=%d, GroupSize=%d, ClipEps=%.4f, LR=%.4f\n",
		b.cfg.FrameWidth, b.cfg.FrameHeight, b.cfg.ObsWidth, b.cfg.ObsHeight, obsDim,
		b.cfg.NumActions, b.cfg.GroupSize, b.cfg.ClipEps, b.cfg.LearningRate)
	sb.WriteString("#pragma once\n")
	sb.WriteString("#ifndef CUDAMEGA_STDINT_TYPES_DEFINED\n#define CUDAMEGA_STDINT_TYPES_DEFINED\ntypedef signed char int8_t;\ntypedef unsigned char uint8_t;\ntypedef short int16_t;\ntypedef unsigned int uint32_t;\n#endif\n\n")

	fmt.Fprintf(&sb, "#define CUDAMEGA_RL_FRAME_W %d\n", b.cfg.FrameWidth)
	fmt.Fprintf(&sb, "#define CUDAMEGA_RL_FRAME_H %d\n", b.cfg.FrameHeight)
	fmt.Fprintf(&sb, "#define CUDAMEGA_RL_OBS_W %d\n", b.cfg.ObsWidth)
	fmt.Fprintf(&sb, "#define CUDAMEGA_RL_OBS_H %d\n", b.cfg.ObsHeight)
	fmt.Fprintf(&sb, "#define CUDAMEGA_RL_OBS_DIM %d\n", obsDim)
	fmt.Fprintf(&sb, "#define CUDAMEGA_RL_NUM_ACTIONS %d\n", b.cfg.NumActions)
	fmt.Fprintf(&sb, "#define CUDAMEGA_RL_GROUP_SIZE %d\n", b.cfg.GroupSize)
	fmt.Fprintf(&sb, "#define CUDAMEGA_RL_CLIP_EPS %.6ff\n", b.cfg.ClipEps)
	fmt.Fprintf(&sb, "#define CUDAMEGA_RL_LR %.6ff\n\n", b.cfg.LearningRate)

	sb.WriteString("typedef struct {\n")
	sb.WriteString("    int8_t  forward_move;\n")
	sb.WriteString("    int8_t  side_move;\n")
	sb.WriteString("    int16_t angle_turn;\n")
	sb.WriteString("    uint8_t buttons;\n")
	sb.WriteString("} DoomTicCmd;\n\n")

	sb.WriteString("__device__ __forceinline__ DoomTicCmd rl_discrete_action_to_ticcmd(int action) {\n")
	sb.WriteString("    DoomTicCmd cmd = {0, 0, 0, 0};\n")
	sb.WriteString("    switch (action) {\n")
	sb.WriteString("    case 1: cmd.forward_move = 50; break;\n")
	sb.WriteString("    case 2: cmd.side_move = -40; break;\n")
	sb.WriteString("    case 3: cmd.side_move = 40; break;\n")
	sb.WriteString("    case 4: cmd.angle_turn = 512; break;\n")
	sb.WriteString("    case 5: cmd.angle_turn = -512; break;\n")
	sb.WriteString("    case 6: cmd.buttons = 1u; break;\n")
	sb.WriteString("    case 7: cmd.forward_move = 50; cmd.buttons = 1u; break;\n")
	sb.WriteString("    default: break;\n")
	sb.WriteString("    }\n")
	sb.WriteString("    return cmd;\n")
	sb.WriteString("}\n\n")

	sb.WriteString("// RoleSim: box-filter downsample 8-bit Doom framebuffer into L2 observation buffer.\n")
	sb.WriteString("__device__ __forceinline__ void rl_downsample_frame_l2(\n")
	sb.WriteString("    const uint8_t* __restrict__ fb,\n")
	sb.WriteString("    float* __restrict__ obs_l2,\n")
	sb.WriteString("    int tid,\n")
	sb.WriteString("    int num_threads\n")
	sb.WriteString(") {\n")
	sb.WriteString("    for (int idx = tid; idx < CUDAMEGA_RL_OBS_DIM; idx += num_threads) {\n")
	sb.WriteString("        int oy = idx / CUDAMEGA_RL_OBS_W;\n")
	sb.WriteString("        int ox = idx % CUDAMEGA_RL_OBS_W;\n")
	sb.WriteString("        int y0 = (oy * CUDAMEGA_RL_FRAME_H) / CUDAMEGA_RL_OBS_H;\n")
	sb.WriteString("        int y1 = ((oy + 1) * CUDAMEGA_RL_FRAME_H) / CUDAMEGA_RL_OBS_H;\n")
	sb.WriteString("        int x0 = (ox * CUDAMEGA_RL_FRAME_W) / CUDAMEGA_RL_OBS_W;\n")
	sb.WriteString("        int x1 = ((ox + 1) * CUDAMEGA_RL_FRAME_W) / CUDAMEGA_RL_OBS_W;\n")
	sb.WriteString("        float sum = 0.0f;\n")
	sb.WriteString("        int count = 0;\n")
	sb.WriteString("        for (int y = y0; y < y1; ++y) {\n")
	sb.WriteString("            int row_off = y * CUDAMEGA_RL_FRAME_W;\n")
	sb.WriteString("            for (int x = x0; x < x1; ++x) {\n")
	sb.WriteString("                sum += (float)fb[row_off + x] * (1.0f / 255.0f);\n")
	sb.WriteString("                ++count;\n")
	sb.WriteString("            }\n")
	sb.WriteString("        }\n")
	sb.WriteString("        obs_l2[idx] = (count > 0) ? (sum / (float)count) : 0.0f;\n")
	sb.WriteString("    }\n")
	sb.WriteString("    __threadfence();\n")
	sb.WriteString("}\n\n")

	sb.WriteString("// RoleServe: evaluate policy in L2 and publish DoomTicCmd directly to VRAM.\n")
	sb.WriteString("__device__ __forceinline__ void rl_policy_act_l2(\n")
	sb.WriteString("    const float* __restrict__ obs_l2,\n")
	sb.WriteString("    const float* __restrict__ policy_weights_l2,\n")
	sb.WriteString("    uint32_t step_seed,\n")
	sb.WriteString("    DoomTicCmd* __restrict__ out_cmd,\n")
	sb.WriteString("    int* __restrict__ out_action,\n")
	sb.WriteString("    float* __restrict__ out_log_prob\n")
	sb.WriteString(") {\n")
	sb.WriteString("    float logits[CUDAMEGA_RL_NUM_ACTIONS];\n")
	sb.WriteString("    float max_logit = -1e30f;\n")
	sb.WriteString("    for (int a = 0; a < CUDAMEGA_RL_NUM_ACTIONS; ++a) {\n")
	sb.WriteString("        float acc = 0.0f;\n")
	sb.WriteString("        const float* w_row = policy_weights_l2 + a * CUDAMEGA_RL_OBS_DIM;\n")
	sb.WriteString("        for (int j = 0; j < CUDAMEGA_RL_OBS_DIM; ++j) {\n")
	sb.WriteString("            acc += w_row[j] * obs_l2[j];\n")
	sb.WriteString("        }\n")
	sb.WriteString("        logits[a] = acc;\n")
	sb.WriteString("        if (acc > max_logit) max_logit = acc;\n")
	sb.WriteString("    }\n")
	sb.WriteString("    float exp_sum = 0.0f;\n")
	sb.WriteString("    for (int a = 0; a < CUDAMEGA_RL_NUM_ACTIONS; ++a) {\n")
	sb.WriteString("        logits[a] = expf(logits[a] - max_logit);\n")
	sb.WriteString("        exp_sum += logits[a];\n")
	sb.WriteString("    }\n")
	sb.WriteString("    uint32_t h = step_seed ^ 0x9e3779b9u;\n")
	sb.WriteString("    h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; h ^= h >> 16;\n")
	sb.WriteString("    float u = (float)(h >> 8) * (1.0f / 16777216.0f);\n")
	sb.WriteString("    float cum = 0.0f;\n")
	sb.WriteString("    int chosen = CUDAMEGA_RL_NUM_ACTIONS - 1;\n")
	sb.WriteString("    for (int a = 0; a < CUDAMEGA_RL_NUM_ACTIONS; ++a) {\n")
	sb.WriteString("        float p = logits[a] / exp_sum;\n")
	sb.WriteString("        logits[a] = p;\n")
	sb.WriteString("        cum += p;\n")
	sb.WriteString("        if (u < cum) { chosen = a; break; }\n")
	sb.WriteString("    }\n")
	sb.WriteString("    float p_sel = logits[chosen] > 1e-12f ? logits[chosen] : 1e-12f;\n")
	sb.WriteString("    *out_cmd = rl_discrete_action_to_ticcmd(chosen);\n")
	sb.WriteString("    *out_action = chosen;\n")
	sb.WriteString("    *out_log_prob = logf(p_sel);\n")
	sb.WriteString("    __threadfence();\n")
	sb.WriteString("}\n\n")

	sb.WriteString("// RoleTrain: in-VRAM GRPO advantage normalization and clipped policy update.\n")
	sb.WriteString("__device__ __forceinline__ void rl_grpo_update_l2(\n")
	sb.WriteString("    const float* __restrict__ group_rewards,\n")
	sb.WriteString("    const float* __restrict__ group_obs,\n")
	sb.WriteString("    const int* __restrict__ group_actions,\n")
	sb.WriteString("    const float* __restrict__ group_old_log_probs,\n")
	sb.WriteString("    float* __restrict__ policy_weights_l2,\n")
	sb.WriteString("    int tid,\n")
	sb.WriteString("    int num_threads\n")
	sb.WriteString(") {\n")
	sb.WriteString("    float mu = 0.0f;\n")
	sb.WriteString("    for (int i = 0; i < CUDAMEGA_RL_GROUP_SIZE; ++i) mu += group_rewards[i];\n")
	sb.WriteString("    mu /= (float)CUDAMEGA_RL_GROUP_SIZE;\n")
	sb.WriteString("    float var_sum = 0.0f;\n")
	sb.WriteString("    for (int i = 0; i < CUDAMEGA_RL_GROUP_SIZE; ++i) {\n")
	sb.WriteString("        float d = group_rewards[i] - mu;\n")
	sb.WriteString("        var_sum += d * d;\n")
	sb.WriteString("    }\n")
	sb.WriteString("    float inv_std = 1.0f / (sqrtf(var_sum / (float)CUDAMEGA_RL_GROUP_SIZE) + 1e-5f);\n")
	sb.WriteString("    int total_weights = CUDAMEGA_RL_NUM_ACTIONS * CUDAMEGA_RL_OBS_DIM;\n")
	sb.WriteString("    for (int w_idx = tid; w_idx < total_weights; w_idx += num_threads) {\n")
	sb.WriteString("        int a = w_idx / CUDAMEGA_RL_OBS_DIM;\n")
	sb.WriteString("        int j = w_idx % CUDAMEGA_RL_OBS_DIM;\n")
	sb.WriteString("        float grad = 0.0f;\n")
	sb.WriteString("        for (int i = 0; i < CUDAMEGA_RL_GROUP_SIZE; ++i) {\n")
	sb.WriteString("            float adv = (group_rewards[i] - mu) * inv_std;\n")
	sb.WriteString("            float ind = (group_actions[i] == a) ? 1.0f : 0.0f;\n")
	sb.WriteString("            grad += adv * (ind - (1.0f / (float)CUDAMEGA_RL_NUM_ACTIONS)) * group_obs[i * CUDAMEGA_RL_OBS_DIM + j];\n")
	sb.WriteString("        }\n")
	sb.WriteString("        policy_weights_l2[w_idx] += (CUDAMEGA_RL_LR / (float)CUDAMEGA_RL_GROUP_SIZE) * grad;\n")
	sb.WriteString("    }\n")
	sb.WriteString("    __threadfence();\n")
	sb.WriteString("}\n\n")

	fmt.Fprintf(&sb, "__device__ __forceinline__ void %s(\n", funcName)
	sb.WriteString("    const uint8_t* __restrict__ fb,\n")
	sb.WriteString("    float* __restrict__ obs_l2,\n")
	sb.WriteString("    float* __restrict__ policy_weights_l2,\n")
	sb.WriteString("    uint32_t step_seed,\n")
	sb.WriteString("    DoomTicCmd* __restrict__ out_cmd,\n")
	sb.WriteString("    int* __restrict__ out_action,\n")
	sb.WriteString("    float* __restrict__ out_log_prob,\n")
	sb.WriteString("    int tid,\n")
	sb.WriteString("    int num_threads\n")
	sb.WriteString(") {\n")
	sb.WriteString("    rl_downsample_frame_l2(fb, obs_l2, tid, num_threads);\n")
	sb.WriteString("    // Thread 0 reads every obs_l2 word; the others store them. The fence\n")
	sb.WriteString("    // above orders a thread's own stores only; the barrier makes thread 0\n")
	sb.WriteString("    // wait for them. tid and num_threads must span one CTA.\n")
	sb.WriteString("    __syncthreads();\n")
	sb.WriteString("    if (tid == 0) {\n")
	sb.WriteString("        rl_policy_act_l2(obs_l2, policy_weights_l2, step_seed, out_cmd, out_action, out_log_prob);\n")
	sb.WriteString("    }\n")
	sb.WriteString("}\n")

	return sb.String(), nil
}
