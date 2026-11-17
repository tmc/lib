package main

import (
	_ "embed"
	"errors"
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/host/shape/rope"
)

//go:embed arch_ops.cu
var archOpsCUSource string

// ArchOpsCUSource returns the embedded CUDA C++ source for arch_ops.cu.
func ArchOpsCUSource() string {
	return archOpsCUSource
}

// ArchOpsKernelNames returns the exported CUDA C++ kernel entrypoints in arch_ops.cu.
func ArchOpsKernelNames() []string {
	return []string{
		"mk_qk_rmsnorm_rope_var",
		"mk_moe_route_universal",
		"mk_attn_gated_output_bf16",
		"mk_mla_kv_decompress_rope",
	}
}

// ArchFaultCode identifies sticky device/host fault codes for architectural primitives.
type ArchFaultCode int

const (
	ArchFaultNone       ArchFaultCode = 0
	ArchFaultNaNInf     ArchFaultCode = 1
	ArchFaultInvalidArg ArchFaultCode = 2
	ArchFaultRange      ArchFaultCode = 3
)

// RoPEMode identifies the structural rotary position embedding schedule.
type RoPEMode string

const (
	RoPEStandard        RoPEMode = "standard"
	RoPEPartial         RoPEMode = "partial"
	RoPEPiecewiseSmooth RoPEMode = "piecewise_smooth"
	RoPEYaRN            RoPEMode = "yarn"
	RoPENone            RoPEMode = "none"
)

// RouterMode identifies the structural Mixture-of-Experts routing algorithm.
type RouterMode string

const (
	RouterSoftmaxTopK      RouterMode = "softmax_topk"
	RouterSigmoidBiasTopK  RouterMode = "sigmoid_bias_topk"
	RouterGroupLimitedTopK RouterMode = "group_limited_topk"
)

// AttnMode identifies the structural attention block formulation.
type AttnMode string

const (
	AttnGQAStandard        AttnMode = "gqa_standard"
	AttnGQAGatedQKNorm     AttnMode = "gqa_gated_qk_norm"
	AttnLatentCompressedKV AttnMode = "latent_compressed_kv"
)

// RoPEConfig parameterizes full, partial, piecewise-smooth, YaRN, or NoPE rotary schedules
// along with optional fused per-head QK-RMSNorm.
type RoPEConfig struct {
	Mode           RoPEMode `json:"mode"`
	HeadDim        int      `json:"head_dim"`
	RotaryDim      int      `json:"rotary_dim"`
	Theta          float64  `json:"theta"`
	ScaleFactor    float64  `json:"scale_factor"`
	OrigMaxPos     int      `json:"orig_max_pos"`
	LowFreqFactor  float64  `json:"low_freq_factor"`
	HighFreqFactor float64  `json:"high_freq_factor"`
	BetaFast       float64  `json:"beta_fast"`
	BetaSlow       float64  `json:"beta_slow"`
	MScaleAllDim   float64  `json:"mscale_all_dim"`
	ApplyQKNorm    bool     `json:"apply_qk_norm"`
	RMSEps         float32  `json:"rms_eps"`
}

// Validate checks structural invariants on RoPEConfig.
func (c RoPEConfig) Validate() error {
	if c.HeadDim <= 0 {
		return fmt.Errorf("rope config: HeadDim (%d) must be > 0", c.HeadDim)
	}
	switch c.Mode {
	case RoPENone:
		return nil
	case RoPEStandard, RoPEPartial, RoPEPiecewiseSmooth, RoPEYaRN:
	default:
		return fmt.Errorf("rope config: unsupported mode %q", c.Mode)
	}
	rotDim := c.EffectiveRotaryDim()
	if rotDim <= 0 || rotDim > c.HeadDim || rotDim%2 != 0 {
		return fmt.Errorf("rope config: invalid rotary_dim %d for head_dim %d", rotDim, c.HeadDim)
	}
	if c.Mode == RoPEPartial && rotDim >= c.HeadDim {
		return fmt.Errorf("rope config: RoPEPartial requires rotary_dim (%d) < head_dim (%d)", rotDim, c.HeadDim)
	}
	if c.Theta <= 0 {
		return fmt.Errorf("rope config: Theta (%g) must be > 0", c.Theta)
	}
	if (c.Mode == RoPEPiecewiseSmooth || c.Mode == RoPEYaRN) && c.ScaleFactor <= 0 {
		return fmt.Errorf("rope config: ScaleFactor (%g) must be > 0 for mode %q", c.ScaleFactor, c.Mode)
	}
	return nil
}

// EffectiveRotaryDim returns the active even rotary dimension in [0, HeadDim].
func (c RoPEConfig) EffectiveRotaryDim() int {
	if c.Mode == RoPENone {
		return 0
	}
	if c.RotaryDim > 0 {
		return c.RotaryDim
	}
	return c.HeadDim
}

// BuildRoPEInvFreqTable computes the precomputed inverse-frequency table
// `invFreq[rotary_dim/2]` and the attention magnitude factor `mscale` consumed
// by `mk_qk_rmsnorm_rope_var`.
func BuildRoPEInvFreqTable(cfg RoPEConfig) (invFreq []float32, mscale float32, err error) {
	if err := cfg.Validate(); err != nil {
		return nil, 0, err
	}
	if cfg.Mode == RoPENone {
		return nil, 1.0, nil
	}

	rotDim := cfg.EffectiveRotaryDim()
	half := rotDim / 2
	if cfg.Mode == RoPEPiecewiseSmooth {
		return piecewiseSmoothInvFreq(cfg, rotDim)
	}
	mscale = 1.0

	invFreq = make([]float32, half)
	for i := 0; i < half; i++ {
		exp := float64(2*i) / float64(rotDim)
		baseInv := 1.0 / math.Pow(cfg.Theta, exp)

		switch cfg.Mode {
		case RoPEStandard, RoPEPartial:
			invFreq[i] = float32(baseInv)

		case RoPEYaRN:
			origMax := cfg.OrigMaxPos
			if origMax <= 0 {
				origMax = 4096
			}
			betaFast := cfg.BetaFast
			if betaFast <= 0 {
				betaFast = 32.0
			}
			betaSlow := cfg.BetaSlow
			if betaSlow <= 0 {
				betaSlow = 1.0
			}
			scale := cfg.ScaleFactor

			// Compute rotational dimension boundaries for NTK-by-parts ramp.
			lowDim := yarnFindCorrectionDim(betaFast, rotDim, cfg.Theta, origMax)
			highDim := yarnFindCorrectionDim(betaSlow, rotDim, cfg.Theta, origMax)
			if lowDim == highDim {
				highDim += 0.001
			}
			ramp := (float64(i) - lowDim) / (highDim - lowDim)
			if ramp < 0 {
				ramp = 0
			} else if ramp > 1 {
				ramp = 1
			}
			// ramp == 0 -> extrapolate (keep baseInv); ramp == 1 -> interpolate (baseInv / scale).
			extrapolationFactor := 1.0 - ramp
			invFreq[i] = float32((baseInv/scale)*(1.0-extrapolationFactor) + baseInv*extrapolationFactor)
		}
	}

	if cfg.Mode == RoPEYaRN && cfg.ScaleFactor > 1.0 {
		mscaleCoeff := cfg.MScaleAllDim
		if mscaleCoeff <= 0 {
			mscaleCoeff = 1.0
		}
		mscale = float32(0.1*mscaleCoeff*math.Log(cfg.ScaleFactor) + 1.0)
	}

	return invFreq, mscale, nil
}

// piecewiseSmoothInvFreq is the RoPEPiecewiseSmooth table: [rope.Smooth]
// scaling, with OrigMaxPos 8192, LowFreqFactor 1 and
// HighFreqFactor 4 when they are unset or out of range.
func piecewiseSmoothInvFreq(cfg RoPEConfig, rotDim int) ([]float32, float32, error) {
	s := rope.Smooth{Factor: cfg.ScaleFactor, LowFreqFactor: cfg.LowFreqFactor, HighFreqFactor: cfg.HighFreqFactor, OriginalMaxPositionEmbeddings: cfg.OrigMaxPos}
	if s.OriginalMaxPositionEmbeddings <= 0 {
		s.OriginalMaxPositionEmbeddings = 8192
	}
	if s.LowFreqFactor <= 0 {
		s.LowFreqFactor = 1.0
	}
	if s.HighFreqFactor <= s.LowFreqFactor {
		s.HighFreqFactor = 4.0
	}
	if err := s.Validate(); err != nil {
		return nil, 0, fmt.Errorf("rope config: %w", err)
	}
	inv, err := rope.InvFreq(cfg.Theta, rotDim)
	if err != nil {
		return nil, 0, fmt.Errorf("rope config: %w", err)
	}
	s.Scale(inv)
	return inv, 1.0, nil
}

func yarnFindCorrectionDim(numRotations float64, dim int, base float64, maxPositionEmbeddings int) float64 {
	return (float64(dim) * math.Log(float64(maxPositionEmbeddings)/(numRotations*2.0*math.Pi))) / (2.0 * math.Log(base))
}

// ApplyQKRMSNormAndRoPEHost is the host reference for `mk_qk_rmsnorm_rope_var`.
// It mutates `q` (`[numTokens, numQHeads, headDim]`) and `k` (`[numTokens, numKVHeads, headDim]`)
// in place, applying optional per-head RMSNorm followed by the configured RoPE schedule
// over `[0, rotaryDim)` while leaving `[rotaryDim, headDim)` untouched.
func ApplyQKRMSNormAndRoPEHost(
	q, k []float32,
	qNormWeight, kNormWeight []float32,
	positions []int,
	numTokens, numQHeads, numKVHeads int,
	cfg RoPEConfig,
) (ArchFaultCode, error) {
	if err := cfg.Validate(); err != nil {
		return ArchFaultInvalidArg, err
	}
	if numTokens <= 0 || numQHeads <= 0 || numKVHeads <= 0 {
		return ArchFaultInvalidArg, fmt.Errorf("qk rope: invalid dimensions tokens=%d qHeads=%d kvHeads=%d", numTokens, numQHeads, numKVHeads)
	}
	headDim := cfg.HeadDim
	if len(q) != numTokens*numQHeads*headDim {
		return ArchFaultInvalidArg, fmt.Errorf("qk rope: len(q)=%d, want %d", len(q), numTokens*numQHeads*headDim)
	}
	if len(k) != numTokens*numKVHeads*headDim {
		return ArchFaultInvalidArg, fmt.Errorf("qk rope: len(k)=%d, want %d", len(k), numTokens*numKVHeads*headDim)
	}
	if len(positions) != 0 && len(positions) != numTokens {
		return ArchFaultInvalidArg, fmt.Errorf("qk rope: len(positions)=%d, want 0 or %d", len(positions), numTokens)
	}
	if cfg.ApplyQKNorm {
		if len(qNormWeight) != 0 && len(qNormWeight) != headDim {
			return ArchFaultInvalidArg, fmt.Errorf("qk rope: len(qNormWeight)=%d, want %d", len(qNormWeight), headDim)
		}
		if len(kNormWeight) != 0 && len(kNormWeight) != headDim {
			return ArchFaultInvalidArg, fmt.Errorf("qk rope: len(kNormWeight)=%d, want %d", len(kNormWeight), headDim)
		}
	}

	invFreq, mscale, err := BuildRoPEInvFreqTable(cfg)
	if err != nil {
		return ArchFaultInvalidArg, err
	}
	rotDim := cfg.EffectiveRotaryDim()
	eps := cfg.RMSEps
	if eps <= 0 {
		eps = 1e-6
	}

	processHeads := func(buf []float32, numHeads int, normWeight []float32) ArchFaultCode {
		for t := 0; t < numTokens; t++ {
			pos := t
			if len(positions) == numTokens {
				pos = positions[t]
			}
			posF := float64(pos)
			for h := 0; h < numHeads; h++ {
				headSlice := buf[(t*numHeads+h)*headDim : (t*numHeads+h+1)*headDim]
				if cfg.ApplyQKNorm {
					var sumSq float64
					for d := 0; d < headDim; d++ {
						v := float64(headSlice[d])
						if math.IsNaN(v) || math.IsInf(v, 0) {
							return ArchFaultNaNInf
						}
						sumSq += v * v
					}
					invRMS := float32(1.0 / math.Sqrt(sumSq/float64(headDim)+float64(eps)))
					for d := 0; d < headDim; d++ {
						w := float32(1.0)
						if len(normWeight) == headDim {
							w = normWeight[d]
						}
						headSlice[d] = headSlice[d] * invRMS * w
					}
				}
				if rotDim == 0 || len(invFreq) == 0 {
					continue
				}
				half := rotDim / 2
				for p := 0; p < half; p++ {
					x0 := headSlice[2*p]
					x1 := headSlice[2*p+1]
					if math.IsNaN(float64(x0)) || math.IsInf(float64(x0), 0) ||
						math.IsNaN(float64(x1)) || math.IsInf(float64(x1), 0) {
						return ArchFaultNaNInf
					}
					angle := posF * float64(invFreq[p])
					sinV, cosV := math.Sincos(angle)
					c := float32(cosV) * mscale
					s := float32(sinV) * mscale
					headSlice[2*p] = x0*c - x1*s
					headSlice[2*p+1] = x0*s + x1*c
				}
			}
		}
		return ArchFaultNone
	}

	if fault := processHeads(q, numQHeads, qNormWeight); fault != ArchFaultNone {
		return fault, fmt.Errorf("qk rope: fault %d on Q tensor", fault)
	}
	if fault := processHeads(k, numKVHeads, kNormWeight); fault != ArchFaultNone {
		return fault, fmt.Errorf("qk rope: fault %d on K tensor", fault)
	}
	return ArchFaultNone, nil
}

// RouterConfig parameterizes the unified MoE router (`mk_moe_route_universal`).
type RouterConfig struct {
	Mode       RouterMode `json:"mode"`
	NumExperts int        `json:"num_experts"`
	TopK       int        `json:"top_k"`
	Score      ScoreKind  `json:"score"`
	NumGroups  int        `json:"num_groups"`
	TopKGroup  int        `json:"topk_group"`
	RouteNorm  bool       `json:"route_norm"`
	RouteScale float32    `json:"route_scale"`
	ExpertBias []float32  `json:"expert_bias,omitempty"`
}

// Validate checks structural invariants on RouterConfig.
func (c RouterConfig) Validate() error {
	if c.NumExperts <= 0 || c.NumExperts > 256 {
		return fmt.Errorf("router config: NumExperts (%d) must be in [1, 256]", c.NumExperts)
	}
	if c.TopK <= 0 || c.TopK > c.NumExperts {
		return fmt.Errorf("router config: TopK (%d) must be in [1, %d]", c.TopK, c.NumExperts)
	}
	if c.Score != ScoreSoftmax && c.Score != ScoreSigmoid {
		return fmt.Errorf("router config: unsupported Score %q", c.Score)
	}
	numGroups := c.EffectiveNumGroups()
	topKGroup := c.EffectiveTopKGroup()
	if numGroups <= 0 || numGroups > 64 || c.NumExperts%numGroups != 0 {
		return fmt.Errorf("router config: NumExperts (%d) must be divisible by NumGroups (%d)", c.NumExperts, numGroups)
	}
	if topKGroup <= 0 || topKGroup > numGroups {
		return fmt.Errorf("router config: TopKGroup (%d) must be in [1, %d]", topKGroup, numGroups)
	}
	if len(c.ExpertBias) != 0 && len(c.ExpertBias) != c.NumExperts {
		return fmt.Errorf("router config: len(ExpertBias)=%d, want 0 or %d", len(c.ExpertBias), c.NumExperts)
	}
	return nil
}

// EffectiveNumGroups returns the number of expert groups (>= 1).
func (c RouterConfig) EffectiveNumGroups() int {
	if c.NumGroups <= 0 {
		return 1
	}
	return c.NumGroups
}

// EffectiveTopKGroup returns the number of active groups selected per token.
func (c RouterConfig) EffectiveTopKGroup() int {
	if c.TopKGroup <= 0 {
		return c.EffectiveNumGroups()
	}
	return c.TopKGroup
}

// EffectiveRouteScale returns the multiplicative routing weight scale (default 1.0 when 0).
func (c RouterConfig) EffectiveRouteScale() float32 {
	if c.RouteScale == 0 {
		return 1.0
	}
	return c.RouteScale
}

// RouteTokensUniversalHost is the bit-exact host reference for `mk_moe_route_universal`.
//
// Key architectural semantics:
//  1. Unbiased scores are computed via Softmax or Sigmoid over `logits`.
//  2. Selection scores are `unbiased[e] + expert_bias[e]` (when `ExpertBias` is non-empty).
//  3. When `NumGroups > 1` and `TopKGroup < NumGroups`, experts are partitioned into `G`
//     contiguous groups of `E/G` experts; each group is scored by the sum of its top-2
//     selection scores, and experts outside the top `TopKGroup` groups are masked out.
//  4. Top-K experts are chosen by highest masked selection score, while their output
//     weights are gathered from the UNBIASED scores, optionally normalized by their sum
//     (`RouteNorm`), and multiplied by `RouteScale`.
func RouteTokensUniversalHost(
	logits []float32,
	numTokens int,
	cfg RouterConfig,
) (topIndices []int32, topWeights []float32, fault ArchFaultCode, err error) {
	if err := cfg.Validate(); err != nil {
		return nil, nil, ArchFaultInvalidArg, err
	}
	if numTokens <= 0 {
		return nil, nil, ArchFaultInvalidArg, errors.New("router: numTokens must be > 0")
	}
	E := cfg.NumExperts
	K := cfg.TopK
	if len(logits) != numTokens*E {
		return nil, nil, ArchFaultInvalidArg, fmt.Errorf("router: len(logits)=%d, want %d", len(logits), numTokens*E)
	}
	for _, b := range cfg.ExpertBias {
		if math.IsNaN(float64(b)) || math.IsInf(float64(b), 0) {
			return nil, nil, ArchFaultNaNInf, errors.New("router: non-finite expert_bias")
		}
	}

	G := cfg.EffectiveNumGroups()
	topG := cfg.EffectiveTopKGroup()
	expertsPerGroup := E / G
	scale := cfg.EffectiveRouteScale()

	topIndices = make([]int32, numTokens*K)
	topWeights = make([]float32, numTokens*K)

	unbiased := make([]float32, E)
	sel := make([]float32, E)
	groupScore := make([]float32, G)
	groupActive := make([]bool, G)

	for t := 0; t < numTokens; t++ {
		row := logits[t*E : (t+1)*E]
		maxLogit := float32(-math.MaxFloat32)
		for e := 0; e < E; e++ {
			v := row[e]
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return nil, nil, ArchFaultNaNInf, fmt.Errorf("router: non-finite logit at token %d expert %d", t, e)
			}
			if v > maxLogit {
				maxLogit = v
			}
		}

		if cfg.Score == ScoreSoftmax {
			var sum float64
			for e := 0; e < E; e++ {
				p := float32(math.Exp(float64(row[e] - maxLogit)))
				unbiased[e] = p
				sum += float64(p)
			}
			invSum := float32(1.0 / sum)
			for e := 0; e < E; e++ {
				p := unbiased[e] * invSum
				unbiased[e] = p
				var b float32
				if len(cfg.ExpertBias) == E {
					b = cfg.ExpertBias[e]
				}
				sel[e] = p + b
			}
		} else {
			for e := 0; e < E; e++ {
				p := float32(1.0 / (1.0 + math.Exp(-float64(row[e]))))
				unbiased[e] = p
				var b float32
				if len(cfg.ExpertBias) == E {
					b = cfg.ExpertBias[e]
				}
				sel[e] = p + b
			}
		}

		if G > 1 && topG < G {
			for g := 0; g < G; g++ {
				groupActive[g] = false
				base := g * expertsPerGroup
				top1 := float32(-math.MaxFloat32)
				top2 := float32(-math.MaxFloat32)
				for i := 0; i < expertsPerGroup; i++ {
					v := sel[base+i]
					if v > top1 {
						top2 = top1
						top1 = v
					} else if v > top2 {
						top2 = v
					}
				}
				if expertsPerGroup >= 2 {
					groupScore[g] = top1 + top2
				} else {
					groupScore[g] = top1
				}
			}
			for pick := 0; pick < topG; pick++ {
				bestG := -1
				bestVal := float32(-math.MaxFloat32)
				for g := 0; g < G; g++ {
					if !groupActive[g] && groupScore[g] > bestVal {
						bestVal = groupScore[g]
						bestG = g
					}
				}
				if bestG >= 0 {
					groupActive[bestG] = true
				}
			}
			for g := 0; g < G; g++ {
				if !groupActive[g] {
					base := g * expertsPerGroup
					for i := 0; i < expertsPerGroup; i++ {
						sel[base+i] = -math.MaxFloat32
					}
				}
			}
		}

		outIdx := topIndices[t*K : (t+1)*K]
		outW := topWeights[t*K : (t+1)*K]
		var weightSum float32
		for k := 0; k < K; k++ {
			bestE := -1
			bestSel := float32(-math.MaxFloat32)
			for e := 0; e < E; e++ {
				if sel[e] > bestSel {
					bestSel = sel[e]
					bestE = e
				}
			}
			if bestE < 0 || bestE >= E {
				return nil, nil, ArchFaultRange, fmt.Errorf("router: failed to select expert %d for token %d", k, t)
			}
			outIdx[k] = int32(bestE)
			w := unbiased[bestE]
			outW[k] = w
			weightSum += w
			sel[bestE] = -math.MaxFloat32
		}

		normFactor := float32(1.0)
		if cfg.RouteNorm && weightSum > 0 {
			normFactor = 1.0 / weightSum
		}
		finalScale := normFactor * scale
		for k := 0; k < K; k++ {
			outW[k] *= finalScale
		}
	}

	return topIndices, topWeights, ArchFaultNone, nil
}

// ApplyGatedAttentionHost is the host reference for `mk_attn_gated_output_bf16`.
// It computes `out[i] = attnOut[i] * sigmoid(gate[i])` prior to `o_proj`.
func ApplyGatedAttentionHost(attnOut, gate []float32) ([]float32, ArchFaultCode, error) {
	if len(attnOut) == 0 || len(attnOut) != len(gate) {
		return nil, ArchFaultInvalidArg, fmt.Errorf("gated attention: mismatched or empty slices (%d vs %d)", len(attnOut), len(gate))
	}
	out := make([]float32, len(attnOut))
	for i := range attnOut {
		a := float64(attnOut[i])
		g := float64(gate[i])
		if math.IsNaN(a) || math.IsInf(a, 0) || math.IsNaN(g) || math.IsInf(g, 0) {
			return nil, ArchFaultNaNInf, fmt.Errorf("gated attention: non-finite input at index %d", i)
		}
		sig := 1.0 / (1.0 + math.Exp(-g))
		out[i] = float32(a * sig)
	}
	return out, ArchFaultNone, nil
}

// MLAConfig describes a Multi-Head Latent Attention (MLA) low-rank KV compression
// and decoupled-RoPE architecture (`AttnLatentCompressedKV`).
type MLAConfig struct {
	NumHeads      int        `json:"num_heads"`
	NumKVHeadsGQA int        `json:"num_kv_heads_gqa"` // Reference standard GQA KV heads for footprint comparison
	KVLoRARank    int        `json:"kv_lora_rank"`
	QKNopeHeadDim int        `json:"qk_nope_head_dim"`
	QKRoPEHeadDim int        `json:"qk_rope_head_dim"`
	VHeadDim      int        `json:"v_head_dim"`
	RMSEps        float32    `json:"rms_eps"`
	RoPE          RoPEConfig `json:"rope"`
}

// Validate checks structural invariants on MLAConfig.
func (c MLAConfig) Validate() error {
	if c.NumHeads <= 0 {
		return fmt.Errorf("mla config: NumHeads (%d) must be > 0", c.NumHeads)
	}
	if c.KVLoRARank <= 0 {
		return fmt.Errorf("mla config: KVLoRARank (%d) must be > 0", c.KVLoRARank)
	}
	if c.QKNopeHeadDim <= 0 || c.QKRoPEHeadDim <= 0 || c.QKRoPEHeadDim%2 != 0 || c.VHeadDim <= 0 {
		return fmt.Errorf("mla config: invalid head dims nope=%d rope=%d v=%d", c.QKNopeHeadDim, c.QKRoPEHeadDim, c.VHeadDim)
	}
	return nil
}

// KVCacheFootprintComparison summarizes the per-token and total KV cache memory footprint
// of Multi-Head Latent Attention (`c_kv[kv_lora_rank] + k_pe[qk_rope_head_dim]`) compared
// against standard GQA/MHA (`2 * num_kv_heads * head_dim`).
type KVCacheFootprintComparison struct {
	StandardKVBytesPerToken int64   `json:"standard_kv_bytes_per_token"`
	LatentKVBytesPerToken   int64   `json:"latent_kv_bytes_per_token"`
	StandardTotalBytes      int64   `json:"standard_total_bytes"`
	LatentTotalBytes        int64   `json:"latent_total_bytes"`
	CompressionRatio        float64 `json:"compression_ratio"`
	ReductionFraction       float64 `json:"reduction_fraction"`
}

// CompareKVCacheFootprint computes the KV-cache memory savings of caching compressed
// latent KV (`kv_lora_rank + qk_rope_head_dim` elements per layer per token) versus
// standard uncompressed K+V (`numKVHeads * ((qk_nope_head_dim + qk_rope_head_dim) + v_head_dim)`).
func (c MLAConfig) CompareKVCacheFootprint(numLayers, seqLen int, bytesPerElem int64) (KVCacheFootprintComparison, error) {
	if err := c.Validate(); err != nil {
		return KVCacheFootprintComparison{}, err
	}
	if numLayers <= 0 || seqLen <= 0 || bytesPerElem <= 0 {
		return KVCacheFootprintComparison{}, fmt.Errorf("mla footprint: invalid layers=%d seqLen=%d bytesPerElem=%d", numLayers, seqLen, bytesPerElem)
	}
	gqaKVHeads := c.NumKVHeadsGQA
	if gqaKVHeads <= 0 {
		gqaKVHeads = c.NumHeads
	}
	kHeadDim := c.QKNopeHeadDim + c.QKRoPEHeadDim
	stdElemsPerToken := int64(gqaKVHeads) * int64(kHeadDim+c.VHeadDim)
	latentElemsPerToken := int64(c.KVLoRARank + c.QKRoPEHeadDim)

	stdBytesPerTok := stdElemsPerToken * bytesPerElem
	latBytesPerTok := latentElemsPerToken * bytesPerElem
	scale := int64(numLayers) * int64(seqLen)

	stdTotal := stdBytesPerTok * scale
	latTotal := latBytesPerTok * scale
	ratio := float64(stdTotal) / float64(latTotal)
	reduction := 1.0 - (float64(latTotal) / float64(stdTotal))

	return KVCacheFootprintComparison{
		StandardKVBytesPerToken: stdBytesPerTok,
		LatentKVBytesPerToken:   latBytesPerTok,
		StandardTotalBytes:      stdTotal,
		LatentTotalBytes:        latTotal,
		CompressionRatio:        ratio,
		ReductionFraction:       reduction,
	}, nil
}

// ProjectLatentKVHost is the host reference for `mk_mla_kv_decompress_rope`.
// Given compressed latent KV `cKV` (`[numTokens, KVLoRARank]`), shared decoupled RoPE key
// `kPE` (`[numTokens, QKRoPEHeadDim]`), optional RMSNorm weight `kvNormWeight` (`[KVLoRARank]`),
// and up-projection matrix `wUKV` (`[NumHeads, QKNopeHeadDim + VHeadDim, KVLoRARank]`),
// it returns per-head `kOut` (`[numTokens, NumHeads, QKNopeHeadDim + QKRoPEHeadDim]`)
// and `vOut` (`[numTokens, NumHeads, VHeadDim]`).
func ProjectLatentKVHost(
	cKV, kPE, kvNormWeight, wUKV []float32,
	positions []int,
	numTokens int,
	cfg MLAConfig,
) (kOut, vOut []float32, fault ArchFaultCode, err error) {
	if err := cfg.Validate(); err != nil {
		return nil, nil, ArchFaultInvalidArg, err
	}
	if numTokens <= 0 {
		return nil, nil, ArchFaultInvalidArg, errors.New("mla project: numTokens must be > 0")
	}
	if len(cKV) != numTokens*cfg.KVLoRARank {
		return nil, nil, ArchFaultInvalidArg, fmt.Errorf("mla project: len(cKV)=%d, want %d", len(cKV), numTokens*cfg.KVLoRARank)
	}
	if len(kPE) != numTokens*cfg.QKRoPEHeadDim {
		return nil, nil, ArchFaultInvalidArg, fmt.Errorf("mla project: len(kPE)=%d, want %d", len(kPE), numTokens*cfg.QKRoPEHeadDim)
	}
	if len(kvNormWeight) != 0 && len(kvNormWeight) != cfg.KVLoRARank {
		return nil, nil, ArchFaultInvalidArg, fmt.Errorf("mla project: len(kvNormWeight)=%d, want 0 or %d", len(kvNormWeight), cfg.KVLoRARank)
	}
	headProjRows := cfg.QKNopeHeadDim + cfg.VHeadDim
	wantW := cfg.NumHeads * headProjRows * cfg.KVLoRARank
	if len(wUKV) != wantW {
		return nil, nil, ArchFaultInvalidArg, fmt.Errorf("mla project: len(wUKV)=%d, want %d", len(wUKV), wantW)
	}
	if len(positions) != 0 && len(positions) != numTokens {
		return nil, nil, ArchFaultInvalidArg, fmt.Errorf("mla project: len(positions)=%d, want 0 or %d", len(positions), numTokens)
	}

	ropeCfg := cfg.RoPE
	if ropeCfg.Mode == "" {
		ropeCfg.Mode = RoPEStandard
	}
	ropeCfg.HeadDim = cfg.QKRoPEHeadDim
	ropeCfg.RotaryDim = cfg.QKRoPEHeadDim
	if ropeCfg.Theta <= 0 {
		ropeCfg.Theta = 10000.0
	}
	invFreq, mscale, err := BuildRoPEInvFreqTable(ropeCfg)
	if err != nil {
		return nil, nil, ArchFaultInvalidArg, err
	}

	eps := cfg.RMSEps
	if eps <= 0 {
		eps = 1e-6
	}

	fullKDim := cfg.QKNopeHeadDim + cfg.QKRoPEHeadDim
	kOut = make([]float32, numTokens*cfg.NumHeads*fullKDim)
	vOut = make([]float32, numTokens*cfg.NumHeads*cfg.VHeadDim)
	normedCKV := make([]float32, cfg.KVLoRARank)
	rotKPE := make([]float32, cfg.QKRoPEHeadDim)

	for t := 0; t < numTokens; t++ {
		tokCKV := cKV[t*cfg.KVLoRARank : (t+1)*cfg.KVLoRARank]
		tokKPE := kPE[t*cfg.QKRoPEHeadDim : (t+1)*cfg.QKRoPEHeadDim]

		var sumSq float64
		for r := 0; r < cfg.KVLoRARank; r++ {
			v := float64(tokCKV[r])
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return nil, nil, ArchFaultNaNInf, fmt.Errorf("mla project: non-finite cKV at token %d", t)
			}
			sumSq += v * v
		}
		invRMS := float32(1.0 / math.Sqrt(sumSq/float64(cfg.KVLoRARank)+float64(eps)))
		for r := 0; r < cfg.KVLoRARank; r++ {
			w := float32(1.0)
			if len(kvNormWeight) == cfg.KVLoRARank {
				w = kvNormWeight[r]
			}
			normedCKV[r] = tokCKV[r] * invRMS * w
		}

		pos := t
		if len(positions) == numTokens {
			pos = positions[t]
		}
		posF := float64(pos)
		half := cfg.QKRoPEHeadDim / 2
		for p := 0; p < half; p++ {
			x0 := tokKPE[2*p]
			x1 := tokKPE[2*p+1]
			if math.IsNaN(float64(x0)) || math.IsInf(float64(x0), 0) ||
				math.IsNaN(float64(x1)) || math.IsInf(float64(x1), 0) {
				return nil, nil, ArchFaultNaNInf, fmt.Errorf("mla project: non-finite kPE at token %d", t)
			}
			var angle float64
			if len(invFreq) > p {
				angle = posF * float64(invFreq[p])
			}
			sinV, cosV := math.Sincos(angle)
			c := float32(cosV) * mscale
			s := float32(sinV) * mscale
			rotKPE[2*p] = x0*c - x1*s
			rotKPE[2*p+1] = x0*s + x1*c
		}

		for h := 0; h < cfg.NumHeads; h++ {
			headW := wUKV[h*headProjRows*cfg.KVLoRARank : (h+1)*headProjRows*cfg.KVLoRARank]
			headK := kOut[(t*cfg.NumHeads+h)*fullKDim : (t*cfg.NumHeads+h+1)*fullKDim]
			headV := vOut[(t*cfg.NumHeads+h)*cfg.VHeadDim : (t*cfg.NumHeads+h+1)*cfg.VHeadDim]

			for row := 0; row < headProjRows; row++ {
				wRow := headW[row*cfg.KVLoRARank : (row+1)*cfg.KVLoRARank]
				var acc float32
				for r := 0; r < cfg.KVLoRARank; r++ {
					acc += wRow[r] * normedCKV[r]
				}
				if row < cfg.QKNopeHeadDim {
					headK[row] = acc
				} else {
					headV[row-cfg.QKNopeHeadDim] = acc
				}
			}
			copy(headK[cfg.QKNopeHeadDim:fullKDim], rotKPE)
		}
	}

	return kOut, vOut, ArchFaultNone, nil
}
