package dfly

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math"
)

func decode(data []byte, dst any) error {
	d := json.NewDecoder(bytes.NewReader(data))
	d.DisallowUnknownFields()
	if err := d.Decode(dst); err != nil {
		return err
	}
	if err := d.Decode(new(json.RawMessage)); err != io.EOF {
		return fmt.Errorf("expected one JSON object")
	}
	return nil
}

// ParseConfig reads one strict training or exported DeepSeek V4.1 config.
func ParseConfig(data []byte) (Config, error) {
	var probe struct {
		DFly json.RawMessage `json:"dfly_config"`
	}
	if err := json.Unmarshal(data, &probe); err != nil {
		return Config{}, fmt.Errorf("dfly: read config: %w", err)
	}
	c := Config{BlockSize: 6, BetaFast: 32, BetaSlow: 1, AttentiveCorrectionSourceLayer: -1, AttentiveCorrectionBlockMode: "shared", AttentiveCorrectionBlockKVIn: "hidden_embed"}
	if probe.DFly != nil {
		var x exportConfig
		if err := decode(data, &x); err != nil {
			return Config{}, fmt.Errorf("dfly: read export config: %w", err)
		}
		t, d := x.TextConfig, x.DflyConfig
		if x.ModelType != "deepseek_v41" || t.ModelType != "deepseek_v41_text" ||
			len(x.Architectures) != 1 || x.Architectures[0] != "DFlyDeepseekV41DraftModel" ||
			d.DenseDtype != "bfloat16" || x.QuantizationConfig.ExpertDtype != "fp4" || d.AttentiveCorrection.MaxBlockSlots != 16 {
			return Config{}, fmt.Errorf("dfly: unsupported exported model or tensor format")
		}
		c.exported = true
		c.ModelType, c.ModelArch, c.LayerArch, c.AttentionType = "dfly2", "dflash", "dflash", "dsv41_mla"
		c.HiddenSize, c.TargetHiddenSize, c.TargetNumHiddenLayers = t.HiddenSize, t.HiddenSize, t.NumHiddenLayers
		c.NumHiddenLayers = len(d.TargetKVLayers)
		c.NumAttentionHeads, c.HeadDim, c.QKRopeHeadDim = t.NumAttentionHeads, t.HeadDim, t.QKRopeHeadDim
		c.QLoRARank, c.OLoRARank, c.OGroups = t.QLoRARank, t.OLoRARank, t.OGroups
		c.VocabSize, c.ContextLocalWindow, c.MaxPositionEmbeddings = t.VocabSize, t.SlidingWindow, t.MaxPositionEmbeddings
		c.HCMult, c.HCSinkhornIters, c.HCEps, c.RMSNormEps = t.HCMult, t.HCSinkhornIters, t.HCEps, t.RMSNormEps
		c.NumExperts, c.NumExpertsPerTok, c.NumSharedExperts, c.MoEIntermediateSize = 128, 3, 1, 2304
		c.DraftMLPType, c.MoERouterScoreFunc = "moe", t.ScoringFunc
		c.MoERouterEnableExpertBias, c.RouteNorm, c.SharedExpertSwigluClamp = true, t.NormTopkProb, true
		c.RouterScalingFactor, c.SwigluLimit = t.RoutedScalingFactor, t.SwigluLimit
		c.TargetKVLayers, c.TargetIndexLayer, c.TargetIndexTopk = d.TargetKVLayers, d.TargetIndexLayers, d.IndexTopk
		c.TargetLayerIDs = []int{19, 27, 31, 35}
		c.NumTargetLayers = len(c.TargetLayerIDs)
		c.MaskTokenID, c.BlockSize, c.CausalBlock = d.MaskTokenID, d.BlockSize, d.CausalBlock
		c.RopeTheta, c.RopeFactor, c.OriginalSeqLen = d.Rope.Theta, d.Rope.Factor, d.Rope.OriginalSeqLen
		c.BetaFast, c.BetaSlow = d.Rope.BetaFast, d.Rope.BetaSlow
		c.MTPFusion, c.DSABackend = d.MTPFusion, "auto"
		c.EnableHiddenCorrection, c.AttentiveCorrection = true, true
		c.HiddenCorrectionIntermediateSize = d.HiddenCorrection.IntermediateSize
		c.AttentiveCorrectionSourceLayer = d.AttentiveCorrection.SourceLayer
		c.AttentiveCorrectionBlockKeys, c.AttentiveCorrectionBlockMode = d.AttentiveCorrection.BlockKeys, d.AttentiveCorrection.BlockMode
		c.AttentiveCorrectionBlockKVIn = d.AttentiveCorrection.BlockKVIn
		// The B6 export omits the training-only confidence projection.
		c.TieWordEmbeddings = t.TieWordEmbeddings
	} else if err := decode(data, &c); err != nil {
		return Config{}, fmt.Errorf("dfly: read training config: %w", err)
	}
	if c.HiddenCorrectionIntermediateSize == 0 {
		c.HiddenCorrectionIntermediateSize = c.HiddenSize
	}
	return c, c.validate()
}

func (c Config) validate() error {
	if c.ModelType != "dfly2" || c.ModelArch != "dflash" || c.LayerArch != "dflash" || c.AttentionType != "dsv41_mla" ||
		c.DraftMLPType != "moe" || c.MoERouterScoreFunc != "sqrtsoftplus" || c.MTPFusion != "slot0" ||
		!c.MoERouterEnableExpertBias || !c.RouteNorm || !c.SharedExpertSwigluClamp || c.NumSharedExperts != 1 ||
		!c.EnableHiddenCorrection || !c.AttentiveCorrection ||
		(!c.exported && (!c.EnableConfidenceHead || !c.ConfidenceOnPrenormHidden)) ||
		c.CausalBlock || c.TieWordEmbeddings || c.MarkovRank != 0 || c.ConfidenceHeadWithMarkov ||
		c.DSABackend != "torch" && c.DSABackend != "auto" ||
		c.AttentiveCorrectionBlockKeys && c.AttentiveCorrectionBlockMode != "gated" || !c.AttentiveCorrectionBlockKeys && c.AttentiveCorrectionBlockMode != "shared" || c.AttentiveCorrectionBlockKVIn != "hidden_embed" {
		return fmt.Errorf("dfly: unsupported draft operation")
	}
	for _, n := range []int{c.HiddenSize, c.NumAttentionHeads, c.HeadDim, c.QLoRARank, c.OLoRARank, c.OGroups, c.NumExperts, c.MoEIntermediateSize, c.VocabSize, c.HiddenCorrectionIntermediateSize, c.TargetIndexTopk, c.ContextLocalWindow, c.TargetNumHiddenLayers, c.OriginalSeqLen, c.MaxPositionEmbeddings} {
		if n <= 0 || n > 1<<24 {
			return fmt.Errorf("dfly: invalid model dimension %d", n)
		}
	}
	if c.NumHiddenLayers != 3 || c.NumExpertsPerTok != 3 || c.NumExperts < 3 || c.BlockSize != 6 ||
		c.HCMult != 4 || c.HCSinkhornIters != 20 || c.TargetHiddenSize != c.HiddenSize ||
		c.NumAttentionHeads%c.OGroups != 0 || c.QKRopeHeadDim <= 0 || c.QKRopeHeadDim > c.HeadDim || c.QKRopeHeadDim%2 != 0 ||
		c.MaskTokenID < 0 || c.MaskTokenID >= c.VocabSize || c.AttentiveCorrectionSourceLayer < -c.NumHiddenLayers || c.AttentiveCorrectionSourceLayer >= c.NumHiddenLayers {
		return fmt.Errorf("dfly: inconsistent model dimensions")
	}
	for _, x := range []float64{c.RMSNormEps, c.HCEps, c.RopeTheta, c.RopeFactor, c.BetaFast, c.BetaSlow, c.SwigluLimit, c.RouterScalingFactor} {
		if x <= 0 || math.IsNaN(x) || math.IsInf(x, 0) {
			return fmt.Errorf("dfly: invalid numeric config value %g", x)
		}
	}
	if c.NumTargetLayers != len(c.TargetLayerIDs) || c.NumTargetLayers == 0 || len(c.TargetKVLayers) != c.NumHiddenLayers || len(c.TargetIndexLayer) != c.NumHiddenLayers {
		return fmt.Errorf("dfly: inconsistent target layer mappings")
	}
	for _, ids := range [][]int{c.TargetLayerIDs, c.TargetKVLayers, c.TargetIndexLayer, c.TargetAttnInitLayers, c.TargetHCInitLayers, c.TargetMLPInitLayers} {
		for _, id := range ids {
			if id < 0 || id >= c.TargetNumHiddenLayers {
				return fmt.Errorf("dfly: invalid target layer %d", id)
			}
		}
	}
	return nil
}
