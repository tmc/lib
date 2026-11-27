package dfly

import (
	"encoding/hex"
	"fmt"
	"math"
	"strings"
)

// Canonical DeepSeek V4.1 Flash target constants required for DFly2 paired
// speculative verification.
const (
	V41HiddenSize      = 5120
	V41NumHiddenLayers = 40
	V41QLoRARank       = 1280
	V41CEDSourceLayer  = 20
	V41RMSNormEps      = 1e-20
	V41MaskTokenID     = 128799
	V41TokenizerSHA256 = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
	V41CEDWindow       = 128
	V41CEDTopK         = 512
	V41DraftBlockSize  = 6
)

// V41CEDIndexLayers lists the three V4.1 Flash decoder layers that reuse
// layer-20 KV with independent per-layer index tables.
var V41CEDIndexLayers = [...]int{28, 32, 36}

// V41CEDHiddenLayers lists the four V4.1 Flash hidden-state tap layers used
// by the DFly2 drafter.
var V41CEDHiddenLayers = [...]int{19, 27, 31, 35}

// PairedTargetContract describes the target checkpoint geometry, CED layer
// reuse mapping, and mounted tokenizer required before initializing a paired
// DFly2 target-drafter session on GPU.
type PairedTargetContract struct {
	HiddenSize           int     `json:"hidden_size"`
	NumHiddenLayers      int     `json:"num_hidden_layers"`
	QLoRARank            int     `json:"q_lora_rank"`
	RMSNormEps           float64 `json:"rms_norm_eps"`
	MaskTokenID          int     `json:"mask_token_id"`
	TokenizerSHA256      string  `json:"tokenizer_sha256"`
	CandidateSourceLayer int     `json:"candidate_source_layer"`
	CompressionRatios    []int   `json:"compression_ratios"`
	KVSourceLayers       []int   `json:"kv_source_layers"`
	IndexSourceLayers    []int   `json:"index_source_layers"`

	// CrossVersion explicitly opts into an experimental cross-version pairing.
	// CED 1:1 layout invariants still apply, and PairingLabel reports
	// "cross-version".
	CrossVersion bool `json:"cross_version,omitempty"`
}

// CanonicalV41PairedTargetContract returns the strict DeepSeek V4.1 Flash
// target contract expected by DFly2 B6 drafters.
func CanonicalV41PairedTargetContract() PairedTargetContract {
	ratios := make([]int, V41NumHiddenLayers)
	for i := 2; i < V41CEDSourceLayer; i++ {
		ratios[i] = 2
	}
	for i := V41CEDSourceLayer; i <= 36; i++ {
		ratios[i] = 1
	}
	return PairedTargetContract{
		HiddenSize:           V41HiddenSize,
		NumHiddenLayers:      V41NumHiddenLayers,
		QLoRARank:            V41QLoRARank,
		RMSNormEps:           V41RMSNormEps,
		MaskTokenID:          V41MaskTokenID,
		TokenizerSHA256:      V41TokenizerSHA256,
		CandidateSourceLayer: V41CEDSourceLayer,
		CompressionRatios:    ratios,
		KVSourceLayers:       []int{2, 8, 14, 20},
		IndexSourceLayers:    []int{2, 8, 14, 20, 24, 28, 32, 36},
	}
}

// PairingLabel reports the pairing identity for metrics and run receipts.
func (c PairedTargetContract) PairingLabel() string {
	if c.CrossVersion {
		return "cross-version"
	}
	return "deepseek-v4.1-flash"
}

// Validate checks that c matches the strict DeepSeek V4.1 Flash target
// contract and 1:1 CED layout invariants before device initialization.
func (c PairedTargetContract) Validate() error {
	if !isLowerSHA256(c.TokenizerSHA256) {
		return fmt.Errorf("dfly: invalid target tokenizer SHA-256")
	}
	if !c.CrossVersion {
		if c.HiddenSize != V41HiddenSize {
			return fmt.Errorf("dfly: target hidden_size %d does not match V4.1 Flash (%d)", c.HiddenSize, V41HiddenSize)
		}
		if c.NumHiddenLayers != V41NumHiddenLayers {
			return fmt.Errorf("dfly: target num_hidden_layers %d does not match V4.1 Flash (%d)", c.NumHiddenLayers, V41NumHiddenLayers)
		}
		if c.QLoRARank != V41QLoRARank {
			return fmt.Errorf("dfly: target q_lora_rank %d does not match V4.1 Flash (%d)", c.QLoRARank, V41QLoRARank)
		}
		if math.IsNaN(c.RMSNormEps) || math.IsInf(c.RMSNormEps, 0) || c.RMSNormEps != V41RMSNormEps {
			return fmt.Errorf("dfly: target rms_norm_eps %g does not match V4.1 Flash (%g)", c.RMSNormEps, V41RMSNormEps)
		}
		if c.MaskTokenID != V41MaskTokenID {
			return fmt.Errorf("dfly: target mask_token_id %d does not match V4.1 Flash (%d)", c.MaskTokenID, V41MaskTokenID)
		}
		if c.TokenizerSHA256 != V41TokenizerSHA256 {
			return fmt.Errorf("dfly: target tokenizer SHA-256 %s does not match V4.1 Flash", c.TokenizerSHA256)
		}
	}
	maxIndexLayer := V41CEDIndexLayers[len(V41CEDIndexLayers)-1]
	if c.NumHiddenLayers <= maxIndexLayer || len(c.CompressionRatios) < c.NumHiddenLayers ||
		c.CandidateSourceLayer != V41CEDSourceLayer || c.CompressionRatios[V41CEDSourceLayer] != 1 {
		return fmt.Errorf("dfly: invalid 1:1 CED candidate source (want layer %d with ratio 1)", V41CEDSourceLayer)
	}
	for _, layer := range V41CEDIndexLayers {
		if c.CompressionRatios[layer] != 1 {
			return fmt.Errorf("dfly: invalid 1:1 CED compression ratio %d at layer %d", c.CompressionRatios[layer], layer)
		}
		if resolveSourceLayer(c.KVSourceLayers, layer) != V41CEDSourceLayer {
			return fmt.Errorf("dfly: layer %d KV source does not resolve to CED layer %d", layer, V41CEDSourceLayer)
		}
		if resolveSourceLayer(c.IndexSourceLayers, layer) != layer {
			return fmt.Errorf("dfly: layer %d index source must be independent (got %d)", layer, resolveSourceLayer(c.IndexSourceLayers, layer))
		}
	}
	return nil
}

// PairedRunSheet pins the pre-flight admission parameters for a real-target
// DFly2 speculative verification run (e.g. GB300).
type PairedRunSheet struct {
	Target              PairedTargetContract `json:"target"`
	DraftBlockSize      int                  `json:"draft_block_size"`
	LocalWindow         int                  `json:"local_window"`
	TopK                int                  `json:"top_k"`
	TargetCheckpointSHA string               `json:"target_checkpoint_sha256"`
	DraftCheckpointSHA  string               `json:"draft_checkpoint_sha256"`
	AllowCrossVersion   bool                 `json:"allow_cross_version,omitempty"`
}

// ValidatePairedRunSheet enforces fail-closed admission before launching a
// paired target-drafter run on GPU.
func ValidatePairedRunSheet(s PairedRunSheet) error {
	if s.Target.CrossVersion && !s.AllowCrossVersion {
		return fmt.Errorf("dfly: cross-version pairing requires explicit AllowCrossVersion opt-in")
	}
	if err := s.Target.Validate(); err != nil {
		return err
	}
	if s.DraftBlockSize != V41DraftBlockSize {
		return fmt.Errorf("dfly: draft_block_size %d, want %d", s.DraftBlockSize, V41DraftBlockSize)
	}
	if s.LocalWindow <= 0 || s.LocalWindow > V41CEDWindow {
		return fmt.Errorf("dfly: local_window %d out of range [1, %d]", s.LocalWindow, V41CEDWindow)
	}
	if s.TopK <= 0 || s.TopK > V41CEDTopK {
		return fmt.Errorf("dfly: top_k %d out of range [1, %d]", s.TopK, V41CEDTopK)
	}
	if !isLowerSHA256(s.TargetCheckpointSHA) {
		return fmt.Errorf("dfly: invalid target_checkpoint_sha256")
	}
	if !isLowerSHA256(s.DraftCheckpointSHA) {
		return fmt.Errorf("dfly: invalid draft_checkpoint_sha256")
	}
	if s.TargetCheckpointSHA == s.DraftCheckpointSHA {
		return fmt.Errorf("dfly: target and draft checkpoint digests must differ")
	}
	return nil
}

func resolveSourceLayer(layers []int, layer int) int {
	found := -1
	for _, candidate := range layers {
		if candidate <= layer && candidate > found {
			found = candidate
		}
	}
	return found
}

func isLowerSHA256(s string) bool {
	if len(s) != 64 || s != strings.ToLower(s) {
		return false
	}
	_, err := hex.DecodeString(s)
	return err == nil
}
