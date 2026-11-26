package dfly

import (
	"encoding/hex"
	"fmt"
	"slices"
)

const (
	v41TokenizerSHA256 = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
	cedSourceLayer     = 20
	cedWindow          = 128
	cedTopK            = 512
)

var cedIndexLayers = [...]int{28, 32, 36}
var cedHiddenLayers = [...]int{19, 27, 31, 35}

// V41CEDConfig describes the target checkpoint and mounted tokenizer.
// TokenizerSHA256 is the lowercase hex digest of the actual tokenizer file.
type V41CEDConfig struct {
	HiddenSize, NumHiddenLayers, QLoRARank, MaskTokenID  int
	RMSNormEps                                           float64
	TokenizerSHA256                                      string
	CompressionRatios, KVSourceLayers, IndexSourceLayers []int
	CandidateSourceLayer                                 int

	// CrossVersion opts into an experimental pairing. CED layout checks
	// still apply, and Pairing reports the experimental label.
	CrossVersion bool
}

// V41CEDTargetAdapter maps the drafter's logical layers to resident V4.1
// target data. Its backend owns the hidden taps, index tables and cache
// transaction. All returned slices borrow the backend's current storage.
type V41CEDTargetAdapter struct {
	backend      VerifyTarget
	crossVersion bool
}

// NewV41CEDTargetAdapter validates a backend's checkpoint and CED mappings.
// KV on backend must expose physical source layer 20. TopK must return
// distinct index-source views over candidates from layer 20.
func NewV41CEDTargetAdapter(c V41CEDConfig, backend VerifyTarget) (*V41CEDTargetAdapter, error) {
	if backend == nil {
		return nil, fmt.Errorf("dfly: nil CED backend")
	}
	if digest, err := hex.DecodeString(c.TokenizerSHA256); err != nil || len(digest) != 32 {
		return nil, fmt.Errorf("dfly: invalid target tokenizer SHA-256")
	}
	if !c.CrossVersion && (c.HiddenSize != 5120 || c.NumHiddenLayers != 40 || c.QLoRARank != 1280 ||
		c.RMSNormEps != 1e-20 || c.MaskTokenID != 128799 || c.TokenizerSHA256 != v41TokenizerSHA256) {
		return nil, fmt.Errorf("dfly: target geometry or tokenizer does not match V4.1 Flash")
	}
	if c.NumHiddenLayers <= cedIndexLayers[len(cedIndexLayers)-1] || len(c.CompressionRatios) < c.NumHiddenLayers ||
		c.CandidateSourceLayer != cedSourceLayer || c.CompressionRatios[cedSourceLayer] != 1 {
		return nil, fmt.Errorf("dfly: invalid 1:1 CED candidate source")
	}
	source := func(layers []int, layer int) int {
		found := -1
		for _, candidate := range layers {
			if candidate <= layer {
				found = max(found, candidate)
			}
		}
		return found
	}
	for _, layer := range cedIndexLayers {
		if c.CompressionRatios[layer] != 1 || source(c.KVSourceLayers, layer) != cedSourceLayer ||
			source(c.IndexSourceLayers, layer) != layer {
			return nil, fmt.Errorf("dfly: invalid 1:1 CED reuse at layer %d", layer)
		}
	}
	return &V41CEDTargetAdapter{backend: backend, crossVersion: c.CrossVersion}, nil
}

// Pairing reports the checkpoint pairing label for metrics and receipts.
func (a *V41CEDTargetAdapter) Pairing() string {
	if a.crossVersion {
		return "cross-version"
	}
	return "deepseek-v4.1-flash"
}

// KV borrows an already rotated row range from the shared decoder source.
func (a *V41CEDTargetAdapter) KV(layer int) (int, []float32) {
	if !slices.Contains(cedIndexLayers[:], layer) {
		return 0, nil
	}
	return a.backend.KV(cedSourceLayer)
}

// TopK borrows the logical layer's independent per-slot index table.
func (a *V41CEDTargetAdapter) TopK(layer, slot int) []int {
	if !slices.Contains(cedIndexLayers[:], layer) || slot < 0 || slot >= 6 {
		return nil
	}
	picks := a.backend.TopK(layer, slot)
	return picks[:min(len(picks), cedTopK)]
}

// LocalWindow returns the backend window bounded by V4.1's 128 positions.
func (a *V41CEDTargetAdapter) LocalWindow(anchor, size int) (int, int) {
	return a.backend.LocalWindow(anchor, min(size, cedWindow))
}

// Hidden borrows the requested V4.1 hidden tap.
func (a *V41CEDTargetAdapter) Hidden(layer int) []float32 {
	if !slices.Contains(cedHiddenLayers[:], layer) {
		return nil
	}
	return a.backend.Hidden(layer)
}

// FinalHidden borrows the final hidden row preceding the anchor.
func (a *V41CEDTargetAdapter) FinalHidden() []float32 { return a.backend.FinalHidden() }

// Normalize applies the backend target norm.
func (a *V41CEDTargetAdapter) Normalize(dst, hidden []float32) error {
	return a.backend.Normalize(dst, hidden)
}

// Embed writes the target embedding of token.
func (a *V41CEDTargetAdapter) Embed(dst []float32, token int) error {
	return a.backend.Embed(dst, token)
}

// LMHead projects the corrected draft hidden row with the target head.
func (a *V41CEDTargetAdapter) LMHead(dst, hidden []float32) error {
	return a.backend.LMHead(dst, hidden)
}

// VerifyBlock forwards the transactional target verification.
func (a *V41CEDTargetAdapter) VerifyBlock(position int, tokens []int32) ([]int32, func(int) error, error) {
	return a.backend.VerifyBlock(position, tokens)
}

var _ VerifyTarget = (*V41CEDTargetAdapter)(nil)
