//go:build !tpu

package main

import (
	"context"
	"fmt"
	"strings"

	cudasample "github.com/tmc/lib/nvidia/x/nn/sample"
	cudaspec "github.com/tmc/lib/nvidia/x/nn/spec"
)

// normalizeSpecPrecision returns the serving weight dtype ("bf16" or "fp8")
// for speculative decoding given an explicit precision string and whether the
// target engine holds prequantized FP8 weights.
func normalizeSpecPrecision(precision string, weightsFP8 bool) string {
	if weightsFP8 || strings.EqualFold(precision, "fp8") {
		return "fp8"
	}
	return "bf16"
}

// specSettingsBootstrap returns the servesettings bootstrap map for a
// single-slot speculative target or draft serveStep at the given precision.
// FP8 steps use cuBLASLt FP8 CUDA graphs instead of the BF16 decode megakernel.
func specSettingsBootstrap(precision string) map[string]any {
	p := normalizeSpecPrecision(precision, false)
	mega := p != "fp8"
	return map[string]any{
		"serve.weight_dtype":      p,
		"serve.max_active":        1,
		"serve.prefix_cache":      false,
		"serve.cublaslt_autotune": false,
		"serve.megakernel":        mega,
		"serve.megakernel_head":   mega,
	}
}

// serveVerifyRows is the most rows of a speculative step: the current
// token and its drafts.
const serveVerifyRows = 16

// A serveDrafter proposes the tokens a speculative step verifies, in place
// of the n-gram history. A sequence is a slot and its generation; a row at
// position 0 starts a new one.
type serveDrafter interface {
	// Ran reports the rows of a step that ran, in step order. verify is
	// set for a speculative step, whose rows past the accepted ones
	// Verified later reports.
	Ran(rows []serveRow, verify bool)
	// Draft returns at most k tokens to follow current, the token at
	// position pos, or none to decode one token.
	Draft(slot int, gen uint64, current int32, pos, k int) []int32
	// Verified reports that the speculative step just run accepted the
	// first accepted drafts.
	Verified(slot int, gen uint64, accepted int)
}

// serveSpecHistory contains only the prompt and committed target tokens.
// Drafts are never fed back until target verification accepts them.
type serveSpecHistory struct {
	tokens []int32
	three  *cudaspec.NgramDrafter
	two    *cudaspec.NgramDrafter
}

func newServeSpecHistory(prompt []int32, first int32) *serveSpecHistory {
	h := &serveSpecHistory{three: cudaspec.NewNgramDrafter(3), two: cudaspec.NewNgramDrafter(2)}
	h.feed(prompt)
	h.feed([]int32{first})
	return h
}

func (h *serveSpecHistory) feed(tokens []int32) {
	h.tokens = append(h.tokens, tokens...)
	h.three.Feed(tokens)
	h.two.Feed(tokens)
}

func (h *serveSpecHistory) draft(k, position, capacity, remaining int) []int32 {
	// Every candidate needs a verification row, plus one for Current.
	k = min(k, capacity-position-1, remaining-1)
	if k <= 0 {
		return nil
	}
	if draft := h.three.Draft(h.tokens, k); len(draft) > 0 {
		return draft
	}
	return h.two.Draft(h.tokens, k)
}

func verifyServeDraft(target, draft []int32) ([]int32, int, error) {
	if len(target) != len(draft)+1 {
		return nil, 0, fmt.Errorf("ngram verify: %d target outputs for %d drafts", len(target), len(draft))
	}
	r := cudaspec.VerifyGreedy(target, draft)
	tokens := append(r.AcceptedTokens, r.BonusToken)
	return tokens, r.AcceptedCount, nil
}

// Per-step counts distinguish accepted proposals from the correction/bonus.
type serveSpecStats struct {
	DraftedTokens  int     `json:"drafted_tokens"`
	AcceptedTokens int     `json:"accepted_tokens"`
	AcceptanceRate float64 `json:"acceptance_rate"`
	TokensPerStep  int     `json:"tokens_per_step"`
}

// finishServeDraft commits the verified prefix and target correction/bonus.
// It has no device dependency so EOS, minimum length and history bookkeeping
// execute in ordinary host tests as well as the native backend.
func finishServeDraft(h *serveSpecHistory, target, draft []int32, generated, minimum int, isEOS func(int32) bool) ([]int32, serveSpecStats, bool, error) {
	ids, accepted, err := verifyServeDraft(target, draft)
	if err != nil {
		return nil, serveSpecStats{}, false, err
	}
	done := false
	for i, id := range ids {
		if isEOS(id) && generated+i+1 >= minimum {
			ids = ids[:i+1]
			done = true
			break
		}
	}
	accepted = min(accepted, len(ids))
	stats := serveSpecStats{DraftedTokens: len(draft), AcceptedTokens: accepted, TokensPerStep: len(ids)}
	if len(draft) > 0 {
		stats.AcceptanceRate = float64(accepted) / float64(len(draft))
	}
	if h != nil {
		h.feed(ids)
	}
	return ids, stats, done, nil
}

// A serveDrafterDevice is a stepDevice that reports every step it runs to
// a drafter.
type serveDrafterDevice struct {
	stepDevice
	drafter     serveDrafter
	speculating *bool
}

func (d serveDrafterDevice) run(ctx context.Context, rows []serveRow, outputs []int, sample []cudasample.SampleRowParams, plan *serveStepTrace) ([]int32, error) {
	next, err := d.stepDevice.run(ctx, rows, outputs, sample, plan)
	if err == nil {
		d.drafter.Ran(rows, *d.speculating)
	}
	return next, err
}
