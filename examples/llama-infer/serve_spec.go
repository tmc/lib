//go:build !tpu

package main

import (
	"context"
	"fmt"
	"os"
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

// specDraftSettingsBootstrap returns the servesettings bootstrap map for a
// speculative draft serveStep with up to slots concurrent KV sequences.
// Both BF16 and FP8 draft models use the unified M8/QK-norm megakernel unless
// LLAMA_SPEC_DRAFT_MEGAKERNEL=0 is set.
func specDraftSettingsBootstrap(precision string, slots int) map[string]any {
	p := normalizeSpecPrecision(precision, false)
	if slots < 1 {
		slots = 1
	}
	if slots > serveBatchedSpecMaxSlots {
		slots = serveBatchedSpecMaxSlots
	}
	mega := os.Getenv("LLAMA_SPEC_DRAFT_MEGAKERNEL") != "0"
	return map[string]any{
		"serve.weight_dtype":      p,
		"serve.max_active":        slots,
		"serve.prefix_cache":      false,
		"serve.cublaslt_autotune": false,
		"serve.megakernel":        mega,
		"serve.megakernel_head":   mega,
	}
}

const (
	// serveVerifyRows is the most rows of a single-slot speculative step:
	// the current token and its drafts.
	serveVerifyRows = 16
	// serveBatchedSpecMaxSlots is the maximum concurrent batch size C for
	// batched speculative decoding in -serve.
	serveBatchedSpecMaxSlots = 8
	// serveBatchVerifyRows is the maximum total verify rows packed into one
	// batched verification forward pass; it matches fp8DecodeWarmShapes().
	serveBatchVerifyRows = serveDecodeRows
)

// draftBatchReq describes one active sequence participating in a batched
// speculative draft step.
type draftBatchReq struct {
	slot    int
	gen     uint64
	current int32
	pos     int
	maxK    int
}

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

// A serveBatchDrafter extends serveDrafter to propose drafts for up to
// MaxSlots concurrent sequences in a single batched draft loop.
type serveBatchDrafter interface {
	serveDrafter
	// MaxSlots reports the maximum concurrent sequences the drafter's KV
	// cache can track simultaneously.
	MaxSlots() int
	// DraftBatch proposes draft tokens for each request in reqs. A nil or
	// empty entry means that sequence participates with 0 drafted tokens
	// (current token only). Returning nil falls back to ordinary decoding.
	DraftBatch(reqs []draftBatchReq) [][]int32
	// Release frees any draft KV slot held by (slot, gen).
	Release(slot int, gen uint64)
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

// batchVerifyChunk is a half-open range of slots [slotStart, slotEnd) verified
// together in a single target forward pass.
type batchVerifyChunk struct {
	slotStart int
	slotEnd   int
	rows      int
}

// planBatchVerifyChunks partitions per-slot verify row counts into contiguous
// slot ranges whose sum of rows does not exceed maxRows.
func planBatchVerifyChunks(counts []int, maxRows int) []batchVerifyChunk {
	if len(counts) == 0 {
		return nil
	}
	if maxRows < 1 {
		maxRows = 1
	}
	var chunks []batchVerifyChunk
	start, sum := 0, 0
	for i, c := range counts {
		if sum > 0 && sum+c > maxRows {
			chunks = append(chunks, batchVerifyChunk{slotStart: start, slotEnd: i, rows: sum})
			start, sum = i, 0
		}
		sum += c
	}
	if start < len(counts) {
		chunks = append(chunks, batchVerifyChunk{slotStart: start, slotEnd: len(counts), rows: sum})
	}
	return chunks
}
