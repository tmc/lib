//go:build darwin && !tpu

package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"sort"
)

func computePlatformWeightsDigest(_ *ModelEngine, cfg Config) string {
	h := sha256.New()
	_, _ = fmt.Fprintf(h, "darwin-weights:name=%s:dim=%d:layers=%d:heads=%d:kv=%d:vocab=%d",
		cfg.Name, cfg.Dim, cfg.NumLayers, cfg.NumHeads, cfg.NumKVHeads, cfg.VocabSize)
	return hex.EncodeToString(h.Sum(nil))
}

func platformApplyCandidate(ctx context.Context, _ *CandidateController, _ *ModelEngine, _ []byte, _ string, _ *StepPlanCandidate) error {
	if ctx != nil {
		return ctx.Err()
	}
	return nil
}

func platformRecaptureGraphs(ctx context.Context, _ *CandidateController, _ *ModelEngine, buckets []int) ([]int, error) {
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
	}
	out := make([]int, 0, len(buckets))
	for _, b := range buckets {
		if b <= 0 {
			return nil, fmt.Errorf("recapture graphs: invalid bucket %d", b)
		}
		out = append(out, b)
	}
	sort.Ints(out)
	return out, nil
}

func platformRollbackToChampion(ctx context.Context, _ *CandidateController, _ *ModelEngine) error {
	if ctx != nil {
		return ctx.Err()
	}
	return nil
}
