//go:build linux && !tpu

package main

import (
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
)

// TestServeSpecSamplerRouting drives the real speculative entry point without
// a device. Its zero-capacity step returns a bounds error if verification is
// attempted, so greedy controls reach that error and sampled requests must
// return false before touching the step or changing committed history.
func TestServeSpecSamplerRouting(t *testing.T) {
	manager, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"serve.spec_ngram": 3}})
	if err != nil {
		t.Fatal(err)
	}
	for _, tp := range []bool{false, true} {
		name := "TP1"
		if tp {
			name = "TP2"
		}
		t.Run(name, func(t *testing.T) {
			for _, tc := range []struct {
				name    string
				sampler any
				greedy  bool
			}{
				{"nil", nil, true},
				{"default", SamplerConfig{}, true},
				{"argmax", SamplerConfig{Method: "argmax"}, true},
				{"temperature", SamplerConfig{Method: "sample", Temperature: .8, Seed: 7}, false},
				{"top-k", SamplerConfig{Method: "sample", Temperature: 1, TopK: 20, Seed: 7}, false},
				{"top-p", SamplerConfig{Method: "sample", Temperature: 1, TopP: .9, Seed: 7}, false},
				{"min-p", SamplerConfig{Method: "sample", Temperature: 1, MinP: .02, Seed: 7}, false},
				{"unsupported", struct{}{}, false},
			} {
				t.Run(tc.name, func(t *testing.T) {
					history := newServeSpecHistory([]int32{1, 2, 3, 4, 1, 2}, 3)
					before := slices.Clone(history.tokens)
					step := &serveStep{serveShared: serveShared{cfg: ModelConfig{MaxSeqLen: 64}}, runtimeSnapshot: manager.Snapshot()}
					if tp {
						step.tp = &serveTPStep{ranks: [2]*serveStep{step, {}}}
					}
					backend := &serveBackend{step: step}
					backend.initServeLoop(1, false)
					backend.live = 1
					state := &continuousbatch.State{ID: "request", KV: serveSequence{slot: 0, gen: 1, spec: history}, Sampler: tc.sampler, Current: 3, Position: 7, Generated: 1, Limit: 20}
					if len(history.draft(3, state.Position, 64, 19)) != 3 {
						t.Fatal("fixture has no complete draft")
					}
					var result continuousbatch.Result
					handled := backend.trySpeculate(t.Context(), state, &result, time.Now(), 0)
					if handled != tc.greedy {
						t.Fatalf("handled=%v, want %v (sampler=%+v, err=%v)", handled, tc.greedy, tc.sampler, result.Err)
					}
					if tc.greedy {
						if result.Err == nil || !strings.Contains(result.Err.Error(), "4 rows") {
							t.Fatalf("greedy control did not reach verification bounds: %v", result.Err)
						}
					} else if result.Err != nil || len(result.Tokens) != 0 || result.Done || backend.stepIDs.Load() != 0 || step.verifying {
						t.Fatalf("sampled refusal changed result or step: result=%+v steps=%d verifying=%v", result, backend.stepIDs.Load(), step.verifying)
					}
					if !slices.Equal(history.tokens, before) {
						t.Fatal("routing changed committed draft history")
					}
				})
			}
		})
	}
}
