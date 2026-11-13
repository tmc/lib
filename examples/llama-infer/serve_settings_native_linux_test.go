//go:build linux && !tpu

package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
)

// TestServeManagedSettingsParity exercises the actual managed CUDA backend.
// It compares the same prompt continuations before and after live updates and
// joins every token to the device step and settings generation that made it.
func TestServeManagedSettingsParity(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" {
		t.Skip("LLAMA_MODEL_PATH is empty")
	}
	ref := readServeReference(t)
	// Include long prompts so the baseline contains mixed/chunked prefill.
	indexes := []int{0, 1, 4, 5}
	for _, i := range indexes {
		if i >= len(ref.Prompts) || len(ref.Prompts[i].IDs) == 0 {
			t.Fatal("reference does not contain the managed-test prompts")
		}
	}
	logPath := filepath.Join(t.TempDir(), "managed-steps.jsonl")
	manager, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{
		"serve.max_alloc_rows":     2048,
		"serve.pre_capture_graphs": true,
		"serve.step_log_path":      logPath,
		"serve.host_timing":        true,
		"serve.max_active":         len(indexes),
	}})
	if err != nil {
		t.Fatal(err)
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision, cfg.MaxSeqLen = "bf16", 2048
	cfg.Settings = manager
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	backend, err := newServeBackend(eng, cfg, len(indexes))
	if err != nil {
		t.Fatal(err)
	}
	defer backend.Close()
	if err := backend.setSettings(manager); err != nil {
		t.Fatal(err)
	}
	if !backend.step.managed || backend.step.maxRows < 2048 {
		t.Fatal("backend did not attach managed settings with wide row capacity")
	}
	scheduler, err := continuousbatch.New(backend, continuousbatch.Config{
		Settings: manager, MaxActive: len(indexes), MaxBatch: len(indexes),
		MaxQueue: len(indexes), TokenBuffer: 32,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer scheduler.Close()

	type run struct {
		name       string
		generation uint64
		ids        []string
		tokens     [][]continuousbatch.Token
	}
	const newTokens = 16
	generate := func(name string) run {
		t.Helper()
		ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
		defer cancel()
		run := run{name: name, generation: manager.Snapshot().Generation}
		responses := make([]*continuousbatch.Response, len(indexes))
		for j, i := range indexes {
			id := fmt.Sprintf("managed-%s-%d", name, j)
			run.ids = append(run.ids, id)
			resp, err := scheduler.Submit(ctx, continuousbatch.Request{
				ID: id, PromptTokenIDs: ref.Prompts[i].IDs,
				MaxTokens: newTokens, MinTokens: newTokens,
			})
			if err != nil {
				t.Fatal(err)
			}
			responses[j] = resp
		}
		for _, resp := range responses {
			var tokens []continuousbatch.Token
			for tok := range resp.Tokens {
				tokens = append(tokens, tok)
			}
			if err := <-resp.Done; err != nil {
				t.Fatal(err)
			}
			if len(tokens) != newTokens {
				t.Fatalf("%s generated %d tokens, want %d", name, len(tokens), newTokens)
			}
			run.tokens = append(run.tokens, tokens)
		}
		// Token callbacks can run before the device-step logger has flushed.
		backend.stepMu.Lock()
		backend.stepMu.Unlock()
		return run
	}
	baseline := generate("baseline")
	var runs = []run{baseline}
	for _, arm := range []struct {
		name  string
		burst int
	}{
		{"budget", 512},
		{"coalesced-wide", 2048},
	} {
		coalesce := 0.0
		if arm.burst > 512 {
			coalesce = 2
		}
		result := manager.Apply(context.Background(), servesettings.Update{
			Layer: "admin", Version: "native-" + arm.name,
			Values: map[string]any{
				"serve.step_budget_ms":       14.0,
				"serve.cost_decode_base_ms":  10.75,
				"serve.cost_decode_row_ms":   .035,
				"serve.cost_prompt_row_ms":   .029,
				"serve.burst_coalesce_ms":    coalesce,
				"serve.burst_prefill_tokens": arm.burst,
			},
		})
		if !result.ACK || result.Generation <= runs[len(runs)-1].generation {
			t.Fatalf("%s update: %+v", arm.name, result)
		}
		run := generate(arm.name)
		for i := range run.tokens {
			got, want := tokenIDs(run.tokens[i]), tokenIDs(baseline.tokens[i])
			if slices.Equal(got, want) {
				continue
			}
			// An arm changes how many rows each GEMM runs, and with it the
			// bfloat16 rounding, so it may leave the baseline where the
			// float32 reference itself is near-tied, as TestServeGreedyParity
			// allows; both runs must still be on the reference there.
			p := ref.Prompts[indexes[i]]
			d := commonPrefix(got, want)
			if d >= len(p.Float32Margin) || commonPrefix(want, p.Float32) < d || p.Float32Margin[d] >= serveTieMargin {
				t.Fatalf("%s prompt%d: greedy tokens %v, baseline %v", arm.name, i, got, want)
			}
			t.Logf("%s prompt%d: leaves the baseline at token %d, where the float32 reference margin is %.4f", arm.name, i, d, p.Float32Margin[d])
		}
		runs = append(runs, run)
	}
	before := manager.Snapshot()
	bad := manager.Apply(context.Background(), servesettings.Update{
		Layer: "admin", Version: "native-invalid",
		Values: map[string]any{"serve.burst_prefill_tokens": 4097},
	})
	if bad.ACK || manager.Snapshot() != before {
		t.Fatal("invalid native update changed the live snapshot")
	}
	backend.stepMu.Lock()
	err = backend.step.stepLog.flush()
	backend.stepMu.Unlock()
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(logPath)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 4096), 1<<20)
	records := make(map[uint64]serveStepRecord)
	var lastID uint64
	wide, budgetMixed := false, false
	for scanner.Scan() {
		var record serveStepRecord
		if err := json.Unmarshal(scanner.Bytes(), &record); err != nil {
			t.Fatal(err)
		}
		if record.StepID <= lastID {
			t.Fatalf("step IDs are not increasing: %d after %d", record.StepID, lastID)
		}
		lastID = record.StepID
		if record.GPUMs <= 0 {
			t.Fatalf("step%d lacks positive GPU timing", record.StepID)
		}
		if record.GraphOrEager == "graph_capture" || record.HostPhases.GraphCaptureUs != 0 {
			t.Fatalf("managed step%d captured a graph on the step path", record.StepID)
		}
		if record.SettingsGeneration == runs[2].generation && record.DecodeRows == 0 && record.PromptRows > 512 {
			wide = true
		}
		if record.SettingsGeneration == runs[1].generation && record.DecodeRows > 0 && record.PromptRows > 0 {
			budgetMixed = true
			policy := serveAdmissionPolicy{StepBudgetMS: 14, DecodeBaseMS: 10.75, DecodeRowMS: .035, PromptRowMS: .029}
			limit, _ := policy.promptRows(record.DecodeRows, 512-record.DecodeRows)
			if record.PromptRows > limit {
				t.Fatalf("mixed step%d admits%d prompt rows above%d", record.StepID, record.PromptRows, limit)
			}
		}
		records[record.StepID] = record
	}
	if err := scanner.Err(); err != nil {
		t.Fatal(err)
	}
	if !wide || !budgetMixed {
		t.Fatalf("managed controls not exercised: wide=%v budget_mixed=%v", wide, budgetMixed)
	}
	for _, run := range runs {
		for i, tokens := range run.tokens {
			admission := tokens[0].AdmissionStepID
			for j, tok := range tokens {
				st, ok := records[tok.StepID]
				if !ok || tok.SettingsGeneration != run.generation || st.SettingsGeneration != run.generation {
					t.Fatalf("%s prompt%d token%d: token/step/generation do not join: %+v", run.name, i, j, tok)
				}
				if admission == 0 || tok.AdmissionStepID != admission || admission > tok.StepID {
					t.Fatalf("%s prompt%d token%d has inconsistent admission step: %+v", run.name, i, j, tok)
				}
				joined := false
				for _, emitted := range st.EmittedTokens {
					if emitted.ReqID == run.ids[i] && emitted.TokenIdx == j && emitted.TokenID == tok.ID {
						joined = true
					}
				}
				if !joined {
					t.Fatalf("%s prompt%d token%d absent from producing step%d", run.name, i, j, tok.StepID)
				}
			}
		}
	}
	t.Logf("managed native parity: %d runs x %d prompts x %d tokens; %d joined device steps, wide opening and capped mixed steps exercised", len(runs), len(indexes), newTokens, len(records))
}

func tokenIDs(tokens []continuousbatch.Token) []int32 {
	ids := make([]int32, len(tokens))
	for i, tok := range tokens {
		ids[i] = tok.ID
	}
	return ids
}
