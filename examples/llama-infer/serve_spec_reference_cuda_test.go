//go:build linux && !tpu

package main

import (
	"context"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
)

// TestServeSpecReferenceRows isolates row-width numerics from the drafter and
// commit loop. Every verify input is teacher-forced from flag-off outputs.
// Near-tie differences are counted separately, but never treated as parity.
func TestServeSpecReferenceRows(t *testing.T) {
	if os.Getenv("LIB_CUDA_HARDWARE_TEST") != "1" {
		t.Skip("native CUDA qualification")
	}
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" {
		t.Skip("LLAMA_MODEL_PATH is empty")
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	if os.Getenv("LLAMA_SERVE_DTYPE") == "fp8" {
		cfg.Precision = "fp8"
	}
	engine, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	manager, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"serve.spec_ngram": 3, "serve.weight_dtype": cfg.Precision, "serve.cublaslt_autotune": false}})
	if err != nil {
		t.Fatal(err)
	}
	step, err := newServeStepWithSettings(engine.dev, engine.memory, engine.weights, engine.mCfg, 1, manager.Snapshot())
	if err != nil {
		t.Fatal(err)
	}
	defer step.close()
	if step.fp8 {
		if err := step.setScaleLogits(true); err != nil {
			t.Fatal(err)
		}
	}
	serialManager, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"serve.spec_ngram": 0, "serve.weight_dtype": cfg.Precision, "serve.cublaslt_autotune": false}})
	if err != nil {
		t.Fatal(err)
	}
	serialStep, err := newServeStepWithSettings(engine.dev, engine.memory, engine.weights, engine.mCfg, 1, serialManager.Snapshot())
	if err != nil {
		t.Fatal(err)
	}
	defer serialStep.close()
	if serialStep.fp8 {
		if err := serialStep.setScaleLogits(true); err != nil {
			t.Fatal(err)
		}
	}
	ctx := context.Background()
	vocab := engine.mCfg.VocabSize
	logits := make([]float32, 4*vocab)
	readMargins := func(s *serveStep, n int) []float32 {
		if err := s.dev.WithContext(func() error { return s.logits.Slice(0, n*vocab).CopyToHost(logits[:n*vocab]) }); err != nil {
			t.Fatal(err)
		}
		result := make([]float32, n)
		for row := range n {
			a, b := float32(math.Inf(-1)), float32(math.Inf(-1))
			for _, x := range logits[row*vocab : (row+1)*vocab] {
				if math.IsNaN(float64(x)) {
					t.Fatal("NaN logit")
				}
				if x > a {
					b = a
					a = x
				} else if x > b {
					b = x
				}
			}
			result[row] = a - b
		}
		return result
	}
	runStep := func(s *serveStep, rows []serveRow, outputs []int, verify bool) []int32 {
		s.verifying = verify
		next, err := s.run(ctx, rows, outputs)
		s.verifying = false
		if err != nil {
			t.Fatal(err)
		}
		return next
	}
	run := func(rows []serveRow, outputs []int, verify bool) []int32 { return runStep(step, rows, outputs, verify) }
	serialRun := func(rows []serveRow, outputs []int) []int32 { return runStep(serialStep, rows, outputs, false) }
	var rowsChecked, nearTie, wide, forced, recoveries, forcedEOS int
	for pi, prompt := range []string{"Repeat: the small blue boat. the small blue boat.", "Summarize: rain fell. rain stopped. the sky cleared.", "Copy this code: for i := 0; i < 4; i++ { println(i) }"} {
		tokens, err := prefillTokens(cfg, engine.tokenizer, &continuousbatch.State{Prompt: prompt})
		if err != nil {
			t.Fatal(err)
		}
		promptRows := make([]serveRow, len(tokens))
		for i, id := range tokens {
			promptRows[i] = serveRow{token: id, slot: 0, pos: i}
		}
		first := serialRun(promptRows, []int{len(tokens) - 1})
		serial := []int32{first[0]}
		margins := readMargins(serialStep, 1)
		for i := range 32 {
			next := serialRun([]serveRow{{token: serial[i], slot: 0, pos: len(tokens) + i}}, []int{0})
			serial = append(serial, next[0])
			margins = append(margins, readMargins(serialStep, 1)[0])
		}
		reset := func(prefix int) {
			run(promptRows, []int{len(tokens) - 1}, false)
			for i := range prefix {
				run([]serveRow{{token: serial[i], slot: 0, pos: len(tokens) + i}}, nil, false)
			}
		}
		for k := 1; k <= 3; k++ {
			for _, start := range []int{0, 8, 16, 24} {
				reset(start)
				draft := append([]int32(nil), serial[start+1:start+k+1]...)
				rows := make([]serveRow, k+1)
				outputs := make([]int, k+1)
				for i := range rows {
					rows[i] = serveRow{token: serial[start+i], slot: 0, pos: len(tokens) + start + i}
					outputs[i] = i
				}
				got := run(rows, outputs, true)
				vm := readMargins(step, len(rows))
				for j, id := range got {
					rowsChecked++
					if id != serial[start+j+1] {
						close := min(margins[start+j+1], vm[j]) < serveTieMargin
						if close {
							nearTie++
						} else {
							wide++
						}
						t.Errorf("row numerics prompt=%d K=%d position=%d reference=%d verify=%d reference_margin=%g verify_margin=%g near_tie=%v", pi, k, start+j, serial[start+j+1], id, margins[start+j+1], vm[j], close)
					}
				}
				// A synthetic terminal ID chosen from real GPU outputs forces EOS
				// inside an otherwise numerically verified block. This is separate
				// from the natural-EOS arm in the end-to-end parity test.
				verification, n, verifyErr := verifyServeDraft(got, draft)
				if verifyErr != nil {
					t.Fatal(verifyErr)
				}
				for j := 1; j < len(verification); j++ {
					if j > n || slices.Contains(verification[:j], verification[j]) {
						continue
					}
					historyPrompt := append(append([]int32(nil), tokens...), serial[:start]...)
					h := newServeSpecHistory(historyPrompt, serial[start])
					ids, stats, done, err := finishServeDraft(h, got, draft, 1, 0, func(id int32) bool { return id == verification[j] })
					if err != nil || !done || !slices.Equal(ids, verification[:j+1]) || stats.AcceptedTokens > len(ids) {
						t.Errorf("forced GPU-output EOS: ids=%v stats=%+v done=%v err=%v", ids, stats, done, err)
					}
					forcedEOS++
					break
				}
				reset(start)
				bad := append([]int32(nil), draft...)
				bad[0] = (got[0] + 1) % int32(vocab)
				rows[1].token = bad[0]
				rejected := run(rows, outputs, true)
				if rejected[0] != got[0] {
					t.Fatalf("causal leak prompt=%d K=%d: row 0 changed from %d to %d", pi, k, got[0], rejected[0])
				}
				ids, accepted, err := verifyServeDraft(rejected, bad)
				if err != nil || accepted != 0 || len(ids) != 1 || ids[0] != rejected[0] {
					t.Errorf("forced rejection prompt=%d K=%d: ids=%v accepted=%d err=%v", pi, k, ids, accepted, err)
				}

				if rejected[0] == serial[start+1] {
					next := run([]serveRow{{token: rejected[0], slot: 0, pos: len(tokens) + start + 1}}, []int{0}, false)
					margin := readMargins(step, 1)[0]
					recoveries++
					if next[0] != serial[start+2] {
						close := min(margins[start+2], margin) < serveTieMargin
						if close {
							nearTie++
						} else {
							wide++
						}
						t.Errorf("post-rejection numerics prompt=%d K=%d position=%d reference=%d actual=%d near_tie=%v", pi, k, start+1, serial[start+2], next[0], close)
					}
				}
				forced++
			}
		}
	}
	if recoveries == 0 {
		t.Error("no post-rejection recovery rows checked")
	}
	if forcedEOS == 0 {
		t.Error("no eligible forced EOS-inside-block control")
	}
	t.Logf("reference_rows=%d near_tie_divergences=%d wide_margin_divergences=%d forced_rejections=%d recovery_rows=%d forced_EOS_blocks=%d", rowsChecked, nearTie, wide, forced, recoveries, forcedEOS)
}
