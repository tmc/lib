//go:build linux && !tpu

package main

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

type specDiagnosticTop struct {
	ID    int32
	Logit float32
}
type specDiagnosticRow struct {
	Run, Prompt, Index, Width, Row int
	Verify                         bool
	Token                          int32
	Top                            [2]specDiagnosticTop
	Margin                         float32
}

var specDiagnosticCapture struct {
	sync.Mutex
	run, prompt int
	rows        []specDiagnosticRow
}

// specCaptureDiagnostic is called by the receipt-bound source overlay only.
// Copy only the emitted row for token 15; later unaccepted verify rows do not
// describe the actual output and must not be used to classify its divergence.
func specCaptureDiagnostic(b *serveBackend, state *continuousbatch.State, rows []serveRow, target []int32, emitted int, verify bool) error {
	specDiagnosticCapture.Lock()
	defer specDiagnosticCapture.Unlock()
	if specDiagnosticCapture.prompt != 1 {
		return nil
	}
	row := 15 - state.Generated
	if row < 0 || row >= emitted {
		return nil
	}
	vocab := b.step.cfg.VocabSize
	logits := make([]float32, vocab)
	// BF16 only: there is no FP8 scale to fold into the host read.
	if b.step.fp8 {
		return fmt.Errorf("diagnostic requires bf16")
	}
	if !b.step.scaleLogits {
		return fmt.Errorf("diagnostic logit scaling was not enabled before execution")
	}
	if err := b.step.setScaleLogits(true); err != nil {
		return err
	}
	if err := b.step.dev.WithContext(func() error { return b.step.logits.Slice(row*vocab, (row+1)*vocab).CopyToHost(logits) }); err != nil {
		return err
	}
	top := [2]specDiagnosticTop{{ID: -1, Logit: float32(math.Inf(-1))}, {ID: -1, Logit: float32(math.Inf(-1))}}
	for id, x := range logits {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			return fmt.Errorf("nonfinite logit %d", id)
		}
		item := specDiagnosticTop{ID: int32(id), Logit: x}
		if x > top[0].Logit {
			top[1] = top[0]
			top[0] = item
		} else if x > top[1].Logit {
			top[1] = item
		}
	}
	rec := specDiagnosticRow{Run: specDiagnosticCapture.run, Prompt: 1, Index: 15, Width: mega.PadRows(len(rows)), Row: row, Verify: verify, Token: target[row], Top: top, Margin: top[0].Logit - top[1].Logit}
	specDiagnosticCapture.rows = append(specDiagnosticCapture.rows, rec)
	return nil
}

func TestServeSpecWidthDiagnosis(t *testing.T) {
	if os.Getenv("LIB_CUDA_HARDWARE_TEST") != "1" {
		t.Skip("native diagnostic")
	}
	arm := os.Getenv("LANE09_DIAGNOSTIC_ARM")
	if arm == "" {
		t.Skip("LANE09_DIAGNOSTIC_ARM is empty: diagnostic needs its source overlay to call specCaptureDiagnostic")
	}
	if arm != "margin" && arm != "no_rewarm" && arm != "serial_rewarm" {
		t.Fatalf("unknown diagnostic arm %q", arm)
	}
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" {
		t.Fatal("checkpoint required")
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	engine, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	prompts := []string{
		"Summarize these sentences: The red fox walks home. The red fox walks home again. The red fox walks home every evening. Summary:",
		"Edit this code to add error checks. Keep unchanged lines verbatim:\nfunc copyAll(dst io.Writer, src io.Reader) error {\n _, err := io.Copy(dst, src)\n return err\n}\nEdited code:\n",
	}
	specDiagnosticCapture.Lock()
	specDiagnosticCapture.rows = nil
	specDiagnosticCapture.Unlock()
	type runResult struct {
		K      int
		Warm   bool
		Tokens [][]int32
	}
	var runs []runResult
	for run := 0; run < 2; run++ {
		k := 0
		if run == 1 && arm != "serial_rewarm" {
			k = 3
		}
		warm := run == 1 && arm != "no_rewarm"
		manager, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"serve.spec_ngram": k, "serve.max_active": 1, "serve.weight_dtype": "bf16", "serve.cublaslt_autotune": false}})
		if err != nil {
			t.Fatal(err)
		}
		serverCfg := cfg
		serverCfg.Settings = manager
		backend, err := newServeBackend(engine, serverCfg, 1)
		if err != nil {
			t.Fatal(err)
		}
		if err := backend.step.setScaleLogits(true); err != nil {
			backend.Close()
			t.Fatal(err)
		}
		if err := backend.setSettings(manager); err != nil {
			backend.Close()
			t.Fatal(err)
		}
		scheduler, err := continuousbatch.New(backend, continuousbatch.Config{MaxActive: 1, MaxQueue: 4, MaxBatch: 1, TokenBuffer: 256, PrefillWorkers: 1})
		if err != nil {
			backend.Close()
			t.Fatal(err)
		}
		result := runResult{K: k, Warm: warm}
		for pi, prompt := range prompts {
			specDiagnosticCapture.Lock()
			specDiagnosticCapture.run = run
			specDiagnosticCapture.prompt = pi
			specDiagnosticCapture.Unlock()
			if pi == 1 && warm {
				backend.stepMu.Lock()
				err := backend.warmSettings(context.Background(), manager.Snapshot())
				backend.stepMu.Unlock()
				shapes, preserve := plannedWarmShapes(manager.Snapshot(), backend.step.fp8, backend.step.tiled, 1, false)
				t.Logf("arm=%s K=%d rewarm shapes=%+v preserve=%v actual=%d err=%v", arm, k, shapes, preserve, backend.step.warmStats.GraphCount, err)
				if err != nil {
					scheduler.Close()
					backend.Close()
					t.Fatal(err)
				}
			}
			ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
			response, err := scheduler.Submit(ctx, continuousbatch.Request{ID: fmt.Sprintf("prompt-%d", pi), Prompt: prompt, MaxTokens: 96, MinTokens: 96})
			if err != nil {
				cancel()
				scheduler.Close()
				backend.Close()
				t.Fatal(err)
			}
			var ids []int32
			for tok := range response.Tokens {
				ids = append(ids, tok.ID)
			}
			err = <-response.Done
			cancel()
			if err != nil {
				scheduler.Close()
				backend.Close()
				t.Fatal(err)
			}
			result.Tokens = append(result.Tokens, ids)
		}
		if err := scheduler.Close(); err != nil {
			t.Fatal(err)
		}
		backend.Close()
		runs = append(runs, result)
	}
	specDiagnosticCapture.Lock()
	rows := slices.Clone(specDiagnosticCapture.rows)
	specDiagnosticCapture.Unlock()
	if len(rows) != 2 {
		t.Fatalf("diagnostic overlay must capture two emitted rows; got %+v", rows)
	}
	first := -1
	for i, id := range runs[0].Tokens[1] {
		if id != runs[1].Tokens[1][i] {
			first = i
			break
		}
	}
	for _, r := range rows {
		t.Logf("arm=%s row=%+v", arm, r)
	}
	t.Logf("arm=%s first_divergence=%d", arm, first)
	data, err := json.MarshalIndent(struct {
		Arm             string
		Runs            []runResult
		Rows            []specDiagnosticRow
		FirstDivergence int
	}{arm, runs, rows, first}, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	output := os.Getenv("LANE09_DIAGNOSTIC_OUTPUT")
	if output == "" {
		t.Fatal("diagnostic output path required")
	}
	if err := os.WriteFile(output, data, 0600); err != nil {
		t.Fatal(err)
	}
}
