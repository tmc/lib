//go:build linux && !tpu

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
)

func TestServeSpecLayout(t *testing.T) {
	s := &serveStep{serveShared: serveShared{maxRows: 512, slots: 1}, tiled: true, verifying: true, hostIO: make([]int32, 7*512)}
	s.cfg.VocabSize, s.cfg.MaxSeqLen = 256, 32
	rows := []serveRow{{token: 1, slot: 0, pos: 4}, {token: 2, slot: 0, pos: 5}, {token: 3, slot: 0, pos: 6}, {token: 4, slot: 0, pos: 7}}
	sh, err := s.layout(rows, []int{0, 1, 2, 3})
	if err != nil || sh.tiles || sh.singles != 4 || sh.outputs != 4 {
		t.Fatalf("verify layout = %+v, %v", sh, err)
	}
	rows[1].pos = rows[0].pos
	if _, err := s.layout(rows, []int{0, 1, 2, 3}); err == nil {
		t.Fatal("accepted overlapping KV writes")
	}
}

// This is a native qualification gate, not a host simulation. An explicit
// hardware run must provide a real checkpoint; missing assets fail that run.
func TestServeSpecNgramGreedyParity(t *testing.T) {
	if os.Getenv("LIB_CUDA_HARDWARE_TEST") != "1" {
		t.Skip("set LIB_CUDA_HARDWARE_TEST=1 for native qualification")
	}
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" {
		t.Fatal("LLAMA_MODEL_PATH is required for native ngram parity")
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision, cfg.MaxSeqLen = "bf16", 2048
	if os.Getenv("LLAMA_SERVE_DTYPE") == "fp8" {
		cfg.Precision = "fp8"
	}
	engine, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	prompts := []string{
		"Summarize these sentences: The red fox walks home. The red fox walks home again. The red fox walks home every evening. Summary:",
		"Edit this code to add error checks. Keep unchanged lines verbatim:\nfunc copyAll(dst io.Writer, src io.Reader) error {\n _, err := io.Copy(dst, src)\n return err\n}\nEdited code:\n",
		"User: Repeat the phrase 'the small blue boat' ten times.\nAssistant: the small blue boat",
		"User: Say OK and end your answer.\nAssistant: OK",
	}
	var reference [][]int32
	var referenceRanks []map[int]specTokenRanking
	for _, k := range []int{0, 3} {
		manager, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"serve.spec_ngram": k, "serve.cublaslt_autotune": false, "serve.max_active": 1, "serve.weight_dtype": cfg.Precision}})
		if err != nil {
			t.Fatal(err)
		}
		serverCfg := cfg
		serverCfg.Settings = manager
		backend, err := newServeBackend(engine, serverCfg, 1)
		if err != nil {
			t.Fatal(err)
		}
		if backend.step.fp8 {
			if err := backend.step.setScaleLogits(true); err != nil {
				backend.Close()
				t.Fatal(err)
			}
			// Scaling changes the captured FP8 epilogue, so restore the
			// startup decode frontier before asserting graph replay.
			if err := backend.step.dev.WithContext(func() error {
				for _, shape := range fp8DecodeWarmShapes() {
					if _, err := backend.step.graph(shape); err != nil {
						return err
					}
				}
				return nil
			}); err != nil {
				backend.Close()
				t.Fatal(err)
			}
		}
		if err := backend.setSettings(manager); err != nil {
			backend.Close()
			t.Fatal(err)
		}
		logPath := filepath.Join(t.TempDir(), "steps.jsonl")
		if err := backend.step.setStepLog(logPath); err != nil {
			backend.Close()
			t.Fatal(err)
		}
		observed := &specParityBackend{serveBackend: backend}
		scheduler, err := continuousbatch.New(observed, continuousbatch.Config{MaxActive: 1, MaxQueue: 4, MaxBatch: 1, TokenBuffer: 256, PrefillWorkers: 1})
		if err != nil {
			backend.Close()
			t.Fatal(err)
		}
		for i, prompt := range prompts {
			if k > 0 && i == 1 {
				// Graph-affecting live transitions replace the graph map even
				// when full pre-capture is off. The verify set must survive.
				backend.stepMu.Lock()
				err := backend.warmSettings(context.Background(), manager.Snapshot())
				backend.stepMu.Unlock()
				shapes, preserve := plannedWarmShapes(manager.Snapshot(), backend.step.fp8, backend.step.tiled, 1, false)
				t.Logf("re-warm verification graphs: managed=%v planned_count=%d shapes=%+v preserve=%v actual_count=%d", backend.step.managed, len(shapes), shapes, preserve, backend.step.warmStats.GraphCount)
				if err != nil || !backend.step.managed || preserve || backend.step.warmStats.GraphCount != len(shapes) {
					scheduler.Close()
					backend.Close()
					t.Fatalf("re-warm verification graphs: count=%d err=%v", backend.step.warmStats.GraphCount, err)
				}
			}
			ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
			minimum := 96
			if i == len(prompts)-1 {
				minimum = 0
			}
			stream, err := scheduler.Submit(ctx, continuousbatch.Request{ID: prompt[:8], Prompt: prompt, MaxTokens: 96, MinTokens: minimum})
			if err != nil {
				cancel()
				scheduler.Close()
				backend.Close()
				t.Fatal(err)
			}
			var ids []int32
			for token := range stream.Tokens {
				ids = append(ids, token.ID)
			}
			err = <-stream.Done
			cancel()
			if err != nil {
				scheduler.Close()
				backend.Close()
				t.Fatal(err)
			}
			if minimum == 0 {
				t.Logf("EOS arm K=%d min_tokens=0 generated=%d eos_observed=%v", k, len(ids), len(ids) > 0 && backend.cfg.IsEOS(ids[len(ids)-1]))
			}
			observed.mu.Lock()
			ranks := observed.rankings[prompt[:8]]
			observed.mu.Unlock()
			if k == 0 {
				reference = append(reference, ids)
				referenceRanks = append(referenceRanks, ranks)
			} else {
				first, compareErr := specFirstDivergence(reference[i], ids, referenceRanks[i], ranks)
				if compareErr != nil {
					scheduler.Close()
					backend.Close()
					t.Fatalf("prompt %d parity: %v", i, compareErr)
				}
				if first >= 0 {
					t.Logf("prompt %d first_divergence=%d serial=%+v speculative=%+v; near-tie, suffix not compared", i, first, referenceRanks[i][first], ranks[first])
				}
			}
		}
		if err := scheduler.Close(); err != nil {
			t.Fatal(err)
		}
		backend.Close()
		if k != 0 {
			data, err := os.ReadFile(logPath)
			if err != nil {
				t.Fatal(err)
			}
			var drafted, accepted, emitted, steps int
			dec := json.NewDecoder(bytes.NewReader(data))
			for {
				var rec serveStepRecord
				if err := dec.Decode(&rec); err == io.EOF {
					break
				} else if err != nil {
					t.Fatal(err)
				}
				if rec.DecodeRows == 0 {
					continue
				}
				steps++
				emitted += len(rec.EmittedTokens)
				if rec.Speculation != nil {
					if rec.GraphOrEager != "graph_hit" || rec.HostPhases.GraphCaptureUs != 0 || rec.HasTiles {
						t.Errorf("verification did not replay a prepared singleton graph: %+v", rec)
					}
					drafted += rec.Speculation.DraftedTokens
					accepted += rec.Speculation.AcceptedTokens
				}
			}
			if drafted == 0 || steps == 0 {
				t.Fatal("no speculative verification executed")
			}
			rate := float64(emitted) / float64(steps)
			t.Logf("drafted=%d accepted=%d acceptance_rate=%.6f tokens_per_step=%.6f", drafted, accepted, float64(accepted)/float64(drafted), rate)
			if rate <= 1.5 {
				t.Errorf("tokens_per_step=%f, want >1.5", rate)
			}
		}
	}
}

func TestServeSpecRejectsDescriptorStartup(t *testing.T) {
	manager, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"serve.spec_ngram": 3}})
	if err != nil {
		t.Fatal(err)
	}
	b := &serveBackend{step: &serveStep{runtimeSnapshot: manager.Snapshot()}}
	if err := b.initDescriptors(serveDescriptorOptions{enabled: true}, ""); err == nil {
		t.Fatal("started speculative descriptor replay without acceptance metadata")
	}
	if b.desc != nil {
		t.Fatal("installed refused descriptor planner")
	}
}
