//go:build linux && !tpu

package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	tilemega "github.com/tmc/lib/nvidia/x/tile/mega"
)

// megaAbortBackend records what the scheduler sees of a serve backend that
// runs decode steps as the megakernel: the errors of its decode steps, and
// for each released request the step it was released after and whether
// its slot was free on return.
type megaAbortBackend struct {
	*serveBackend
	mu       sync.Mutex
	errs     []error
	released map[string]megaRelease
}

type megaRelease struct {
	step uint64
	free bool
}

func (b *megaAbortBackend) DecodeBatch(ctx context.Context, states []*continuousbatch.State) []continuousbatch.Result {
	results := b.serveBackend.DecodeBatch(ctx, states)
	b.mu.Lock()
	for _, r := range results {
		if r.Err != nil {
			b.errs = append(b.errs, r.Err)
		}
	}
	b.mu.Unlock()
	return results
}

func (b *megaAbortBackend) Release(state *continuousbatch.State) {
	seq, ok := state.KV.(serveSequence)
	b.serveBackend.Release(state)
	if !ok {
		return
	}
	r := megaRelease{step: b.stepIDs.Load(), free: !b.holds(seq)}
	b.mu.Lock()
	b.released[state.ID] = r
	b.mu.Unlock()
}

func (b *megaAbortBackend) decodeErrs() []error {
	b.mu.Lock()
	defer b.mu.Unlock()
	return slices.Clone(b.errs)
}

// newMegaAbortServe returns a serve backend of slots slots whose decode
// steps run as the megakernel, logging its steps to logPath, and a
// scheduler on it. It skips unless the native megakernel gate is set.
func newMegaAbortServe(t *testing.T, slots int, logPath string) (*megaAbortBackend, *continuousbatch.Scheduler) {
	t.Helper()
	if os.Getenv("LLAMA_MEGAKERNEL_NATIVE") != "1" {
		t.Skip("native qualification pending: LLAMA_MEGAKERNEL_NATIVE=1 required")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled without inherited GPU lock: %v", err)
	}
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" {
		t.Fatal("LLAMA_MEGAKERNEL_NATIVE=1 requires LLAMA_MODEL_PATH")
	}
	manager, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{
		"serve.megakernel":        true,
		"serve.cublaslt_autotune": false,
		"serve.max_active":        slots,
		"serve.step_log_path":     logPath,
		// Hold the first request until the rest arrive, so that every
		// run prefills them in one step and decodes them together.
		"serve.burst_coalesce_ms": 200.0,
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
	sb, err := newServeBackend(eng, cfg, slots)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(sb.Close)
	if err := sb.setSettings(manager); err != nil {
		t.Fatal(err)
	}
	if sb.step.mega == nil || sb.green != nil || sb.desc != nil {
		t.Fatal("backend does not run decode steps as the megakernel on one context")
	}
	b := &megaAbortBackend{serveBackend: sb, released: make(map[string]megaRelease)}
	sched, err := continuousbatch.New(b, continuousbatch.Config{
		Settings: manager, MaxActive: slots, MaxBatch: slots, MaxQueue: slots, TokenBuffer: 1024,
	})
	if err != nil {
		t.Fatal(err)
	}
	return b, sched
}

// megaAbortPrompt returns n pseudo-random token IDs for request i.
func megaAbortPrompt(i, n int) []int32 {
	ids := make([]int32, n)
	x := uint32(i)*2654435761 + 7
	for j := range ids {
		x = x*1664525 + 1013904223
		ids[j] = int32(1000 + x%30000)
	}
	return ids
}

// readMegaStepLog flushes b's step log and returns its records by step.
func readMegaStepLog(t *testing.T, b *serveBackend, path string) map[uint64]serveStepRecord {
	t.Helper()
	b.stepMu.Lock()
	err := b.step.stepLog.flush()
	b.stepMu.Unlock()
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	records := make(map[uint64]serveStepRecord)
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 4096), 1<<20)
	for sc.Scan() {
		var r serveStepRecord
		if err := json.Unmarshal(sc.Bytes(), &r); err != nil {
			t.Fatal(err)
		}
		records[r.StepID] = r
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	return records
}

// TestServeMegakernelRowCancelLeavesBatchRunning cancels one request of a
// batch of m while its megakernel step runs, for m of 4 and 8. Only the
// batch owner may stop a running step, so the abort word must stay clear,
// the step must run its full span, the other requests' tokens must equal
// those of the same batch run uncancelled, and the cancelled request's
// slot must be free before the next step.
func TestServeMegakernelRowCancelLeavesBatchRunning(t *testing.T) {
	for _, m := range []int{4, 8} {
		t.Run(fmt.Sprintf("m=%d", m), func(t *testing.T) {
			logPath := filepath.Join(t.TempDir(), "steps.jsonl")
			b, sched := newMegaAbortServe(t, m, logPath)
			defer sched.Close()
			const (
				newTokens = 32
				cancelAt  = 8 // tokens the cancelled request receives first
				victim    = 1
			)
			type run struct {
				tokens     [][]int32
				first      uint64 // the run's first step
				last       uint64 // and its last
				cancelStep uint64 // the step the cancel landed in
				midKernel  bool   // CTA 0 passed more barriers after the cancel
				sawAbort   bool   // the abort word was nonzero during that step
			}
			abortWord := b.step.mega.abort.HostSlice()
			generate := func(cancel bool) run {
				t.Helper()
				ctx, stop := context.WithTimeout(context.Background(), 2*time.Minute)
				defer stop()
				r := run{tokens: make([][]int32, m), first: b.stepIDs.Load() + 1}
				resps := make([]*continuousbatch.Response, m)
				for i := range m {
					resp, err := sched.Submit(ctx, continuousbatch.Request{
						ID: fmt.Sprintf("row%d", i), PromptTokenIDs: megaAbortPrompt(i, 24+i),
						MaxTokens: newTokens, MinTokens: newTokens,
					})
					if err != nil {
						t.Fatal(err)
					}
					resps[i] = resp
				}
				armed := make(chan struct{})
				var wg sync.WaitGroup
				doneErrs := make([]error, m)
				for i, resp := range resps {
					wg.Go(func() {
						for tok := range resp.Tokens {
							r.tokens[i] = append(r.tokens[i], tok.ID)
							if cancel && i == victim && len(r.tokens[i]) == cancelAt {
								close(armed)
							}
						}
						doneErrs[i] = <-resp.Done
					})
				}
				if cancel {
					select {
					case <-armed:
					case <-ctx.Done():
						t.Fatal("victim never reached its cancel point")
					}
					// Cancel as CTA 0 reaches its first barriers, so the
					// rest of the step runs after the cancel.
					cta0 := &abortWord[serveMegaAbortCTA0]
					var bar uint32
					for {
						bar = atomic.LoadUint32(cta0)
						if bar >= 1 && bar <= 4 {
							break
						}
						if ctx.Err() != nil {
							t.Fatal("no megakernel step started after the cancel point")
						}
					}
					r.cancelStep = b.stepIDs.Load()
					resps[victim].Cancel()
					for {
						v := atomic.LoadUint32(cta0)
						if v == 0 {
							break // takeAbort cleared the record: the step ended
						}
						if v > bar {
							r.midKernel = true
						}
						if atomic.LoadUint32(&abortWord[0]) != 0 {
							r.sawAbort = true
						}
					}
				}
				wg.Wait()
				for i, err := range doneErrs {
					switch {
					case cancel && i == victim:
						if !errors.Is(err, context.Canceled) {
							t.Errorf("cancelled request ended with %v, want context.Canceled", err)
						}
					case err != nil:
						t.Errorf("request %d: %v", i, err)
					}
				}
				r.last = b.stepIDs.Load()
				return r
			}

			base := generate(false)
			got := generate(true)
			if errs := b.decodeErrs(); len(errs) > 0 {
				t.Fatalf("decode steps failed: %v", errs)
			}
			if !got.midKernel {
				t.Fatalf("the cancel in step %d did not land while the kernel ran", got.cancelStep)
			}
			if got.sawAbort {
				t.Errorf("a single request's cancel stored the abort word in step %d", got.cancelStep)
			}
			for i := range m {
				switch {
				case i == victim:
					if n := len(got.tokens[i]); n < cancelAt || !slices.Equal(got.tokens[i], base.tokens[i][:n]) {
						t.Errorf("cancelled request tokens %v, uncancelled %v", got.tokens[i], base.tokens[i])
					}
				case !slices.Equal(got.tokens[i], base.tokens[i]):
					t.Errorf("request %d tokens %v, uncancelled %v", i, got.tokens[i], base.tokens[i])
				}
			}
			b.mu.Lock()
			rel, ok := b.released[fmt.Sprintf("row%d", victim)]
			b.mu.Unlock()
			if !ok || !rel.free || rel.step > got.cancelStep {
				t.Errorf("cancelled request released %+v (found %v), want its slot free before step %d", rel, ok, got.cancelStep+1)
			}

			records := readMegaStepLog(t, b.serveBackend, logPath)
			var spans []float64
			for id := base.first; id <= base.last; id++ {
				if r, ok := records[id]; ok && r.DecodeRows == m && r.PromptRows == 0 {
					spans = append(spans, r.GPUMs)
				}
			}
			if len(spans) < newTokens/2 {
				t.Fatalf("uncancelled run logged %d decode steps of %d rows", len(spans), m)
			}
			slices.Sort(spans)
			median := spans[len(spans)/2]
			cut, ok := records[got.cancelStep]
			if !ok || cut.DecodeRows != m {
				t.Fatalf("step %d of the cancel: %+v (logged %v), want %d decode rows", got.cancelStep, cut, ok, m)
			}
			// A step stopped by an abort near its first barriers would
			// span a few percent of a full one; device spans of full
			// steps vary by about 15%.
			if cut.GPUMs < 0.5*median {
				t.Errorf("step %d of the cancel spans %.3f ms on the device, uncancelled median %.3f ms", got.cancelStep, cut.GPUMs, median)
			}
			if next, ok := records[got.cancelStep+1]; !ok || next.DecodeRows != m-1 || slices.Contains(next.DecodeReqIDs, fmt.Sprintf("row%d", victim)) {
				t.Errorf("step after the cancel: %d decode rows %v (logged %v), want %d without the cancelled request", next.DecodeRows, next.DecodeReqIDs, ok, m-1)
			}
			t.Logf("m=%d: cancel in step %d; device span %.3f ms, uncancelled median %.3f ms over %d steps", m, got.cancelStep, cut.GPUMs, median, len(spans))
		})
	}
}

// TestServeMegakernelShutdownAbortsStep closes the scheduler while a
// megakernel decode step is held at its first grid barrier with a 30 s
// barrier budget. Shutdown is the batch owner, so closing must store
// AbortHostRequest and return without waiting out the step.
func TestServeMegakernelShutdownAbortsStep(t *testing.T) {
	const (
		m      = 4
		budget = 30 * time.Second
	)
	b, sched := newMegaAbortServe(t, m, filepath.Join(t.TempDir(), "steps.jsonl"))
	closed := false
	defer func() {
		if !closed {
			sched.Close()
		}
	}()
	mega := b.step.mega
	ctx, stop := context.WithTimeout(context.Background(), 2*time.Minute)
	defer stop()
	var wg sync.WaitGroup
	started := make(chan struct{}, m)
	for i := range m {
		resp, err := sched.Submit(ctx, continuousbatch.Request{
			ID: fmt.Sprintf("row%d", i), PromptTokenIDs: megaAbortPrompt(i, 24+i), MaxTokens: 1000, MinTokens: 1000,
		})
		if err != nil {
			t.Fatal(err)
		}
		wg.Go(func() {
			n := 0
			for range resp.Tokens {
				if n++; n == 4 {
					started <- struct{}{}
				}
			}
			<-resp.Done
		})
	}
	for range m {
		select {
		case <-started:
		case <-ctx.Done():
			t.Fatal("requests did not start decoding")
		}
	}

	// Between steps, make the next one wait at its first barrier: a ready
	// count already past the grid never completes a barrier, so every CTA
	// waits out the budget. The budget is a launch argument, so drop the
	// captured graphs with it.
	b.stepMu.Lock()
	mega.syncBudgetNs = uint64(budget)
	b.step.resetCapturedGraphs()
	err := b.step.dev.WithContext(func() error { return mega.readyEpoch.CopyFromHost([]uint64{1 << 20}) })
	b.stepMu.Unlock()
	defer func() {
		b.stepMu.Lock()
		mega.syncBudgetNs = serveMegaSyncBudget
		b.step.resetCapturedGraphs()
		b.stepMu.Unlock()
	}()
	if err != nil {
		t.Fatal(err)
	}
	cta0 := &mega.abort.HostSlice()[serveMegaAbortCTA0]
	for atomic.LoadUint32(cta0) == 0 {
		if ctx.Err() != nil {
			t.Fatal("no megakernel step reached a barrier")
		}
	}
	time.Sleep(100 * time.Millisecond)
	if atomic.LoadUint32(cta0) != 1 {
		t.Fatalf("CTA 0 at barrier %d, want it held at barrier 1", atomic.LoadUint32(cta0))
	}

	t0 := time.Now()
	sched.Close()
	elapsed := time.Since(t0)
	closed = true
	wg.Wait()
	if elapsed > budget/6 {
		t.Errorf("Close took %v with a step held for %v", elapsed, budget)
	}
	var cause *serveMegaAbortError
	errs := b.decodeErrs()
	for _, err := range errs {
		if errors.As(err, &cause) {
			break
		}
	}
	if cause == nil || cause.Cause != tilemega.AbortHostRequest {
		t.Fatalf("decode errors %v, want the held step to stop with AbortHostRequest (%d)", errs, tilemega.AbortHostRequest)
	}
	t.Logf("Close returned in %v; step stopped with %v", elapsed, cause)
}
