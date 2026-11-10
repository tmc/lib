//go:build linux && !tpu

package main

import (
	"context"
	"fmt"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
)

// serveGreenEnv returns the split LLAMA_SERVE_GREEN_DECODE_SMS asks the
// native green tests for, and skips without it or LLAMA_MODEL_PATH.
func serveGreenEnv(t *testing.T) (string, string) {
	t.Helper()
	path, split := os.Getenv("LLAMA_MODEL_PATH"), os.Getenv("LLAMA_SERVE_GREEN_DECODE_SMS")
	if path == "" || split == "" {
		t.Skip("LLAMA_MODEL_PATH or LLAMA_SERVE_GREEN_DECODE_SMS is empty")
	}
	return path, split
}

// newGreenTestBackend returns a backend over eng with slots slots and the
// green split split, or none if split is empty.
func newGreenTestBackend(t *testing.T, eng *ModelEngine, cfg Config, slots int, split string) *serveBackend {
	t.Helper()
	values := map[string]any{
		"serve.weight_dtype": "bf16", "serve.cublaslt_autotune": false, "serve.max_active": slots,
		"serve.green_decode_sms": split,
	}
	if split != "" && os.Getenv("LLAMA_SERVE_GREEN_IGNORE_COSCHEDULING") == "1" {
		values["serve.green_ignore_coscheduling"] = true
	}
	m, err := servesettings.New(servesettings.Options{Bootstrap: values, Transition: servesettings.ImmediateTransition})
	if err != nil {
		t.Fatal(err)
	}
	cfg.Settings = m
	b, err := newServeBackend(eng, cfg, slots)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(b.Close)
	if (b.green != nil) != (split != "") {
		t.Fatalf("split %q: green contexts open = %v", split, b.green != nil)
	}
	return b
}

// greenPrompt returns a prompt of n tokens that differs with seed.
func greenPrompt(n, seed int) *continuousbatch.State {
	ids := make([]int32, n)
	for i := range ids {
		ids[i] = int32(1000 + 37*seed + i)
	}
	return &continuousbatch.State{PromptTokenIDs: ids}
}

// greenPrefill prefills states on b in prefill-only steps and readies them
// to decode. A green backend's worker runs those steps; on a whole-device
// backend, which carries prompts in decode steps once a sequence is live,
// greenPrefill runs them itself, taking rows from the pending prompts as
// the worker does, so both backends run the same steps.
func greenPrefill(t *testing.T, b *serveBackend, states ...*continuousbatch.State) {
	t.Helper()
	requests := make([]continuousbatch.PrefillRequest, len(states))
	for i, st := range states {
		requests[i] = continuousbatch.PrefillRequest{Context: context.Background(), State: st}
	}
	results := make([]continuousbatch.Result, len(states))
	reported := make(chan int, len(states))
	b.StartPrefill(requests, func(i int, r continuousbatch.Result) {
		results[i] = r
		reported <- i
	})
	for n := 0; n < len(states); {
		if b.green != nil {
			<-reported
			n++
			continue
		}
		select {
		case <-reported:
			n++
			continue
		default:
		}
		b.stepMu.Lock()
		_, _, err := b.runRowsLocked(context.Background(), nil, nil, time.Now(), 0, true)
		b.stepMu.Unlock()
		if err != nil {
			t.Fatal(err)
		}
	}
	for i, r := range results {
		if r.Err != nil {
			t.Fatal(r.Err)
		}
		states[i].Current = r.Token.ID
		states[i].Generated = 1
	}
}

// greenDecode runs one decode step of states on b, appends each state's
// new token to its row of tokens, and returns the step's wall time.
func greenDecode(t *testing.T, b *serveBackend, states []*continuousbatch.State, tokens [][]int32) time.Duration {
	t.Helper()
	start := time.Now()
	rs := b.DecodeBatch(context.Background(), states)
	d := time.Since(start)
	for i, r := range rs {
		if r.Err != nil {
			t.Fatal(r.Err)
		}
		tokens[i] = append(tokens[i], r.Token.ID)
		states[i].Current = r.Token.ID
		states[i].Position++
		states[i].Generated++
	}
	return d
}

const (
	greenDecoders  = 4   // sequences decoding when the long prompt arrives
	greenCtx       = 300 // their prompt length
	greenLong      = 512 // the prompt that arrives mid-stream
	greenWindow    = 48  // decode steps timed per arm
	greenArrive    = 8   // the step before which the long prompt arrives
	greenLongSteps = 16  // decode steps of the long prompt's sequence
)

// greenRun is what one arm of TestServeGreenContextConcurrentPrefillDecode
// observed.
type greenRun struct {
	decoders [][]int32       // tokens of the decoders over the window
	long     []int32         // first token, then greenLongSteps decoded alone
	itl      []time.Duration // decode step wall times over the window
	reported int             // the window step at which the long prompt was reported
}

// greenScenario prefills greenDecoders sequences on b, decodes them for
// greenWindow steps, and, with overlap set, starts prefilling a
// greenLong-token prompt before step greenArrive. Without overlap it
// prefills the long prompt after the window. It then decodes the long
// prompt's sequence alone and releases every sequence.
func greenScenario(t *testing.T, b *serveBackend, overlap bool) greenRun {
	t.Helper()
	decoders := make([]*continuousbatch.State, greenDecoders)
	for i := range decoders {
		decoders[i] = greenPrompt(greenCtx, i)
	}
	greenPrefill(t, b, decoders...)
	long := greenPrompt(greenLong, greenDecoders)
	var run greenRun
	run.decoders = make([][]int32, greenDecoders)
	run.reported = -1
	var first chan continuousbatch.Result
	for step := range greenWindow {
		if overlap && step == greenArrive {
			first = make(chan continuousbatch.Result, 1)
			b.StartPrefill([]continuousbatch.PrefillRequest{{Context: context.Background(), State: long}}, func(_ int, r continuousbatch.Result) { first <- r })
		}
		run.itl = append(run.itl, greenDecode(t, b, decoders, run.decoders))
		if first != nil && run.reported < 0 && len(first) > 0 {
			run.reported = step
		}
	}
	if overlap {
		r := <-first
		if r.Err != nil {
			t.Fatal(r.Err)
		}
		long.Current, long.Generated = r.Token.ID, 1
	} else {
		greenPrefill(t, b, long)
	}
	run.long = []int32{long.Current}
	tokens := [][]int32{nil}
	for range greenLongSteps {
		greenDecode(t, b, []*continuousbatch.State{long}, tokens)
	}
	run.long = append(run.long, tokens[0]...)
	for _, st := range append(decoders, long) {
		b.Release(st)
	}
	return run
}

// TestServeGreenContextConcurrentPrefillDecode checks serving with
// serve.green_decode_sms set to LLAMA_SERVE_GREEN_DECODE_SMS against
// serving on the whole device, then times decode beside a long prefill.
//
// Parity: with no overlap, both backends run the same prefill-only and
// decode-only steps, so the green backend, whose steps run on fewer SMs
// and whose prefill runs on a second lane, must emit the same greedy
// tokens. With overlap, the green backend's decode steps stay decode-only
// while the long prompt is prefilled beside them, so its decoders' tokens
// and the long prompt's tokens must equal its own run without overlap; the
// whole-device backend carries the prompt in its decode steps, which
// changes their shapes, so its overlapped tokens are not compared.
//
// Timing: in 10 ABBA pairs, each arm decodes greenDecoders sequences for
// greenWindow steps and a greenLong-token prompt arrives before step
// greenArrive. It logs each arm's decode step p50 and p99 and the steady
// p50 of the steps before the arrival, and asserts nothing about them.
func TestServeGreenContextConcurrentPrefillDecode(t *testing.T) {
	path, split := serveGreenEnv(t)
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	const slots = greenDecoders + 1
	whole := newGreenTestBackend(t, eng, cfg, slots, "")
	green := newGreenTestBackend(t, eng, cfg, slots, split)

	t.Run("parity", func(t *testing.T) {
		w := greenScenario(t, whole, false)
		g := greenScenario(t, green, false)
		for i := range w.decoders {
			if !slices.Equal(w.decoders[i], g.decoders[i]) {
				t.Errorf("decoder %d: green tokens %v, whole-device %v", i, g.decoders[i], w.decoders[i])
			}
		}
		if !slices.Equal(w.long, g.long) {
			t.Errorf("long prompt: green tokens %v, whole-device %v", g.long, w.long)
		}
		o := greenScenario(t, green, true)
		for i := range g.decoders {
			if !slices.Equal(o.decoders[i], g.decoders[i]) {
				t.Errorf("decoder %d beside the prefill: tokens %v, alone %v", i, o.decoders[i], g.decoders[i])
			}
		}
		if !slices.Equal(o.long, g.long) {
			t.Errorf("long prompt prefilled beside decode: tokens %v, alone %v", o.long, g.long)
		}
		t.Logf("green: long prompt reported %d decode steps after it arrived", o.reported-greenArrive)
	})

	t.Run("itl", func(t *testing.T) {
		const pairs = 10
		var itl [2][]time.Duration
		var steady [2][]time.Duration
		for p := range pairs {
			order := []int{0, 1}
			if p%2 == 1 {
				order = []int{1, 0}
			}
			var worst [2]time.Duration
			for _, arm := range order {
				b := whole
				if arm == 1 {
					b = green
				}
				r := greenScenario(t, b, true)
				itl[arm] = append(itl[arm], r.itl[greenArrive:]...)
				steady[arm] = append(steady[arm], r.itl[:greenArrive]...)
				worst[arm] = slices.Max(r.itl[greenArrive:])
			}
			t.Logf("pair %d: slowest decode step after arrival: whole device %v, green %v", p, worst[0], worst[1])
		}
		for arm, name := range []string{"whole device", fmt.Sprintf("green %s", split)} {
			s := slices.Sorted(slices.Values(itl[arm]))
			p50, p99 := s[len(s)/2], s[(len(s)*99+99)/100-1]
			t.Logf("%s: decode step after arrival p50 %v p99 %v max %v; steady p50 %v (%d steps)",
				name, p50, p99, s[len(s)-1], serveMedian(steady[arm]), len(s))
		}
	})
}
