//go:build linux && !tpu

package main

import (
	"context"
	"errors"
	"math"
	"os"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
)

// TestServePrefillCancelLeavesAtStepBoundary cancels one of three prompts
// after its first prefill chunk, while the other two decode in steps that
// would otherwise carry the rest of its rows. The cancelled prompt must
// get no more rows, report its context's error and free its slot, and the
// other two must decode exactly as they do beside it uncancelled.
func TestServePrefillCancelLeavesAtStepBoundary(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" {
		t.Skip("LLAMA_MODEL_PATH is empty")
	}
	const (
		slots       = 4
		shortLen    = 100
		longLen     = 700
		promptRows  = 64 // prompt rows per mixed step, so the long prompt spans several
		decodeSteps = 12
	)
	manager, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{
		"serve.cublaslt_autotune":    false,
		"serve.max_active":           slots,
		"serve.prompt_rows_per_step": promptRows,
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
	b, err := newServeBackend(eng, cfg, slots)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	if err := b.setSettings(manager); err != nil {
		t.Fatal(err)
	}
	// A no-op for BF16; logit reads must follow it (TestLogitReadsAreScaled).
	if err := b.step.setScaleLogits(true); err != nil {
		t.Fatal(err)
	}
	if b.green != nil || b.desc != nil {
		t.Fatal("test needs mixed steps on one context without descriptors")
	}
	vocab := eng.mCfg.VocabSize

	prompt := func(seed, n int) []int32 {
		ids := make([]int32, n)
		x := uint32(seed)*2654435761 + 1
		for i := range ids {
			x = x*1664525 + 1013904223
			ids[i] = int32(1000 + x%30000)
		}
		return ids
	}
	prompts := [][]int32{prompt(1, shortLen), prompt(2, shortLen), prompt(3, longLen)}
	const long = 2 // the prompt the cancelled run cancels

	type run struct {
		tokens [2][]int32   // the short prompts' first and decoded tokens
		logits [2][]float32 // their logits in each decode step
		// longRows is the long prompt's rows computed after the first
		// step, longFull whether it computed all of them, and longErr
		// what it reported.
		longRows int
		longFull bool
		longErr  error
		longDone bool
	}
	generate := func(cancelLong bool) run {
		t.Helper()
		var (
			mu      sync.Mutex
			results = make([]*continuousbatch.Result, len(prompts))
		)
		states := make([]*continuousbatch.State, len(prompts))
		requests := make([]continuousbatch.PrefillRequest, len(prompts))
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		for i, ids := range prompts {
			states[i] = &continuousbatch.State{ID: string(rune('A' + i)), PromptTokenIDs: ids, Limit: decodeSteps + 1}
			requests[i] = continuousbatch.PrefillRequest{Context: context.Background(), State: states[i]}
		}
		requests[long].Context = ctx

		// Hold the step lock so the drain StartPrefill starts waits, and run
		// the first, prefill-only step here.
		b.stepMu.Lock()
		b.StartPrefill(requests, func(i int, r continuousbatch.Result) {
			mu.Lock()
			results[i] = &r
			mu.Unlock()
		})
		_, _, err := b.runLocked(context.Background(), nil, nil, time.Now(), 0)
		b.mu.Lock()
		var pLong *servePrompt
		if len(b.pending) == 1 && b.pending[0].state == states[long] {
			pLong = b.pending[0]
		}
		b.mu.Unlock()
		b.stepMu.Unlock()
		if err != nil {
			t.Fatalf("first step: %v", err)
		}
		mu.Lock()
		for i := range long {
			if results[i] == nil || results[i].Err != nil {
				t.Fatalf("prompt %d after the first step: %+v", i, results[i])
			}
		}
		mu.Unlock()
		if pLong == nil || pLong.next == 0 || pLong.next == len(pLong.tokens) {
			t.Fatal("the first step did not leave the long prompt partly prefilled")
		}
		atCancel := pLong.next
		if cancelLong {
			cancel()
		}

		var r run
		decode := states[:long]
		for i, st := range decode {
			st.Current = results[i].Token.ID
			r.tokens[i] = append(r.tokens[i], st.Current)
		}
		for range decodeSteps {
			res := b.DecodeBatch(context.Background(), decode)
			for i, x := range res {
				if x.Err != nil {
					t.Fatalf("decode %s: %v", decode[i].ID, x.Err)
				}
			}
			host := make([]float32, len(decode)*vocab)
			if err := b.step.dev.WithContext(func() error {
				return b.step.logits.Slice(0, len(host)).CopyToHost(host)
			}); err != nil {
				t.Fatal(err)
			}
			for i, st := range decode {
				st.Current = res[i].Token.ID
				st.Position++
				r.tokens[i] = append(r.tokens[i], st.Current)
				r.logits[i] = append(r.logits[i], host[i*vocab:(i+1)*vocab]...)
			}
		}
		b.mu.Lock()
		r.longRows = pLong.next - atCancel
		r.longFull = pLong.next == len(pLong.tokens)
		pendingLeft := len(b.pending)
		held := slots - len(b.free)
		b.mu.Unlock()
		mu.Lock()
		if lr := results[long]; lr != nil {
			r.longDone, r.longErr = true, lr.Err
		}
		mu.Unlock()
		if pendingLeft != 0 {
			t.Errorf("%d prompts still pending after %d decode steps", pendingLeft, decodeSteps)
		}
		if cancelLong {
			// Only the two decoding sequences hold slots: the cancelled
			// prompt's was freed when it left.
			if held != long || b.holds(pLong.seq) {
				t.Errorf("cancelled prompt left %d slots held, want %d; holds its slot: %v", held, long, b.holds(pLong.seq))
			}
		}
		for _, st := range states {
			b.Release(st)
		}
		return r
	}

	// maxDiff returns the largest logit difference between a and b and its
	// index, or -1 if they are bit-equal.
	maxDiff := func(a, b []float32) (float64, int) {
		diff, at := 0.0, -1
		for j := range a {
			if math.Float32bits(a[j]) != math.Float32bits(b[j]) {
				if d := math.Abs(float64(a[j] - b[j])); at < 0 || d > diff {
					diff, at = d, j
				}
			}
		}
		return diff, at
	}

	base := generate(false)
	if !base.longDone || base.longErr != nil || !base.longFull || base.longRows == 0 {
		t.Fatalf("uncancelled long prompt: done %v, err %v, all rows %v, rows after the first step %d", base.longDone, base.longErr, base.longFull, base.longRows)
	}
	// A second uncancelled run must match the first bit for bit, or the
	// comparisons below would measure run-to-run noise.
	again := generate(false)
	for i := range again.logits {
		if d, at := maxDiff(again.logits[i], base.logits[i]); at >= 0 {
			t.Fatalf("uncancelled runs differ: prompt %d max |diff| %g at step %d", i, d, at/vocab)
		}
	}
	got := generate(true)
	if !got.longDone || !errors.Is(got.longErr, context.Canceled) {
		t.Errorf("cancelled long prompt reported done %v, err %v; want context.Canceled", got.longDone, got.longErr)
	}
	if got.longRows != 0 {
		t.Errorf("cancelled long prompt got %d prefill rows after the cancel, want 0 (uncancelled: %d)", got.longRows, base.longRows)
	}
	// The cancel takes the long prompt's rows out of the mixed steps, and a
	// step of fewer rows runs other GEMM shapes, so the logits are not
	// bit-equal to the uncancelled run's; bound the difference. The prompts
	// are random tokens, so a step can be a near tie that this difference
	// flips, and the runs then part. A prompt may part only at a step whose
	// uncancelled top-two margin is within twice that step's difference,
	// and one prompt must decode the same tokens throughout.
	const bound = 0.25
	same := 0
	for i := range got.tokens {
		if got.tokens[i][0] != base.tokens[i][0] {
			t.Errorf("prompt %d first token %d, uncancelled %d", i, got.tokens[i][0], base.tokens[i][0])
			continue
		}
		// Step s reads token s and its logits pick token s+1.
		steps := len(base.logits[i]) / vocab
		rows := steps
		for s := range steps {
			if got.tokens[i][s+1] != base.tokens[i][s+1] {
				rows = s + 1
				break
			}
		}
		if d, at := maxDiff(got.logits[i][:rows*vocab], base.logits[i][:rows*vocab]); d > bound {
			t.Errorf("prompt %d logits differ from the uncancelled run by %g at step %d vocab %d", i, d, at/vocab, at%vocab)
		} else {
			t.Logf("prompt %d: max logit |diff| from the uncancelled run %g over %d of %d steps", i, d, rows, steps)
		}
		if rows == steps && got.tokens[i][steps] == base.tokens[i][steps] {
			same++
			continue
		}
		s := rows - 1
		row := base.logits[i][s*vocab : (s+1)*vocab]
		m := topMargin(row)
		d, _ := maxDiff(got.logits[i][s*vocab:(s+1)*vocab], row)
		if m > 2*d {
			t.Errorf("prompt %d tokens %v, uncancelled %v: step %d top-two margin %g exceeds twice its logit difference %g",
				i, got.tokens[i], base.tokens[i], s, m, d)
		} else {
			t.Logf("prompt %d parts at step %d, a near tie: top-two margin %g, logit difference %g", i, s, m, d)
		}
	}
	if same == 0 {
		t.Errorf("no prompt decoded the same %d tokens as uncancelled", decodeSteps+1)
	}
	t.Logf("long prompt rows after the first step: uncancelled %d, cancelled %d", base.longRows, got.longRows)
}

// topMargin returns the difference between the largest and second-largest
// of logits.
func topMargin(logits []float32) float64 {
	first, second := math.Inf(-1), math.Inf(-1)
	for _, v := range logits {
		switch x := float64(v); {
		case x > first:
			first, second = x, first
		case x > second:
			second = x
		}
	}
	return first - second
}
