//go:build linux && !tpu

package main

import (
	"context"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

// TestServeVerifyMatchesDecode checks setVerifyRows: a verification step
// of n rows must give every row the logits, bit for bit, that a 1-row
// step at that position gives. Without it, the step's width changes the
// projection plans and the attention split count, and the logits move.
// Set LLAMA_QWEN3_MODEL_PATH to a bfloat16 Qwen3 checkpoint.
func TestServeVerifyMatchesDecode(t *testing.T) {
	path := os.Getenv("LLAMA_QWEN3_MODEL_PATH")
	if os.Getenv("LLAMA_MEGAKERNEL_NATIVE") != "1" || path == "" {
		t.Skip("native: LLAMA_MEGAKERNEL_NATIVE=1 and LLAMA_QWEN3_MODEL_PATH required")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled without inherited GPU lock: %v", err)
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision, cfg.MaxSeqLen = "bf16", 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	step, err := newTestServeStep(t, eng.dev, eng.memory, eng.weights, eng.mCfg, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer step.close()
	if err := step.setScaleLogits(true); err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	vocab := eng.mCfg.VocabSize
	const prompt = 300

	// differing returns how many logits of an n-row verification on slot 1
	// differ from n 1-row steps on slot 0, after the same prompt on both.
	differing := func(n int) int {
		for slot := range 2 {
			rows := make([]serveRow, prompt)
			for i := range rows {
				rows[i] = serveRow{token: int32(1000 + 7*i), slot: slot, pos: i}
			}
			for len(rows) > 0 {
				k := min(len(rows), step.prefillRows)
				if _, err := step.run(ctx, rows[:k], nil); err != nil {
					t.Fatal(err)
				}
				rows = rows[k:]
			}
		}
		tokens := make([]int32, n)
		for i := range tokens {
			tokens[i] = int32(2000 + 13*i)
		}
		want := make([]float32, n*vocab)
		for i, tok := range tokens {
			if _, err := step.run(ctx, []serveRow{{token: tok, slot: 0, pos: prompt + i}}, []int{0}); err != nil {
				t.Fatal(err)
			}
			if err := step.dev.WithContext(func() error { return step.logits.Slice(0, vocab).CopyToHost(want[i*vocab:][:vocab]) }); err != nil {
				t.Fatal(err)
			}
		}
		rows := make([]serveRow, n)
		outs := make([]int, n)
		for i, tok := range tokens {
			rows[i], outs[i] = serveRow{token: tok, slot: 1, pos: prompt + i}, i
		}
		step.verifying = true
		_, err := step.run(ctx, rows, outs)
		step.verifying = false
		if err != nil {
			t.Fatal(err)
		}
		got := make([]float32, n*vocab)
		if err := step.dev.WithContext(func() error { return step.logits.Slice(0, n*vocab).CopyToHost(got) }); err != nil {
			t.Fatal(err)
		}
		d := 0
		for i := range got {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				d++
			}
		}
		return d
	}
	setRows := func(n int) {
		if err := step.dev.WithContext(func() error { return step.setVerifyRows(n) }); err != nil {
			t.Fatal(err)
		}
	}

	// Without the setting a 4-row verification runs on the width-4 plans
	// and is expected to differ, which shows this test can see the
	// difference it guards against.
	setRows(0)
	t.Logf("without verify rows: 4-row verification differs in %d of %d logits", differing(4), 4*vocab)
	for _, n := range []int{2, 4, 5, 8, 16} {
		setRows(n)
		for _, m := range []int{n, max(1, n-1)} {
			if d := differing(m); d != 0 {
				t.Errorf("verify rows %d: %d-row verification differs from 1-row decode in %d of %d logits", n, m, d, m*vocab)
			}
		}
	}
}

// TestServeVerifyRowsCost measures what setVerifyRows costs 1-row decode,
// at 300 and 1500 positions of context: device spans of interleaved arms
// with verify rows 0 (twice, as an A/A pair) and 16. It only logs. Run it
// with LLAMA_DECODE_FLOOR=1 and LLAMA_QWEN3_MODEL_PATH set.
func TestServeVerifyRowsCost(t *testing.T) {
	path := os.Getenv("LLAMA_QWEN3_MODEL_PATH")
	if os.Getenv("LLAMA_DECODE_FLOOR") == "" || path == "" {
		t.Skip("LLAMA_DECODE_FLOOR or LLAMA_QWEN3_MODEL_PATH is empty")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled without inherited GPU lock: %v", err)
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision, cfg.MaxSeqLen = "bf16", 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	step, err := newTestServeStep(t, eng.dev, eng.memory, eng.weights, eng.mCfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer step.close()
	ctx := context.Background()
	const rounds, launches = 15, 3
	for _, ctxLen := range []int{300, 1500} {
		rows := make([]serveRow, ctxLen)
		for i := range rows {
			rows[i] = serveRow{token: int32(1000 + i%5000), pos: i}
		}
		for len(rows) > 0 {
			k := min(len(rows), step.prefillRows)
			if _, err := step.run(ctx, rows[:k], nil); err != nil {
				t.Fatal(err)
			}
			rows = rows[k:]
		}
		one := []serveRow{{token: 1234, pos: ctxLen}}
		arms := []struct {
			name string
			rows int
			ns   []float64
		}{{"b1", 0, nil}, {"b1-aa", 0, nil}, {"b1-v16", 16, nil}}
		for r := range rounds {
			for k := range arms {
				a := &arms[(k+r)%len(arms)]
				if err := step.dev.WithContext(func() error { return step.setVerifyRows(a.rows) }); err != nil {
					t.Fatal(err)
				}
				a.ns = append(a.ns, float64(graphSpanOutputs(t, step, one, []int{0}, launches))/launches)
			}
		}
		for _, a := range arms {
			t.Logf("ctx %d %-7s device %.1f us/step (range %.1f-%.1f over %d rounds)", ctxLen, a.name, medianOf(a.ns)/1e3, slices.Min(a.ns)/1e3, slices.Max(a.ns)/1e3, rounds)
		}
		for _, k := range []int{1, 2} {
			var rs []float64
			up, down := 0, 0
			for r := range rounds {
				x := arms[k].ns[r] / arms[0].ns[r]
				rs = append(rs, x)
				if x > 1 {
					up++
				} else if x < 1 {
					down++
				}
			}
			t.Logf("ctx %d %s/b1: median %.4f, %d above %d below, sign p %.4f", ctxLen, arms[k].name, medianOf(rs), up, down, signTestP(up, down))
		}
	}
}
