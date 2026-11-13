//go:build linux && !tpu

package main

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"unsafe"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/parity"
)

// readServeReference reads testdata/serve_parity_llama32_1b.json: greedy
// continuations of fixed prompts from transformers, in bfloat16 and
// float32, and a WikiText-2 prefix with reference perplexities.
func readServeReference(t *testing.T) *parity.HFGreedy {
	t.Helper()
	f, err := os.Open("testdata/serve_parity_llama32_1b.json")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	ref, err := parity.ReadHFGreedy(f)
	if err != nil {
		t.Fatal(err)
	}
	return ref
}

func commonPrefix(a, b []int32) int {
	n := 0
	for n < len(a) && n < len(b) && a[n] == b[n] {
		n++
	}
	return n
}

// serveParityGenerator starts a bfloat16 (or, with LLAMA_SERVE_DTYPE=fp8,
// fp8) serving backend for the reference prompts and returns the reference
// and a function generating prompt i's greedy continuation.
func serveParityGenerator(t *testing.T) (*parity.HFGreedy, func(i int) ([]int32, error)) {
	t.Helper()
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" {
		t.Skip("LLAMA_MODEL_PATH is empty")
	}
	ref := readServeReference(t)
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	if strings.EqualFold(os.Getenv("LLAMA_SERVE_DTYPE"), "fp8") {
		cfg.Precision = "fp8"
	}
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	backend, err := newTestServeBackend(t, eng, cfg, len(ref.Prompts))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { backend.Close() })
	sched, err := continuousbatch.New(backend, continuousbatch.Config{MaxActive: len(ref.Prompts), MaxQueue: len(ref.Prompts), TokenBuffer: ref.NewTokens + 1})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { sched.Close() })
	return ref, func(i int) ([]int32, error) {
		p := ref.Prompts[i]
		resp, err := sched.Submit(context.Background(), continuousbatch.Request{ID: fmt.Sprint("p", i), PromptTokenIDs: p.IDs, MaxTokens: ref.NewTokens, MinTokens: ref.NewTokens})
		if err != nil {
			return nil, err
		}
		var ids []int32
		for tok := range resp.Tokens {
			ids = append(ids, tok.ID)
		}
		return ids, <-resp.Done
	}
}

// serveGenerateAll generates every reference prompt at once, as a batch.
func serveGenerateAll(n int, generate func(int) ([]int32, error)) ([][]int32, error) {
	out := make([][]int32, n)
	errs := make([]error, n)
	var wg sync.WaitGroup
	for i := range n {
		wg.Add(1)
		go func() {
			defer wg.Done()
			out[i], errs[i] = generate(i)
		}()
	}
	wg.Wait()
	for i, err := range errs {
		if err != nil {
			return nil, fmt.Errorf("prompt %d: %w", i, err)
		}
	}
	return out, nil
}

// TestServeGreedyParity generates the reference prompts on the bfloat16
// serving backend, all at once and then one at a time, and compares the
// tokens with transformers' float32 run. Precision alone moves a greedy
// choice between near-tied logits: transformers' own bfloat16 run leaves the
// float32 one where its top two logits differ by 0.054 and 0.009. So a run
// may diverge from the reference only where the reference's margin is below
// serveTieMargin; elsewhere a divergence is a defect.
const serveTieMargin = 0.1

func TestServeGreedyParity(t *testing.T) {
	ref, generate := serveParityGenerator(t)
	batched, err := serveGenerateAll(len(ref.Prompts), generate)
	if err != nil {
		t.Fatal(err)
	}
	serial := make([][]int32, len(ref.Prompts))
	for i := range ref.Prompts {
		if serial[i], err = generate(i); err != nil {
			t.Fatalf("prompt %d serial: %v", i, err)
		}
	}

	for i, p := range ref.Prompts {
		for _, run := range []struct {
			name string
			ids  []int32
		}{{"batched", batched[i]}, {"serial", serial[i]}} {
			if len(run.ids) != ref.NewTokens {
				t.Errorf("prompt %d %s: %d tokens, want %d", i, run.name, len(run.ids), ref.NewTokens)
			}
			d := commonPrefix(run.ids, p.Float32)
			t.Logf("prompt %d (%d tokens) %s: agrees with float32 for %d, bfloat16 for %d; transformers bfloat16 agrees with float32 for %d",
				i, len(p.IDs), run.name, d, commonPrefix(run.ids, p.BFloat16), commonPrefix(p.BFloat16, p.Float32))
			if d < len(run.ids) && d < len(p.Float32Margin) && p.Float32Margin[d] >= serveTieMargin {
				t.Errorf("prompt %d %s: diverges at token %d, where the reference margin is %.4f", i, run.name, d, p.Float32Margin[d])
			}
		}
	}
}

// TestServeParityFloor measures the token-parity A/A floor of the batched
// serving backend: it generates every reference prompt at once
// $LLAMA_PARITY_FLOOR_RUNS times, compares the runs in disjoint pairs, and
// then judges one serial pass and each run's first divergence from the
// float32 reference against it. With $LLAMA_PARITY_FLOOR_OUT set it writes
// the floor there as JSON.
func TestServeParityFloor(t *testing.T) {
	runs, _ := strconv.Atoi(os.Getenv("LLAMA_PARITY_FLOOR_RUNS"))
	if runs < 2 {
		t.Skip("LLAMA_PARITY_FLOOR_RUNS is not at least 2")
	}
	ref, generate := serveParityGenerator(t)
	var all [][][]int32
	floor, err := parity.MeasureFloor(func() ([][]int32, error) {
		r, err := serveGenerateAll(len(ref.Prompts), generate)
		all = append(all, r)
		return r, err
	}, runs)
	if err != nil {
		t.Fatal(err)
	}
	t.Log(floor)
	if out := os.Getenv("LLAMA_PARITY_FLOOR_OUT"); out != "" {
		data, err := json.MarshalIndent(floor, "", "\t")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(out, append(data, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	serial := make([][]int32, len(ref.Prompts))
	for i := range ref.Prompts {
		if serial[i], err = generate(i); err != nil {
			t.Fatalf("prompt %d serial: %v", i, err)
		}
	}
	exact, err := parity.Exact(all[0], serial, floor)
	if err != nil {
		t.Fatal(err)
	}
	t.Log("batched against serial:", exact)
	if exact.Verdict == parity.Fail {
		t.Errorf("serial generation differs from batched beyond the floor: %v", exact)
	}
	verdicts := map[parity.Verdict]int{}
	for _, run := range all {
		for i := range ref.Prompts {
			p := &ref.Prompts[i]
			got := make(parity.Stream, len(run[i]))
			for j, tok := range run[i] {
				got[j] = parity.Step{Token: tok}
			}
			d, err := parity.FirstDivergence(p.Float32Stream(), got, serveTieMargin)
			if err != nil {
				t.Fatal(err)
			}
			verdicts[d.Verdict]++
			if d.Verdict == parity.Fail {
				t.Errorf("prompt %d: %v", i, d)
			}
		}
	}
	t.Logf("first divergence from float32 over %d runs of %d prompts: %v", len(all), len(ref.Prompts), verdicts)
}

// serveLogitTolerance bounds the difference between the bfloat16 serving
// step's logits and transformers' float32 ones at the reference's largest
// logits. Computing in bfloat16 leaves differences of up to 0.106 on the L4
// (0.070 with split attention); the tolerance is twice the smaller. Scaling
// the prompt rows' attention by 0.9 moves every prompt's logits by 0.19 to
// 1.77. In fp8 mode TestServeLogits logs the maximum logit difference for
// diagnostics while TestServeFP8Perplexity gates numeric quality against the
// independent vLLM fp8 and bfloat16 perplexity oracles.
const serveLogitTolerance = 0.14

// TestServeLogits compares the serving step's logits with transformers'
// float32 ones at each reference prompt's last position, which prefill
// computes, and at the next position, which a decode step computes.
// Greedy tokens agree through small errors that logits show: scaling the
// prompt rows' attention by 0.9 keeps every greedy token.
func TestServeLogits(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" {
		t.Skip("LLAMA_MODEL_PATH is empty")
	}
	ref := readServeReference(t)
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	if strings.EqualFold(os.Getenv("LLAMA_SERVE_DTYPE"), "fp8") {
		cfg.Precision = "fp8"
	}
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	step, err := newTestServeStep(t, eng.dev, eng.memory, eng.weights, eng.mCfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer step.close()
	if step.fp8 {
		if err := step.setScaleLogits(true); err != nil {
			t.Fatal(err)
		}
	}
	vocab := eng.mCfg.VocabSize
	logits := make([]float32, vocab)
	// run runs rows in steps of at most step.prefillRows and returns the
	// logits of the last row.
	run := func(rows []serveRow) ([]float32, error) {
		for len(rows) > step.prefillRows {
			if _, err := step.run(context.Background(), rows[:step.prefillRows], nil); err != nil {
				return nil, err
			}
			rows = rows[step.prefillRows:]
		}
		if _, err := step.run(context.Background(), rows, []int{len(rows) - 1}); err != nil {
			return nil, err
		}
		err := step.dev.WithContext(func() error { return step.logits.Slice(0, vocab).CopyToHost(logits) })
		return logits, err
	}
	var worst float32
	for i, p := range ref.Prompts {
		if len(p.Float32PrefillTop.IDs) == 0 || len(p.Float32DecodeTop.IDs) == 0 || len(p.Float32) == 0 {
			t.Fatalf("prompt %d: reference has no logits", i)
		}
		rows := make([]serveRow, len(p.IDs))
		for j, id := range p.IDs {
			rows[j] = serveRow{token: id, pos: j}
		}
		for _, c := range []struct {
			name string
			rows []serveRow
			top  parity.TopLogits
		}{
			{"prefill", rows, p.Float32PrefillTop},
			{"decode", []serveRow{{token: p.Float32[0], pos: len(p.IDs)}}, p.Float32DecodeTop},
		} {
			got, err := run(c.rows)
			if err != nil {
				t.Fatalf("prompt %d %s: %v", i, c.name, err)
			}
			var diff float32
			for j, id := range c.top.IDs {
				diff = max(diff, abs32(got[id]-c.top.Logits[j]))
			}
			worst = max(worst, diff)
			t.Logf("prompt %d (%d tokens) %s: max logit difference %.4f", i, len(p.IDs), c.name, diff)
			if !step.fp8 && diff > serveLogitTolerance {
				t.Errorf("prompt %d %s: logits differ from the reference by %.4f, more than %.2f", i, c.name, diff, serveLogitTolerance)
			}
		}
	}
	t.Logf("max logit difference %.4f", worst)
}

const (
	// serveFP8MaxVLLMPPLRatio allows fp8-ours perplexity to exceed the
	// vLLM fp8 oracle by at most 1%.
	serveFP8MaxVLLMPPLRatio = 1.01
	// serveFP8MaxBF16PPLRatio bounds fp8-ours perplexity to within 1% of
	// bf16-ours on the held-out WikiText-2 sequence (measured +0.08%).
	serveFP8MaxBF16PPLRatio = 1.01
)

// TestServeFP8Perplexity evaluates next-token perplexity on a held-out
// 2,048-token WikiText-2 test sequence for bf16-ours, fp8-ours, and the
// 0.9x FP8 weight-scale mutant, comparing against the vLLM fp8 oracle.
func TestServeFP8Perplexity(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" {
		t.Skip("LLAMA_MODEL_PATH is empty")
	}
	ref := readServeReference(t)
	wt := ref.Corpus
	if len(wt.IDs) < 256 || wt.VLLMFP8PPL <= 0 {
		t.Fatal("missing wikitext2 oracle in reference")
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = max(2048, len(wt.IDs))
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}

	evalPPL := func(fp8 bool, scaleMutant, minW float32) (float64, error) {
		origFP8 := eng.weights.fp8
		origMut := serveFP8ScaleMutant
		origMinW := serveFP8SmoothMinW
		origEnv := os.Getenv("LLAMA_SERVE_DTYPE")
		eng.weights.fp8 = fp8
		serveFP8ScaleMutant = scaleMutant
		serveFP8SmoothMinW = minW
		if fp8 {
			os.Setenv("LLAMA_SERVE_DTYPE", "fp8")
		} else {
			os.Setenv("LLAMA_SERVE_DTYPE", "bf16")
		}
		defer func() {
			eng.weights.fp8 = origFP8
			serveFP8ScaleMutant = origMut
			serveFP8SmoothMinW = origMinW
			os.Setenv("LLAMA_SERVE_DTYPE", origEnv)
		}()
		step, err := newTestServeStep(t, eng.dev, eng.memory, eng.weights, eng.mCfg, 1)
		if err != nil {
			return 0, err
		}
		defer step.close()
		if fp8 {
			if err := step.setScaleLogits(true); err != nil {
				return 0, err
			}
		}

		vocab := eng.mCfg.VocabSize
		nPred := len(wt.IDs) - 1
		const decodeTail = 127
		prefillEnd := max(0, nPred-decodeTail)
		hostLogits := make([]float32, serveOutputRows*vocab)
		var totalNLL float64

		addNLL := func(logits []float32, target int32) {
			m := float64(logits[0])
			for _, v := range logits[1:] {
				if fv := float64(v); fv > m {
					m = fv
				}
			}
			var sum float64
			for _, v := range logits {
				sum += math.Exp(float64(v) - m)
			}
			totalNLL += math.Log(sum) + m - float64(logits[target])
		}

		for pos := 0; pos < prefillEnd; {
			chunk := min(serveOutputRows, prefillEnd-pos)
			rows := make([]serveRow, chunk)
			outIdx := make([]int, chunk)
			for i := range chunk {
				rows[i] = serveRow{token: wt.IDs[pos+i], slot: 0, pos: pos + i}
				outIdx[i] = i
			}
			if _, err := step.run(context.Background(), rows, outIdx); err != nil {
				return 0, err
			}
			if err := step.dev.WithContext(func() error {
				return step.logits.Slice(0, chunk*vocab).CopyToHost(hostLogits[:chunk*vocab])
			}); err != nil {
				return 0, err
			}
			for i := range chunk {
				addNLL(hostLogits[i*vocab:(i+1)*vocab], wt.IDs[pos+i+1])
			}
			pos += chunk
		}
		for pos := prefillEnd; pos < nPred; pos++ {
			rows := []serveRow{{token: wt.IDs[pos], slot: 0, pos: pos}}
			if _, err := step.run(context.Background(), rows, []int{0}); err != nil {
				return 0, err
			}
			if err := step.dev.WithContext(func() error {
				return step.logits.Slice(0, vocab).CopyToHost(hostLogits[:vocab])
			}); err != nil {
				return 0, err
			}
			addNLL(hostLogits[:vocab], wt.IDs[pos+1])
		}
		return math.Exp(totalNLL / float64(nPred)), nil
	}

	bf16PPL, err := evalPPL(false, 1.0, serveFP8SmoothMinW)
	if err != nil {
		t.Fatalf("bf16 perplexity: %v", err)
	}
	fp8PPL, err := evalPPL(true, 1.0, serveFP8SmoothMinW)
	if err != nil {
		t.Fatalf("fp8 perplexity: %v", err)
	}
	mutantPPL, err := evalPPL(true, 0.9, serveFP8SmoothMinW)
	if err != nil {
		t.Fatalf("0.9x mutant perplexity: %v", err)
	}
	for _, mw := range []float32{1.0, 0.5, serveFP8SmoothMinW, 0.125} {
		ppl, err := evalPPL(true, 1.0, mw)
		if err != nil {
			t.Fatalf("minW %.4f perplexity: %v", mw, err)
		}
		t.Logf("smoothquant minW=%.4f: fp8 ppl=%.4f (vs bf16 %+.2f%%)", mw, ppl, (ppl/bf16PPL-1)*100)
	}

	vllmLimit := wt.VLLMFP8PPL * serveFP8MaxVLLMPPLRatio
	bf16Limit := bf16PPL * serveFP8MaxBF16PPLRatio
	gateLimit := min(vllmLimit, bf16Limit)
	relBF16 := (fp8PPL/bf16PPL - 1) * 100
	relVLLM := (fp8PPL/wt.VLLMFP8PPL - 1) * 100
	t.Logf("wikitext2 (%d tokens): bf16-ours=%.4f fp8-ours=%.4f vllm-fp8=%.4f (transformers f32=%.4f bf16=%.4f); fp8 vs bf16=%+.2f%%, fp8 vs vllm-fp8=%+.2f%%; 0.9x mutant=%.4f (gate <= %.4f)",
		len(wt.IDs), bf16PPL, fp8PPL, wt.VLLMFP8PPL, wt.Float32PPL, wt.BFloat16PPL, relBF16, relVLLM, mutantPPL, gateLimit)

	if fp8PPL > vllmLimit {
		t.Errorf("fp8-ours ppl %.4f exceeds vLLM-fp8 ppl %.4f * %.2f = %.4f", fp8PPL, wt.VLLMFP8PPL, serveFP8MaxVLLMPPLRatio, vllmLimit)
	}
	if fp8PPL > bf16Limit {
		t.Errorf("fp8-ours ppl %.4f exceeds bf16-ours ppl %.4f * %.2f = %.4f", fp8PPL, bf16PPL, serveFP8MaxBF16PPLRatio, bf16Limit)
	}
	if mutantPPL <= gateLimit*1.10 {
		t.Errorf("0.9x scale mutant ppl %.4f did not fail gate (<= %.4f) by >10%%", mutantPPL, gateLimit)
	}
}

func abs32(x float32) float32 { return max(x, -x) }

// TestServeTiledPrefill compares the logits of a 300-token prefill
// attended a tile at a time, by ServePrefillAttention, with those of the
// same rows attended one at a time. The reference prompts fit one key
// chunk of the tiled kernel, so only this prompt, five chunks long, runs
// its online softmax across chunks.
func TestServeTiledPrefill(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" {
		t.Skip("LLAMA_MODEL_PATH is empty")
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	step, err := newTestServeStep(t, eng.dev, eng.memory, eng.weights, eng.mCfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer step.close()
	if step.fp8 {
		if err := step.setScaleLogits(true); err != nil {
			t.Fatal(err)
		}
	}
	if !step.tiled {
		t.Fatal("step does not attend in tiles")
	}
	rows := make([]serveRow, 300)
	for i := range rows {
		rows[i] = serveRow{token: int32(1000 + i*7919%30000), pos: i}
	}
	vocab := eng.mCfg.VocabSize
	run := func(tiled bool) []float32 {
		step.tiled = tiled
		if _, err := step.run(context.Background(), rows, []int{len(rows) - 1}); err != nil {
			t.Fatal(err)
		}
		logits := make([]float32, vocab)
		if err := step.dev.WithContext(func() error { return step.logits.Slice(0, vocab).CopyToHost(logits) }); err != nil {
			t.Fatal(err)
		}
		return logits
	}
	tiled, single := run(true), run(false)
	var diff float32
	for i := range tiled {
		diff = max(diff, abs32(tiled[i]-single[i]))
	}
	t.Logf("max logit difference %.4f", diff)
	if diff > serveLogitTolerance {
		t.Errorf("tiled and single-row prefill logits differ by %.4f, more than %.2f", diff, serveLogitTolerance)
	}
}

// TestServeArgmaxColumnScale verifies that ServeArgmax multiplies each column
// by w_scale[c] when w_scale is non-null, and that serveStep in FP8 mode folds
// headScale into argmax without launching ServeScaleLogitsFP8. A mutant that
// drops w_scale picks the unscaled winner instead.
func TestServeArgmaxColumnScale(t *testing.T) {
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Skipf("CUDA device unavailable: %v", err)
	}
	defer dev.Close()

	compiled, err := compileServeKernels(dev, true)
	if err != nil {
		t.Fatal(err)
	}
	mod, err := loadCUDAProgram(dev, compiled)
	if err != nil {
		t.Fatal(err)
	}
	defer mod.Close()
	var k serveKernels
	if err := cudalaunch.BindOwned(mod, &k); err != nil {
		t.Fatal(err)
	}
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()

	const rows = 4
	for _, vocab := range []int{255, 256, 257, 4100} {
		hostLogits := make([]float32, rows*vocab)
		for i := range hostLogits {
			hostLogits[i] = -1000
		}
		hostWScale := make([]float32, vocab)
		for i := range hostWScale {
			hostWScale[i] = 1
		}
		// Row 0: index 5 has larger raw logit (10.0) than index 130 (4.0),
		// but w_scale[5]=0.1 (scaled 1.0) while w_scale[130]=3.0 (scaled 12.0).
		hostLogits[5] = 10.0
		hostLogits[130] = 4.0
		// Row 1: index 7 has raw logit 8.0 (scaled 8.0), index 200 has raw logit 9.0
		// but w_scale[200]=0.5 (scaled 4.5).
		hostLogits[vocab+7] = 8.0
		hostLogits[vocab+200] = 9.0
		hostWScale[5] = 0.1
		hostWScale[130] = 3.0
		hostWScale[200] = 0.5
		// Ties within one vector and across vectors pick the lowest column.
		hostLogits[2*vocab+8] = 20
		hostLogits[2*vocab+11] = 20
		hostLogits[3*vocab+12] = 20
		hostLogits[3*vocab+240] = 20
		if vocab > 4096 {
			hostLogits[3*vocab+4096] = 20
		}

		err = dev.WithContext(func() error {
			dLogits, err := cudamem.Alloc[float32](dev, len(hostLogits))
			if err != nil {
				return err
			}
			defer dLogits.Free()
			dWScale, err := cudamem.Alloc[float32](dev, len(hostWScale))
			if err != nil {
				return err
			}
			defer dWScale.Free()
			dOut, err := cudamem.Alloc[int32](dev, rows)
			if err != nil {
				return err
			}
			defer dOut.Free()
			if err := dLogits.CopyFromHost(hostLogits); err != nil {
				return err
			}
			if err := dWScale.CopyFromHost(hostWScale); err != nil {
				return err
			}
			// With w_scale: winners are [130, 7, 8, 12].
			if err := cudalaunch.OwnedKernel(k.Argmax).On(stream).Grid(rows, 1, 1).Block(1024, 1, 1).
				Launch(dLogits, dWScale.Ptr(), dOut, int32(vocab)); err != nil {
				return err
			}
			gotScaled := make([]int32, rows)
			if err := dOut.CopyToHostAsync(gotScaled, stream); err != nil {
				return err
			}
			if err := stream.Synchronize(context.Background()); err != nil {
				return err
			}
			if gotScaled[0] != 130 || gotScaled[1] != 7 || gotScaled[2] != 8 || gotScaled[3] != 12 {
				t.Fatalf("ServeArgmax with w_scale = %v, want [130 7 8 12]", gotScaled)
			}

			// Mutant control (null w_scale, dropping column scale): winners flip to [5, 200, 8, 12].
			if err := cudalaunch.OwnedKernel(k.Argmax).On(stream).Grid(rows, 1, 1).Block(1024, 1, 1).
				Launch(dLogits, driver.DevicePtr(0), dOut, int32(vocab)); err != nil {
				return err
			}
			gotUnscaled := make([]int32, rows)
			if err := dOut.CopyToHostAsync(gotUnscaled, stream); err != nil {
				return err
			}
			if err := stream.Synchronize(context.Background()); err != nil {
				return err
			}
			if gotUnscaled[0] != 5 || gotUnscaled[1] != 200 || gotUnscaled[2] != 8 || gotUnscaled[3] != 12 {
				t.Fatalf("ServeArgmax without w_scale = %v, want [5 200 8 12]", gotUnscaled)
			}
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
	}

	// End-to-end check on serveStep in FP8 mode: corrupting a single column's
	// headScale changes the token returned by step.run without running ServeScaleLogitsFP8.
	dev2, tracker, weights, cfg, cleanup := loadOrBuildServeTestModel(t)
	defer cleanup()
	t.Setenv("LLAMA_SERVE_DTYPE", "fp8")
	step, err := newTestServeStep(t, dev2, tracker, weights, cfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer step.close()
	if step.scaleLogits {
		t.Fatal("step.scaleLogits enabled by default; want false when only argmax consumes logits")
	}
	const boostCol = 42
	boost := []float32{1e6}
	if err := dev2.WithContext(func() error {
		dst := driver.DevicePtr(uintptr(step.headScale) + uintptr(boostCol)*4)
		return dst.CopyFromHostPtr(unsafe.Pointer(&boost[0]), 4)
	}); err != nil {
		t.Fatal(err)
	}
	toks, err := step.run(context.Background(), []serveRow{{token: 1, slot: 0, pos: 0}}, []int{0})
	if err != nil {
		t.Fatal(err)
	}
	if len(toks) != 1 || toks[0] != boostCol {
		t.Fatalf("step.run token with boosted headScale[%d] = %v, want [%d]", boostCol, toks, boostCol)
	}
}

// TestServeFP8MixedStepGraph verifies that FP8 prefill and mixed (decode +
// prefill) steps capture and replay CUDA graphs instead of falling back to
// eager execution, and that replaying a captured mixed-step graph matches an
// eager run of the same step. A mutant keeping the FP8 mixed-step eager guard
// in s.graph leaves s.graphs empty on mixed shapes and fails this test.
func TestServeFP8MixedStepGraph(t *testing.T) {
	dev, tracker, weights, cfg, cleanup := loadOrBuildServeTestModel(t)
	defer cleanup()
	t.Setenv("LLAMA_SERVE_DTYPE", "fp8")
	step, err := newTestServeStep(t, dev, tracker, weights, cfg, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer step.close()

	// Seed slot 0 with a 16-token prefill step (sh.tiles=true, sh.rows=16, sh.outputs=1, sh.singles=0).
	prefill := make([]serveRow, 16)
	for i := range prefill {
		prefill[i] = serveRow{token: int32((i + 1) % step.cfg.VocabSize), slot: 0, pos: i}
	}
	prefillSh, err := step.layout(prefill, []int{15})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := step.run(context.Background(), prefill, []int{15}); err != nil {
		t.Fatal(err)
	}
	if step.graphs[step.captureKey(prefillSh)] == nil {
		t.Fatalf("fp8 prefill step shape %+v was not captured in step.graphs", prefillSh)
	}

	// Build a mixed step: 2 decode rows (slots 0 and 1, attended singly) + 16 prompt rows on slot 2 (attended as a tile).
	if _, err := step.run(context.Background(), []serveRow{{token: 2, slot: 1, pos: 0}}, []int{0}); err != nil {
		t.Fatal(err)
	}
	mixed := []serveRow{
		{token: 3, slot: 0, pos: 16},
		{token: 4, slot: 1, pos: 1},
	}
	for i := range 16 {
		mixed = append(mixed, serveRow{token: int32((10 + i) % step.cfg.VocabSize), slot: 2, pos: i})
	}
	mixedOuts := []int{0, 1, len(mixed) - 1}
	mixedSh, err := step.layout(mixed, mixedOuts)
	if err != nil {
		t.Fatal(err)
	}
	if !mixedSh.tiles || mixedSh.singles == 0 || mixedSh.rows == mixedSh.outputs {
		t.Fatalf("unexpected mixed step shape %+v", mixedSh)
	}

	gotGraph1, err := step.run(context.Background(), mixed, mixedOuts)
	if err != nil {
		t.Fatal(err)
	}
	if mixedSh.sequenceTokens == 0 {
		t.Fatalf("mixed step shape %+v has no sequence tokens; it cannot show that graphKey drops them", mixedSh)
	}
	exec := step.graphs[step.captureKey(mixedSh)]
	if exec == nil {
		t.Fatalf("fp8 mixed step shape %+v did not capture a CUDA graph (eager fallback active); captured keys: %v", mixedSh, slices.Collect(maps.Keys(step.graphs)))
	}
	graphsBefore := len(step.graphs)
	t.Logf("mixed step %+v captured under key %+v; %d graphs captured", mixedSh, mixedSh.graphKey(), graphsBefore)

	// Replay the same mixed shape a second time and verify the cached graph is reused and matches eager execution.
	gotGraph2, err := step.run(context.Background(), mixed, mixedOuts)
	if err != nil {
		t.Fatal(err)
	}
	if step.graphs[step.captureKey(mixedSh)] != exec || len(step.graphs) != graphsBefore {
		t.Fatalf("fp8 mixed step did not reuse captured graph: graphs=%d want %d", len(step.graphs), graphsBefore)
	}

	step.eager = true
	gotEager, err := step.run(context.Background(), mixed, mixedOuts)
	step.eager = false
	if err != nil {
		t.Fatal(err)
	}
	for i := range mixedOuts {
		if gotGraph1[i] != gotEager[i] || gotGraph2[i] != gotEager[i] {
			t.Fatalf("fp8 mixed step output[%d]: graph1=%d graph2=%d eager=%d", i, gotGraph1[i], gotGraph2[i], gotEager[i])
		}
	}
}
