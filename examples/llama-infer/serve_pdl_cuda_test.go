//go:build linux && !tpu

package main

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"slices"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// TestServePDLSetMembers checks that servePDLSet picks exactly the bound
// kernels servePDLKernels names. It needs no GPU.
func TestServePDLSetMembers(t *testing.T) {
	var k serveKernels
	v := func(name string) **cuda.Kernel {
		switch name {
		case "ServeEmbed":
			return &k.Embed
		case "ServeRMSNorm":
			return &k.RMSNorm
		case "ServeRoPEStore":
			return &k.RoPEStore
		case "ServeAttention4":
			return &k.Attention4
		case "ServeAttention8":
			return &k.Attention8
		case "ServeSwiGLU":
			return &k.SwiGLU
		case "ServeAttentionCombine":
			return &k.AttentionCombine
		case "ServePrefillAttention":
			return &k.PrefillAttention
		case "ServeArgmax":
			return &k.Argmax
		case "ServeQuantRowsBF16ToFP8":
			return &k.QuantRowsFP8
		case "ServeRMSNormFP8":
			return &k.RMSNormFP8
		case "ServeSwiGLUFP8":
			return &k.SwiGLUFP8
		case "ServeScaleLogitsFP8":
			return &k.ScaleLogitsFP8
		}
		t.Fatalf("unknown kernel %s", name)
		return nil
	}
	all := append([]string{"ServeEmbed"}, servePDLKernels...)
	for _, name := range all {
		*v(name) = new(cuda.Kernel)
	}
	set := servePDLSet(&k)
	if len(set) != len(servePDLKernels) {
		t.Errorf("servePDLSet has %d kernels, want %d", len(set), len(servePDLKernels))
	}
	for _, name := range all {
		if got, want := set[*v(name)], slices.Contains(servePDLKernels, name); got != want {
			t.Errorf("%s in set = %v, want %v", name, got, want)
		}
	}
}

// TestServePDLParity runs the reference prompts through two bfloat16
// serving steps that differ only in serve.pdl, prefill then greedy decode
// of all prompts batched, and requires the same tokens and bit-identical
// logits at every step, captured and eager. PDL changes when a kernel may
// start, not what it computes, so any difference is a synchronization
// defect. It also checks that the PDL step engaged the mechanism: launches
// with programmatic stream serialization, and programmatic edges in its
// captured decode graph, where the other step has none.
//
// It needs LLAMA_MODEL_PATH and an sm_90 or later device.
// LLAMA_SERVE_PDL_ONLY, a comma-separated subset of servePDLKernels,
// launches only those kernels with programmatic stream serialization, to
// bisect a difference to one kernel.
func TestServePDLParity(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" {
		t.Skip("LLAMA_MODEL_PATH is empty")
	}
	if only := os.Getenv("LLAMA_SERVE_PDL_ONLY"); only != "" {
		subset := strings.Split(only, ",")
		for _, name := range subset {
			if !slices.Contains(servePDLKernels, name) {
				t.Fatalf("LLAMA_SERVE_PDL_ONLY: %s is not in servePDLKernels", name)
			}
		}
		all := servePDLKernels
		servePDLKernels = subset
		t.Cleanup(func() { servePDLKernels = all })
		t.Logf("programmatic launch only for %v", subset)
	}
	data, err := os.ReadFile("testdata/serve_parity_llama32_1b.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref serveReference
	if err := json.Unmarshal(data, &ref); err != nil {
		t.Fatal(err)
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	major, minor, err := eng.dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	if major < 9 {
		t.Skipf("programmatic dependent launch needs compute capability 9.0; device is %d.%d", major, minor)
	}
	const decodeSteps = 32
	slots := len(ref.Prompts)
	for _, eager := range []bool{false, true} {
		t.Run(fmt.Sprintf("eager=%v", eager), func(t *testing.T) {
			step := func(pdl bool) *serveStep {
				m, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{
					"serve.weight_dtype": "bf16", "serve.cublaslt_autotune": false,
					"serve.eager": eager, "serve.pdl": pdl, "serve.max_active": slots,
				}})
				if err != nil {
					t.Fatal(err)
				}
				s, err := newServeStepWithSettings(eng.dev, eng.memory, eng.weights, eng.mCfg, slots, m.Snapshot())
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { s.close() })
				if s.pdl != pdl {
					t.Fatalf("step pdl = %v, want %v", s.pdl, pdl)
				}
				return s
			}
			base, pdl := step(false), step(true)
			runs := serveRunPrompts(t, base, ref, decodeSteps)
			got := serveRunPrompts(t, pdl, ref, decodeSteps)
			if err := serveCompareRuns(runs, got); err != nil {
				t.Fatal(err)
			}
			// The comparison must see a one-bit change in one logit.
			mutant := slices.Clone(got)
			mutant[len(mutant)/2].logits = slices.Clone(mutant[len(mutant)/2].logits)
			mutant[len(mutant)/2].logits[7] = math.Nextafter32(mutant[len(mutant)/2].logits[7], float32(math.Inf(1)))
			if serveCompareRuns(runs, mutant) == nil {
				t.Fatal("comparison accepted a perturbed logit")
			}

			if n := pdl.pdlLaunches.Value(); n == 0 {
				t.Error("pdl step submitted no programmatic launches")
			}
			if n := base.pdlLaunches.Value(); n != 0 {
				t.Errorf("default step submitted %d programmatic launches", n)
			}
			if !eager {
				edges := 0
				for sh, n := range pdl.pdlEdges {
					t.Logf("graph %+v: %d programmatic edges", sh, n)
					edges += n
				}
				if edges == 0 {
					t.Error("pdl step captured no programmatic edges")
				}
				if len(base.pdlEdges) != 0 {
					t.Errorf("default step recorded programmatic edges: %v", base.pdlEdges)
				}
			}
			t.Logf("%d steps bit-identical; %d programmatic launches", len(got), pdl.pdlLaunches.Value())
		})
	}
}

// serveStepResult is the output of one step: its tokens and the logits of
// its output rows.
type serveStepResult struct {
	tokens []int32
	logits []float32
}

// serveRunPrompts prefills each reference prompt into its own slot, then
// decodes all of them together for decodeSteps greedy steps.
func serveRunPrompts(t *testing.T, s *serveStep, ref serveReference, decodeSteps int) []serveStepResult {
	t.Helper()
	// Both steps read the same scaled logits; bfloat16 steps ignore it.
	if err := s.setScaleLogits(true); err != nil {
		t.Fatal(err)
	}
	vocab := s.cfg.VocabSize
	ctx := context.Background()
	var out []serveStepResult
	record := func(rows []serveRow, outputs []int) []int32 {
		toks, err := s.run(ctx, rows, outputs)
		if err != nil {
			t.Fatal(err)
		}
		logits := make([]float32, len(outputs)*vocab)
		if err := s.dev.WithContext(func() error { return s.logits.Slice(0, len(logits)).CopyToHost(logits) }); err != nil {
			t.Fatal(err)
		}
		out = append(out, serveStepResult{tokens: slices.Clone(toks), logits: logits})
		return toks
	}
	next := make([]int32, len(ref.Prompts))
	pos := make([]int, len(ref.Prompts))
	for i, p := range ref.Prompts {
		rows := make([]serveRow, len(p.IDs))
		for j, id := range p.IDs {
			rows[j] = serveRow{token: id, slot: i, pos: j}
		}
		for len(rows) > s.prefillRows {
			if _, err := s.run(ctx, rows[:s.prefillRows], nil); err != nil {
				t.Fatal(err)
			}
			rows = rows[s.prefillRows:]
		}
		next[i] = record(rows, []int{len(rows) - 1})[0]
		pos[i] = len(p.IDs)
	}
	for range decodeSteps {
		rows := make([]serveRow, len(next))
		outputs := make([]int, len(next))
		for i := range next {
			rows[i] = serveRow{token: next[i], slot: i, pos: pos[i]}
			outputs[i] = i
			pos[i]++
		}
		copy(next, record(rows, outputs))
	}
	return out
}

// serveCompareRuns reports the first step where b differs from a.
func serveCompareRuns(a, b []serveStepResult) error {
	if len(a) != len(b) {
		return fmt.Errorf("%d steps, want %d", len(b), len(a))
	}
	for i := range a {
		if !slices.Equal(a[i].tokens, b[i].tokens) {
			return fmt.Errorf("step %d: tokens %v, want %v", i, b[i].tokens, a[i].tokens)
		}
		if len(a[i].logits) != len(b[i].logits) {
			return fmt.Errorf("step %d: %d logits, want %d", i, len(b[i].logits), len(a[i].logits))
		}
		for j := range a[i].logits {
			if math.Float32bits(a[i].logits[j]) != math.Float32bits(b[i].logits[j]) {
				return fmt.Errorf("step %d: logit %d is %v, want %v", i, j, b[i].logits[j], a[i].logits[j])
			}
		}
	}
	return nil
}

// TestServePDLDecodeABBA times captured decode steps of a default step (A)
// and a PDL step (B) in interleaved ABBA pairs at 1, 4 and 16 rows with 300
// tokens of context, and an A/A control between two default steps. Each arm
// is the median wall time of 50 steps; it reports the per-arm medians, the
// pair differences' median and the sign counts. It asserts nothing; run it
// with LLAMA_SERVE_TIMING=1 on an sm_90 or later device.
func TestServePDLDecodeABBA(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" || os.Getenv("LLAMA_SERVE_TIMING") == "" {
		t.Skip("LLAMA_MODEL_PATH or LLAMA_SERVE_TIMING is empty")
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if major, minor, err := eng.dev.ComputeCapability(); err != nil || major < 9 {
		t.Skipf("programmatic dependent launch needs compute capability 9.0; device is %d.%d (%v)", major, minor, err)
	}
	const slots, ctxLen, perArm, pairs = 16, 300, 50, 20
	ctx := context.Background()
	step := func(pdl bool) *serveStep {
		m, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{
			"serve.weight_dtype": "bf16", "serve.cublaslt_autotune": false, "serve.pdl": pdl, "serve.max_active": slots,
		}})
		if err != nil {
			t.Fatal(err)
		}
		s, err := newServeStepWithSettings(eng.dev, eng.memory, eng.weights, eng.mCfg, slots, m.Snapshot())
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { s.close() })
		prompt := make([]serveRow, ctxLen)
		for slot := range slots {
			for i := range prompt {
				prompt[i] = serveRow{token: int32(1000 + i), slot: slot, pos: i}
			}
			if _, err := s.run(ctx, prompt, []int{ctxLen - 1}); err != nil {
				t.Fatal(err)
			}
		}
		return s
	}
	a, a2, b := step(false), step(false), step(true)
	arm := func(s *serveStep, rows []serveRow, outs []int) time.Duration {
		ds := make([]time.Duration, perArm)
		for i := range ds {
			start := time.Now()
			if _, err := s.run(ctx, rows, outs); err != nil {
				t.Fatal(err)
			}
			ds[i] = time.Since(start)
		}
		return serveMedian(ds)
	}
	for _, c := range []int{1, 4, 16} {
		rows := make([]serveRow, c)
		outs := make([]int, c)
		for i := range rows {
			rows[i] = serveRow{token: 1234, slot: i, pos: ctxLen}
			outs[i] = i
		}
		for _, s := range []*serveStep{a, a2, b} {
			arm(s, rows, outs) // capture and warm
		}
		for _, cmp := range []struct {
			name string
			x, y *serveStep
		}{{"A/A", a, a2}, {"A/B pdl", a, b}} {
			var xs, ys, diffs []time.Duration
			faster, slower := 0, 0
			for p := range pairs {
				var dx, dy time.Duration
				if p%2 == 0 {
					dx = arm(cmp.x, rows, outs)
					dy = arm(cmp.y, rows, outs)
				} else {
					dy = arm(cmp.y, rows, outs)
					dx = arm(cmp.x, rows, outs)
				}
				xs, ys, diffs = append(xs, dx), append(ys, dy), append(diffs, dx-dy)
				switch {
				case dy < dx:
					faster++
				case dy > dx:
					slower++
				}
			}
			t.Logf("decode %d rows %s: first %v/step, second %v/step, median pair difference %v, second faster in %d of %d pairs, slower in %d",
				c, cmp.name, serveMedian(xs), serveMedian(ys), serveMedian(diffs), faster, pairs, slower)
		}
	}
	t.Logf("pdl step: %d programmatic launches submitted, edges per graph %v", b.pdlLaunches.Value(), b.pdlEdges)
}

func serveMedian(ds []time.Duration) time.Duration {
	ds = slices.Clone(ds)
	sort.Slice(ds, func(i, j int) bool { return ds[i] < ds[j] })
	return ds[len(ds)/2]
}
