//go:build linux && !tpu

package main

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

// dneoPrompts are two prompts per category of the DNeo paper's evaluation
// suite (GSM8K, Math500, HumanEval, MBPP, GPQA, MT-Bench), in that order.
// They are written for this test, not drawn from those sets.
var dneoPrompts = []string{
	"A baker makes 14 trays of muffins with 12 muffins on each tray. She sells 3/4 of them in the morning and half of the rest in the afternoon. How many muffins are left?",
	"A train leaves at 9:40 and travels 210 km at 84 km/h, then stops for 25 minutes and travels 60 km more at 72 km/h. When does it arrive?",
	"Find all real x such that x^2 - 5x + 6 = 0 and x^3 - 7x + 6 = 0 hold at the same time.",
	"How many positive integers less than 1000 are divisible by 7 but not by 11?",
	"Write a Python function is_palindrome(s) that ignores case and non-alphanumeric characters, with a docstring and two doctests.",
	"Write a Python function merge_intervals(intervals) that merges overlapping closed intervals and returns them sorted.",
	"Write a Python function that returns the k most frequent words in a list of strings, breaking ties alphabetically.",
	"Write a Python function to check whether a string of brackets ()[]{} is balanced.",
	"Why does a solution of a weak acid and its conjugate base resist changes in pH? Explain with the Henderson-Hasselbalch equation.",
	"A ball is thrown straight up at 12 m/s on a planet where g is 4 m/s^2. Ignoring air, how high does it go and when does it land?",
	"Write a short, friendly email to a colleague asking to move our Thursday meeting to Friday afternoon, and suggest two times.",
	"Give three tips for someone starting to run, and explain briefly why each one helps.",
}

// TestServeDNeoMeasure compares greedy decode of dneoPrompts on Qwen3-4B
// without a drafter (A) and with the DNeo drafter (B), as preregistered:
// both backends in one process, each prompt run ABBA or BAAB, decode time
// only. It logs one DNEO_RUN line per run and a DNEO_SUMMARY line with the
// per-prompt TPF and speedups; the analysis is done from those lines. Set
// LLAMA_QWEN3_MODEL_PATH to Qwen3-4B and LLAMA_DNEO_PATH to its DNeo
// checkpoint; LLAMA_DNEO_TOKENS caps each answer (default 384).
func TestServeDNeoMeasure(t *testing.T) {
	path, dneo := os.Getenv("LLAMA_QWEN3_MODEL_PATH"), os.Getenv("LLAMA_DNEO_PATH")
	if os.Getenv("LLAMA_MEGAKERNEL_NATIVE") != "1" || path == "" || dneo == "" {
		t.Skip("native: LLAMA_MEGAKERNEL_NATIVE=1, LLAMA_QWEN3_MODEL_PATH and LLAMA_DNEO_PATH required")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled without inherited GPU lock: %v", err)
	}
	limit := 384
	if v, err := strconv.Atoi(os.Getenv("LLAMA_DNEO_TOKENS")); err == nil && v > 0 {
		limit = v
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision, cfg.MaxSeqLen = "bf16", 2048
	cfg.EOSTokenID, cfg.EOSTokenIDs = 151645, []int32{151645, 151643}
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := LoadHFTokenizer(filepath.Join(path, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	var prompts [][]int32
	for _, p := range dneoPrompts {
		ids, err := tok.Encode("<|im_start|>user\n" + p + "<|im_end|>\n<|im_start|>assistant\n")
		if err != nil {
			t.Fatal(err)
		}
		prompts = append(prompts, ids)
	}

	ar, err := newTestServeBackend(t, eng, cfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer ar.Close()
	dn, err := newTestServeBackend(t, eng, cfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer dn.Close()
	sd, err := newServeDNeo(dn, dneo)
	if err != nil {
		t.Fatal(err)
	}
	defer sd.Close()

	type run struct {
		Arm     string  `json:"arm"`
		Prompt  int     `json:"prompt"`
		Rep     int     `json:"rep"`
		Tokens  int     `json:"tokens"`
		Steps   int     `json:"target_steps"`
		Seconds float64 `json:"decode_seconds"`
		out     []int32
	}
	decode := func(b *serveBackend, arm string, i, rep int) run {
		state := &continuousbatch.State{PromptTokenIDs: prompts[i], Limit: limit}
		r := b.PrefillBatch([]continuousbatch.PrefillRequest{{Context: context.Background(), State: state}})
		if r[0].Err != nil {
			t.Fatal(r[0].Err)
		}
		state.Current, state.Generated = r[0].Token.ID, 1
		out := []int32{state.Current}
		steps := 0
		start := time.Now()
		for state.Generated < limit && !b.cfg.IsEOS(state.Current) {
			res := b.DecodeBatch(context.Background(), []*continuousbatch.State{state})[0]
			if res.Err != nil {
				t.Fatal(res.Err)
			}
			steps++
			ids := []int32{res.Token.ID}
			if len(res.Tokens) > 0 {
				ids = ids[:0]
				for _, tk := range res.Tokens {
					ids = append(ids, tk.ID)
				}
			}
			out = append(out, ids...)
			state.Current = ids[len(ids)-1]
			state.Position += len(ids)
			state.Generated += len(ids)
		}
		el := time.Since(start)
		b.Release(state)
		if sd.Err != nil {
			t.Fatalf("drafter failed: %v", sd.Err)
		}
		x := run{Arm: arm, Prompt: i, Rep: rep, Tokens: len(out) - 1, Steps: steps, Seconds: el.Seconds(), out: out}
		j, _ := json.Marshal(x)
		t.Logf("DNEO_RUN %s", j)
		return x
	}
	decode(ar, "warm", 0, 0)
	decode(dn, "warm", 0, 0)

	type summary struct {
		Prompt  int     `json:"prompt"`
		TPF     float64 `json:"dneo_tpf"`
		AR      float64 `json:"ar_tok_s"`
		DNeo    float64 `json:"dneo_tok_s"`
		Speedup float64 `json:"speedup"`
		Equal   bool    `json:"outputs_equal"`
		Diverge int     `json:"first_divergence"`
	}
	var logSum float64
	for i := range prompts {
		order := []string{"A", "B", "B", "A"}
		if i%2 == 1 {
			order = []string{"B", "A", "A", "B"}
		}
		var a, b []run
		for rep, arm := range order {
			if arm == "A" {
				a = append(a, decode(ar, "ar", i, rep))
			} else {
				b = append(b, decode(dn, "dneo", i, rep))
			}
		}
		if !slices.Equal(b[0].out, b[1].out) || !slices.Equal(a[0].out, a[1].out) {
			t.Errorf("prompt %d: repeated runs of one arm differ", i)
		}
		rate := func(r []run) float64 {
			return (float64(r[0].Tokens)/r[0].Seconds + float64(r[1].Tokens)/r[1].Seconds) / 2
		}
		s := summary{Prompt: i, TPF: float64(b[0].Tokens) / float64(b[0].Steps), AR: rate(a), DNeo: rate(b), Diverge: -1}
		s.Speedup = s.DNeo / s.AR
		s.Equal = slices.Equal(a[0].out, b[0].out)
		if !s.Equal {
			n := 0
			for n < min(len(a[0].out), len(b[0].out)) && a[0].out[n] == b[0].out[n] {
				n++
			}
			s.Diverge = n
		}
		logSum += math.Log(s.Speedup)
		j, _ := json.Marshal(s)
		t.Logf("DNEO_SUMMARY %s", j)
	}
	t.Logf("DNEO_GEOMEAN_SPEEDUP %.4f (point estimate; CIs from the DNEO_SUMMARY lines)", math.Exp(logSum/float64(len(prompts))))
}
