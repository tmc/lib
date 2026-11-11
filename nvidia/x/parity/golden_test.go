package parity

import (
	"bytes"
	"encoding/json"
	"os"
	"strings"
	"testing"
)

func readFile(t *testing.T, name string) []byte {
	t.Helper()
	data, err := os.ReadFile("testdata/" + name)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

// edit returns data decoded, changed by f and encoded again.
func edit(t *testing.T, data []byte, f func(map[string]any)) []byte {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal(data, &m); err != nil {
		t.Fatal(err)
	}
	f(m)
	out, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func TestReadHFLogits(t *testing.T) {
	data := readFile(t, "qwen3_0.6b_hf_logits.json")
	g, err := ReadHFLogits(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	if g.Checkpoint != "mlx-community/Qwen3-0.6B-bf16" || len(g.Tokens) != 8 || len(g.Steps) != 8 || g.Steps[0].Argmax != 14582 {
		t.Fatalf("ReadHFLogits = %+v", g)
	}
	if got := g.Steps[0].Logits[14582]; got != 12.23077392578125 {
		t.Fatalf("position 0 logit of 14582 = %v", got)
	}
	s := g.Stream()
	if len(s) != 8 || s[0].Token != 14582 || s[0].Logits[7133] != g.Steps[0].Logits[7133] {
		t.Fatalf("Stream = %+v", s[0])
	}
	// The argmax beats every recorded logit by its margin over the next.
	d, err := FirstDivergence(s, append(Stream{{Token: 7133}}, s[1:]...), 0.1)
	if err != nil || d.Verdict != Fail || !d.Exact || d.Step != 0 {
		t.Fatalf("FirstDivergence at a recorded runner-up = %v, %v", d, err)
	}

	step := func(m map[string]any, i int) map[string]any { return m["steps"].([]any)[i].(map[string]any) }
	for _, tt := range []struct {
		name string
		edit func(map[string]any)
	}{
		{"unknown_field", func(m map[string]any) { m["extra"] = 1 }},
		{"no_digest", func(m map[string]any) { delete(m, "checkpoint_sha256") }},
		{"no_steps", func(m map[string]any) { m["steps"] = []any{} }},
		{"position_order", func(m map[string]any) { step(m, 1)["pos"] = 0 }},
		{"position_range", func(m map[string]any) { step(m, 7)["pos"] = 8 }},
		{"argmax_unrecorded", func(m map[string]any) { step(m, 0)["argmax"] = 3 }},
		{"argmax_not_max", func(m map[string]any) { step(m, 0)["logits"].(map[string]any)["0"] = 99.0 }},
		{"bad_key", func(m map[string]any) { step(m, 0)["logits"].(map[string]any)["x"] = 1.0 }},
	} {
		if g, err := ReadHFLogits(bytes.NewReader(edit(t, data, tt.edit))); err == nil {
			t.Errorf("%s: ReadHFLogits = %+v, want error", tt.name, g)
		}
	}
	if _, err := ReadHFLogits(strings.NewReader(string(data) + "{}")); err == nil {
		t.Error("ReadHFLogits with trailing data: no error")
	}
}

func TestReadHFGreedy(t *testing.T) {
	data := readFile(t, "serve_parity_llama32_1b.json")
	g, err := ReadHFGreedy(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	if g.NewTokens != 48 || len(g.Prompts) != 8 || len(g.Corpus.IDs) != 2048 || g.Corpus.Float32PPL != 9.993451 {
		t.Fatalf("ReadHFGreedy = %d new tokens, %d prompts, %d corpus ids, ppl %g", g.NewTokens, len(g.Prompts), len(g.Corpus.IDs), g.Corpus.Float32PPL)
	}
	p := g.Prompts[0]
	f32 := p.Float32Stream()
	if len(f32) != 48 || f32[0].Token != 12366 || f32[0].Logits[264] != 16.39782 || f32[2].Logits != nil || f32[0].Gap != p.Float32Margin[0] {
		t.Fatalf("Float32Stream = %+v", f32[:3])
	}

	// transformers' own bfloat16 run leaves its float32 one only at
	// near-ties, so no prompt's divergence may fail a 0.1 tie floor:
	// with gaps alone each is either equal or unresolved.
	diverged := 0
	for i := range g.Prompts {
		p := &g.Prompts[i]
		d, err := FirstDivergence(p.Float32Stream(), p.BFloat16Stream(), 0.1)
		if err != nil {
			t.Fatal(err)
		}
		switch d.Verdict {
		case Pass:
		case NoEvidence:
			diverged++
			if d.Margin >= 0.1 {
				t.Errorf("prompt %d: %v", i, d)
			}
		default:
			t.Errorf("prompt %d: %v, want a near-tie or none", i, d)
		}
	}
	if diverged == 0 {
		t.Error("no prompt's bfloat16 run diverged; the check above is vacuous")
	}
	// The same streams with a zero tie floor: a gap is then a margin
	// bound at least the floor, and a divergence fails.
	failed := 0
	for i := range g.Prompts {
		p := &g.Prompts[i]
		if d, _ := FirstDivergence(p.Float32Stream(), p.BFloat16Stream(), 0); d.Verdict == Fail {
			failed++
		}
	}
	if failed != diverged {
		t.Errorf("at tie floor 0, %d of %d divergences failed", failed, diverged)
	}

	prompt := func(m map[string]any) map[string]any { return m["prompts"].([]any)[0].(map[string]any) }
	for _, tt := range []struct {
		name string
		edit func(map[string]any)
	}{
		{"unknown_field", func(m map[string]any) { prompt(m)["extra"] = 1 }},
		{"no_tokens", func(m map[string]any) { m["new_tokens"] = 0 }},
		{"no_ids", func(m map[string]any) { prompt(m)["ids"] = []any{} }},
		{"short_run", func(m map[string]any) { prompt(m)["float32"] = prompt(m)["float32"].([]any)[:47] }},
		{"short_margins", func(m map[string]any) { prompt(m)["bfloat16_margin"] = prompt(m)["bfloat16_margin"].([]any)[:47] }},
		{"negative_margin", func(m map[string]any) { prompt(m)["float32_margin"].([]any)[3] = -0.5 }},
		{"top_not_chosen", func(m map[string]any) { prompt(m)["float32_decode_top"].(map[string]any)["ids"].([]any)[0] = 7.0 }},
		{"top_unsorted", func(m map[string]any) { prompt(m)["float32_prefill_top"].(map[string]any)["logits"].([]any)[2] = 30.0 }},
		{"top_lengths", func(m map[string]any) {
			top := prompt(m)["float32_prefill_top"].(map[string]any)
			top["logits"] = top["logits"].([]any)[:3]
		}},
	} {
		if g, err := ReadHFGreedy(bytes.NewReader(edit(t, data, tt.edit))); err == nil {
			t.Errorf("%s: ReadHFGreedy = %d prompts, want error", tt.name, len(g.Prompts))
		}
	}
}
