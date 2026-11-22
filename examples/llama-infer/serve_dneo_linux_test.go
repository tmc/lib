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
	"strings"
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

// dneoTest is the shared setup of the DNeo tests on Qwen3-4B.
type dneoTest struct {
	t       *testing.T
	eng     *ModelEngine
	cfg     Config
	ckpt    string
	limit   int
	prompts [][]int32
}

// newDNeoTest skips unless LLAMA_MEGAKERNEL_NATIVE=1 and the model and
// checkpoint are set, and tokenizes dneoPrompts.
func newDNeoTest(t *testing.T) *dneoTest {
	path, ckpt := os.Getenv("LLAMA_QWEN3_MODEL_PATH"), os.Getenv("LLAMA_DNEO_PATH")
	if os.Getenv("LLAMA_MEGAKERNEL_NATIVE") != "1" || path == "" || ckpt == "" {
		t.Skip("native: LLAMA_MEGAKERNEL_NATIVE=1, LLAMA_QWEN3_MODEL_PATH and LLAMA_DNEO_PATH required")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled without inherited GPU lock: %v", err)
	}
	d := &dneoTest{t: t, ckpt: ckpt, limit: 384}
	if v, err := strconv.Atoi(os.Getenv("LLAMA_DNEO_TOKENS")); err == nil && v > 0 {
		d.limit = v
	}
	d.cfg = Llama3_2_1BConfig(path)
	d.cfg.Precision, d.cfg.MaxSeqLen = "bf16", 2048
	d.cfg.EOSTokenID, d.cfg.EOSTokenIDs = 151645, []int32{151645, 151643}
	var err error
	if d.eng, err = GetOrCompileEngine(d.cfg); err != nil {
		t.Fatal(err)
	}
	tok, err := LoadHFTokenizer(filepath.Join(path, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range dneoPrompts {
		ids, err := tok.Encode("<|im_start|>user\n" + p + "<|im_end|>\n<|im_start|>assistant\n")
		if err != nil {
			t.Fatal(err)
		}
		d.prompts = append(d.prompts, ids)
	}
	return d
}

// backend returns a one-slot serving backend closed at the end of the test.
func (d *dneoTest) backend() *serveBackend {
	b, err := newTestServeBackend(d.t, d.eng, d.cfg, 1)
	if err != nil {
		d.t.Fatal(err)
	}
	d.t.Cleanup(func() { b.Close() })
	return b
}

// drafter attaches the DNeo drafter to b.
func (d *dneoTest) drafter(b *serveBackend) *serveDNeo {
	sd, err := newServeDNeo(b, d.ckpt)
	if err != nil {
		d.t.Fatal(err)
	}
	d.t.Cleanup(func() { sd.Close() })
	return sd
}

// A dneoRun is one greedy decode of a prompt.
type dneoRun struct {
	Arm     string  `json:"arm"`
	Prompt  int     `json:"prompt"`
	Rep     int     `json:"rep"`
	Tokens  int     `json:"tokens"`
	Steps   int     `json:"target_steps"`
	Seconds float64 `json:"decode_seconds"`
	out     []int32
}

// decode greedily decodes prompt i on b, timing the decode steps only, and
// logs a DNEO_RUN line. sd, if not nil, is b's drafter.
func (d *dneoTest) decode(b *serveBackend, sd *serveDNeo, arm string, i, rep int) dneoRun {
	t := d.t
	state := &continuousbatch.State{PromptTokenIDs: d.prompts[i], Limit: d.limit}
	r := b.PrefillBatch([]continuousbatch.PrefillRequest{{Context: context.Background(), State: state}})
	if r[0].Err != nil {
		t.Fatal(r[0].Err)
	}
	state.Current, state.Generated = r[0].Token.ID, 1
	out := []int32{state.Current}
	steps := 0
	start := time.Now()
	for state.Generated < d.limit && !b.cfg.IsEOS(state.Current) {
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
	if sd != nil && sd.Err != nil {
		t.Fatalf("drafter failed: %v", sd.Err)
	}
	x := dneoRun{Arm: arm, Prompt: i, Rep: rep, Tokens: len(out) - 1, Steps: steps, Seconds: el.Seconds(), out: out}
	j, _ := json.Marshal(x)
	t.Logf("DNEO_RUN %s", j)
	return x
}

// abba decodes prompt i twice on each of a and b, ABBA for even i and BAAB
// for odd i, and returns the runs of each.
func (d *dneoTest) abba(i int, a, b func(rep int) dneoRun) (ra, rb []dneoRun) {
	order := "ABBA"
	if i%2 == 1 {
		order = "BAAB"
	}
	for rep, arm := range order {
		if arm == 'A' {
			ra = append(ra, a(rep))
		} else {
			rb = append(rb, b(rep))
		}
	}
	if !slices.Equal(ra[0].out, ra[1].out) || !slices.Equal(rb[0].out, rb[1].out) {
		d.t.Errorf("prompt %d: repeated runs of one arm differ", i)
	}
	return ra, rb
}

// rate is the mean decode rate of runs, in tokens per second.
func rate(runs []dneoRun) float64 {
	var sum float64
	for _, r := range runs {
		sum += float64(r.Tokens) / r.Seconds
	}
	return sum / float64(len(runs))
}

// divergence returns the index of the first token where a and b differ,
// or -1 if they are equal.
func divergence(a, b []int32) int {
	if slices.Equal(a, b) {
		return -1
	}
	n := 0
	for n < min(len(a), len(b)) && a[n] == b[n] {
		n++
	}
	return n
}

// TestServeDNeoMeasure compares greedy decode of dneoPrompts on Qwen3-4B
// without a drafter (A) and with the DNeo drafter (B), as preregistered:
// both backends in one process, each prompt run ABBA or BAAB, decode time
// only. It logs one DNEO_RUN line per run and a DNEO_SUMMARY line with the
// per-prompt TPF and speedups; the analysis is done from those lines. Set
// LLAMA_QWEN3_MODEL_PATH to Qwen3-4B and LLAMA_DNEO_PATH to its DNeo
// checkpoint; LLAMA_DNEO_TOKENS caps each answer (default 384).
func TestServeDNeoMeasure(t *testing.T) {
	d := newDNeoTest(t)
	ar := d.backend()
	dn := d.backend()
	sd := d.drafter(dn)
	d.decode(ar, nil, "warm", 0, 0)
	d.decode(dn, sd, "warm", 0, 0)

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
	for i := range d.prompts {
		a, b := d.abba(i,
			func(rep int) dneoRun { return d.decode(ar, nil, "ar", i, rep) },
			func(rep int) dneoRun { return d.decode(dn, sd, "dneo", i, rep) })
		s := summary{Prompt: i, TPF: float64(b[0].Tokens) / float64(b[0].Steps), AR: rate(a), DNeo: rate(b)}
		s.Speedup = s.DNeo / s.AR
		s.Diverge = divergence(a[0].out, b[0].out)
		s.Equal = s.Diverge < 0
		logSum += math.Log(s.Speedup)
		j, _ := json.Marshal(s)
		t.Logf("DNEO_SUMMARY %s", j)
	}
	t.Logf("DNEO_GEOMEAN_SPEEDUP %.4f (point estimate; CIs from the DNEO_SUMMARY lines)", math.Exp(logSum/float64(len(d.prompts))))
}

// replayDrafter drafts a known continuation exactly, so every row a
// verification step accepts is the target's own choice at that row.
type replayDrafter struct {
	reference []int32 // token at each position after the prompt
	start     int     // position of reference[0]
}

func (d *replayDrafter) Ran([]serveRow, bool) {}

func (d *replayDrafter) Draft(slot int, gen uint64, current int32, pos, k int) []int32 {
	i := pos + 1 - d.start
	if i < 0 || i >= len(d.reference) {
		return nil
	}
	return slices.Clone(d.reference[i:min(len(d.reference), i+k)])
}

func (d *replayDrafter) Verified(int, uint64, int) {}

// TestServeDNeoLayeredControl separates drafter error from target
// numerics. Serving tests run without the megakernel, so autoregressive
// decode (the measurement's A arm) and DNeo's target both run the layered
// path; they differ in the feature tap DNeo's target carries and in the
// rows per step (one for decode, up to a block for verification). It
// decodes each prompt autoregressively without and with the tap and with
// DNeo, and where autoregressive and DNeo outputs differ logs the target's
// logit margin at the first differing token, recomputed with and without
// the tap. Where they differ it also decodes with a drafter that replays
// the autoregressive output exactly: if that run differs from
// autoregressive decode too, verification steps alone change the target's
// greedy choice. It also times tapped decode against DNeo, ABBA or BAAB per
// prompt. LLAMA_DNEO_PROMPTS selects prompts by index (comma-separated;
// default all).
func TestServeDNeoLayeredControl(t *testing.T) {
	d := newDNeoTest(t)
	prompts := make([]int, len(d.prompts))
	for i := range prompts {
		prompts[i] = i
	}
	if v := os.Getenv("LLAMA_DNEO_PROMPTS"); v != "" {
		prompts = prompts[:0]
		for _, f := range strings.Split(v, ",") {
			i, err := strconv.Atoi(f)
			if err != nil || i < 0 || i >= len(d.prompts) {
				t.Fatalf("LLAMA_DNEO_PROMPTS: bad prompt %q", f)
			}
			prompts = append(prompts, i)
		}
	}
	ar := d.backend() // the measurement's A arm
	tapped := d.backend()
	dn := d.backend()
	sd := d.drafter(dn)
	rp := d.backend()
	layers := sd.d.Config.TargetLayers
	if err := tapped.step.dev.WithContext(func() error { return tapped.step.setFeatureTap(layers) }); err != nil {
		t.Fatal(err)
	}
	if ar.step.mega != nil {
		t.Fatal("autoregressive backend has a megakernel; this control assumes the layered path")
	}
	d.decode(tapped, nil, "warm", 0, 0)
	d.decode(dn, sd, "warm", 0, 0)

	// margin recomputes the target's logits after prompt i and out[:n]: the
	// context as prefill steps, then token n-1 alone, with or without the
	// tap. It returns the top-1 minus top-2
	// logit and the logit of x minus that of y.
	vocab := d.eng.mCfg.VocabSize
	margin := func(i int, out []int32, n int, x, y int32, tap bool) (top, xy float64) {
		step, err := newTestServeStep(t, d.eng.dev, d.eng.memory, d.eng.weights, d.eng.mCfg, 1)
		if err != nil {
			t.Fatal(err)
		}
		defer step.close()
		err = step.dev.WithContext(func() error {
			if tap {
				return step.setFeatureTap(layers)
			}
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
		if err := step.setScaleLogits(true); err != nil {
			t.Fatal(err)
		}
		var rows []serveRow
		for j, id := range append(slices.Clone(d.prompts[i]), out[:n]...) {
			rows = append(rows, serveRow{token: id, pos: j})
		}
		last := rows[len(rows)-1:]
		for rows = rows[:len(rows)-1]; len(rows) > 0; {
			k := min(len(rows), step.prefillRows)
			if _, err := step.run(context.Background(), rows[:k], nil); err != nil {
				t.Fatal(err)
			}
			rows = rows[k:]
		}
		if _, err := step.run(context.Background(), last, []int{0}); err != nil {
			t.Fatal(err)
		}
		logits := make([]float32, vocab)
		if err := step.dev.WithContext(func() error { return step.logits.Slice(0, vocab).CopyToHost(logits) }); err != nil {
			t.Fatal(err)
		}
		return topMargin(logits), float64(logits[x]) - float64(logits[y])
	}

	type control struct {
		Prompt    int     `json:"prompt"`
		TapEqual  bool    `json:"dneo_equals_ar_tap"`
		VsTap     int     `json:"dneo_ar_tap_divergence"`
		VsAR      int     `json:"dneo_ar_divergence"`
		TapVsAR   int     `json:"ar_tap_ar_divergence"`
		ARToken   int32   `json:"ar_token,omitempty"`
		DNeoToken int32   `json:"dneo_token,omitempty"`
		Top       float64 `json:"top_margin,omitempty"`
		Diff      float64 `json:"logit_ar_minus_dneo,omitempty"`
		TapTop    float64 `json:"tap_top_margin,omitempty"`
		TapDiff   float64 `json:"tap_logit_ar_minus_dneo,omitempty"`
		Replay    *int    `json:"replay_ar_divergence,omitempty"`
		ReplayAt  *int32  `json:"replay_token_at_dneo_divergence,omitempty"`
		TPF       float64 `json:"dneo_tpf"`
		Tapped    float64 `json:"ar_tap_tok_s"`
		DNeo      float64 `json:"dneo_tok_s"`
		Speedup   float64 `json:"speedup_vs_ar_tap"`
	}
	for _, i := range prompts {
		m := d.decode(ar, nil, "ar", i, 0)
		a, b := d.abba(i,
			func(rep int) dneoRun { return d.decode(tapped, nil, "ar-tap", i, rep) },
			func(rep int) dneoRun { return d.decode(dn, sd, "dneo", i, rep) })
		c := control{
			Prompt:  i,
			VsTap:   divergence(a[0].out, b[0].out),
			VsAR:    divergence(m.out, b[0].out),
			TapVsAR: divergence(m.out, a[0].out),
			TPF:     float64(b[0].Tokens) / float64(b[0].Steps),
			Tapped:  rate(a),
			DNeo:    rate(b),
		}
		c.TapEqual = c.VsTap < 0
		c.Speedup = c.DNeo / c.Tapped
		if n := c.VsAR; n > 0 && n < len(m.out) && n < len(b[0].out) {
			c.ARToken, c.DNeoToken = m.out[n], b[0].out[n]
			c.Top, c.Diff = margin(i, m.out, n, c.ARToken, c.DNeoToken, false)
			c.TapTop, c.TapDiff = margin(i, m.out, n, c.ARToken, c.DNeoToken, true)
			rd := &replayDrafter{reference: m.out, start: len(d.prompts[i])}
			rp.setDrafter(rd)
			r := d.decode(rp, nil, "replay", i, 0)
			rp.setDrafter(nil)
			v := divergence(m.out, r.out)
			c.Replay = &v
			if n < len(r.out) {
				c.ReplayAt = &r.out[n]
			}
		}
		if !c.TapEqual {
			t.Errorf("prompt %d: DNeo and tapped decode differ at token %d", i, c.VsTap)
		}
		j, _ := json.Marshal(c)
		t.Logf("DNEO_CONTROL %s", j)
	}
}
