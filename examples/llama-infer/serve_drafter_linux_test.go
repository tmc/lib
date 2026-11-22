//go:build linux && !tpu

package main

import (
	"context"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

// oracleDrafter drafts from a known greedy continuation, getting every
// third token wrong, and checks what the backend reports to it.
type oracleDrafter struct {
	t         *testing.T
	b         *serveBackend
	reference []int32 // token at each position after the prompt
	start     int     // position of reference[0]
	ran, spec int
	verified  int
	drafted   int
	features  bool
}

func (d *oracleDrafter) Ran(rows []serveRow, verify bool) {
	d.ran++
	if verify {
		d.spec++
	}
	var feats []float32
	err := d.b.step.dev.WithContext(func() error {
		var err error
		feats, err = d.b.step.tapFeatures(len(rows))
		return err
	})
	if err != nil {
		d.t.Errorf("tapFeatures: %v", err)
		return
	}
	if len(feats) != len(rows)*len(d.b.step.tap.layers)*d.b.step.cfg.HiddenSize {
		d.t.Errorf("tapFeatures: %d values for %d rows", len(feats), len(rows))
	}
	for _, v := range feats {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			d.t.Error("tapFeatures: non-finite feature")
			return
		}
	}
	d.features = true
}

func (d *oracleDrafter) Draft(slot int, gen uint64, current int32, pos, k int) []int32 {
	i := pos + 1 - d.start
	if i < 0 || i >= len(d.reference) {
		return nil
	}
	draft := slices.Clone(d.reference[i:min(len(d.reference), i+k)])
	for j := 2; j < len(draft); j += 3 {
		draft[j]++
	}
	d.drafted += len(draft)
	return draft
}

func (d *oracleDrafter) Verified(slot int, gen uint64, accepted int) { d.verified += accepted }

// TestServeDrafterGreedyParity decodes a prompt plainly, then again with a
// drafter in trySpeculate, and checks the tokens match.
func TestServeDrafterGreedyParity(t *testing.T) {
	path := os.Getenv("LLAMA_QWEN3_MODEL_PATH")
	if os.Getenv("LLAMA_MEGAKERNEL_NATIVE") != "1" || path == "" {
		t.Skip("native: LLAMA_MEGAKERNEL_NATIVE=1 and LLAMA_QWEN3_MODEL_PATH required")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled without inherited GPU lock: %v", err)
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision, cfg.MaxSeqLen = "bf16", 512
	cfg.EOSTokenID, cfg.EOSTokenIDs = -1, nil
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	const generate = 40
	prompt := []int32{785, 6722, 315, 9625, 374, 12095, 13, 576, 6722, 315, 9856, 374}
	decode := func(d *oracleDrafter) []int32 {
		b, err := newTestServeBackend(t, eng, cfg, 1)
		if err != nil {
			t.Fatal(err)
		}
		defer b.Close()
		if d != nil {
			d.b = b
			if err := b.step.dev.WithContext(func() error {
				return b.step.setFeatureTap([]int{1, b.step.cfg.NumHiddenLayers / 2, b.step.cfg.NumHiddenLayers - 2})
			}); err != nil {
				t.Fatal(err)
			}
			b.setDrafter(d)
		}
		state := &continuousbatch.State{PromptTokenIDs: prompt, Limit: generate}
		r := b.PrefillBatch([]continuousbatch.PrefillRequest{{Context: context.Background(), State: state}})
		if r[0].Err != nil {
			t.Fatal(r[0].Err)
		}
		state.Current, state.Generated = r[0].Token.ID, 1
		out := []int32{state.Current}
		for state.Generated < generate {
			res := b.DecodeBatch(context.Background(), []*continuousbatch.State{state})[0]
			if res.Err != nil {
				t.Fatal(res.Err)
			}
			ids := []int32{res.Token.ID}
			if len(res.Tokens) > 0 {
				ids = ids[:0]
				for _, tok := range res.Tokens {
					ids = append(ids, tok.ID)
				}
			}
			out = append(out, ids...)
			state.Current = ids[len(ids)-1]
			state.Position += len(ids)
			state.Generated += len(ids)
		}
		return out[:generate]
	}
	want := decode(nil)
	d := &oracleDrafter{t: t, reference: want, start: len(prompt)}
	got := decode(d)
	if !slices.Equal(got, want) {
		t.Fatalf("drafted decode\n%v\nplain decode\n%v", got, want)
	}
	if d.spec == 0 || d.drafted == 0 || !d.features {
		t.Fatalf("drafter not used: ran %d speculative %d drafted %d", d.ran, d.spec, d.drafted)
	}
	t.Logf("steps %d speculative %d drafted %d accepted %d", d.ran, d.spec, d.drafted, d.verified)
}
