package main

import (
	"math/rand/v2"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
)

// skinnyConfig is a small Llama whose projections fit the skinny GEMMs of
// targets without tcgen05: K a multiple of 256.
var skinnyConfig = ModelConfig{
	ModelType:         "llama",
	HiddenSize:        256,
	IntermediateSize:  512,
	NumHiddenLayers:   2,
	NumAttentionHeads: 4,
	NumKeyValueHeads:  1,
	VocabSize:         256,
	RmsNormEps:        1e-5,
	RopeTheta:         10000,
	MaxSeqLen:         16,
}

// TestEgraphTailCounters checks that the temporaries zeroed before the first
// launch are exactly the counters cudalower declares for its fused gemm tails,
// named <gemm>_count, one int32 each, and that a target whose plans fuse no
// tails has none.
func TestEgraphTailCounters(t *testing.T) {
	for _, tt := range []struct {
		target string
		want   int // counters in the post plan
	}{
		{"sm_121a", 2}, // o_proj+residual→ffn norm, down+residual→next norm
		{"L40S", 2},    // sm_89; its products differ in SM count
		{"sm_100a", 0}, // tcgen05 gemms, norms as launches of their own
	} {
		cfg := skinnyConfig
		plans, err := buildEgraphPlans(&cfg, false, egraphOptions{Profile: targetProfile(t, tt.target), Attn: true, AttnSplits: 2, PrefillRows: -1})
		if err != nil {
			t.Fatal(err)
		}
		eg := &egraphDecoder{plans: plans}
		for _, p := range eg.planList() {
			got, err := egraphTailCounters(p)
			if err != nil {
				t.Fatal(err)
			}
			want := make(map[string]bool)
			for _, k := range p.Kernels {
				if k.GEMM != nil && k.GEMM.Tail != nil {
					want[k.GEMM.Name+"_count"] = true
				}
			}
			for _, tmp := range p.Temps {
				if got[tmp.Name] != want[tmp.Name] {
					t.Errorf("%s %s: temporary %s (%v %v): counter %v, want %v", tt.target, p.Name, tmp.Name, tmp.DType, tmp.Shape, got[tmp.Name], want[tmp.Name])
				}
				if want[tmp.Name] && (tmp.DType != cudalower.I32 || len(tmp.Shape) != 1 || tmp.Shape[0] != 1) {
					t.Errorf("%s %s: counter %s is %v %v, want one int32", tt.target, p.Name, tmp.Name, tmp.DType, tmp.Shape)
				}
				delete(want, tmp.Name)
			}
			for n := range want {
				t.Errorf("%s %s: counter %s is not a temporary", tt.target, p.Name, n)
			}
			if p == plans.post && len(got) != tt.want {
				t.Errorf("%s %s: %d tail counters, want %d", tt.target, p.Name, len(got), tt.want)
			}
		}
	}
}

// TestEgraphDecoderSkinnyEmulated runs greedy decode steps of the sm_121a
// (GB10) e-graph decoder, whose projections are skinny gemms with the next
// RMSNorm fused as a tail, through cudahostemu and checks each step's logits
// and token against the CPU reference [Forward]. A control run with the
// tail counters poisoned, as an uninitialized allocation may leave them,
// must disagree: each tail then runs on the wrong launch or not at all.
func TestEgraphDecoderSkinnyEmulated(t *testing.T) {
	if testing.Short() {
		t.Skip("emulates a whole decode step on the host")
	}
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skip("no host C++ compiler; emulated decode not run")
	}
	cfg := skinnyConfig
	w := randomBF16Weights(&cfg, rand.New(rand.NewPCG(5, 8)))
	const target = "sm_121a"
	const first = 7

	// run decodes steps tokens and returns the worst logit error relative
	// to the largest reference logit, and the step it occurred at,
	// teacher-forcing the emulated tokens into the reference.
	run := func(t *testing.T, steps int, poisonCounters bool) (worst float64, at int, toks, refs []int32) {
		e := newEmuDecoder(t, &cfg, w, egraphOptions{Profile: targetProfile(t, target), Attn: true, AttnSplits: 2}, false)
		tails := 0
		for _, p := range e.eg.decodePlans() {
			for _, k := range p.Kernels {
				if k.GEMM != nil && k.GEMM.Tail != nil {
					tails++
				}
			}
			counters, err := egraphTailCounters(p)
			if err != nil {
				t.Fatal(err)
			}
			if poisonCounters {
				for i, b := range e.bufs {
					if counters[b.Name] {
						e.bufs[i].Data = cudahostemu.Poison(len(b.Data))
					}
				}
			}
		}
		if tails == 0 {
			t.Fatalf("%s: no gemm carries a fused tail", target)
		}
		got, toks := e.run(t, first, steps)
		kv := NewKVCacheState(cfg.NumHiddenLayers, cfg.MaxSeqLen, cfg.NumKeyValueHeads*cfg.HeadDim())
		tok := int32(first)
		for pos := range steps {
			want := Forward(w, &cfg, kv, tok, pos)
			d, scale := maxAbsDiff(got[pos], want)
			if d/scale > worst || pos == 0 {
				worst, at = d/scale, pos
			}
			ref := argmax(want)
			refs = append(refs, ref)
			if toks[pos] != ref && d <= 0.02*scale {
				// Accept a different token only where the reference's top
				// two are closer than the BF16 activations can resolve.
				if margin := want[ref] - want[toks[pos]]; float64(margin) > 0.02*scale {
					return 1, pos, toks, refs
				}
			}
			tok = toks[pos]
		}
		return worst, at, toks, refs
	}

	worst, at, toks, refs := run(t, 2, false)
	if worst > 0.02 {
		t.Fatalf("step %d: logits differ by %.3g of max |logit|; tokens %v, reference %v", at, worst, toks, refs)
	}
	t.Logf("EMULATED %s decode, 2 steps: tokens %v, reference %v; worst logit error %.3g of max |logit|", target, toks, refs, worst)

	t.Run("control", func(t *testing.T) {
		worst, at, toks, _ := run(t, 1, true)
		if !(worst > 0.02) && worst == worst {
			t.Fatalf("poisoned tail counters went undetected: worst logit error %.3g of max |logit|, tokens %v", worst, toks)
		}
		t.Logf("control: poisoned tail counters detected at step %d (logit error %.3g of max |logit|)", at, worst)
	})
}
