// SPDX-License-Identifier: Apache-2.0

package paralleldraft

import (
	"encoding/json"
	"fmt"
	"hash/crc32"
	"math"
	"os"
	"strings"
	"testing"
)

// dneoGolden is a tiny DNeo drafter with random weights, run by the released
// DNeo reference code (modeling_dneo.py, transformers 4.57.1, torch CPU,
// float32 with bfloat16 rotary frequencies): hidden 32, 4 query and 2 KV
// heads of 8, FFN 48, 2 layers, block 4, conv group 8, 6 target layers of
// which 0, 3 and 5 are candidates, a 5-row prefix and 2 memory rows at
// positions 5 and 6.
type dneoGolden struct {
	State                 map[string][]float32 `json:"-"`
	Mask                  []int
	Sizes                 map[string]int
	Prefix, Memory, Block []float32
	Hidden                []float32
	HiddenNoMemory        []float32 `json:"hidden_no_memory"`
	Base                  []float32
	Logits                [][]float32
	AnchorToken           int `json:"anchor_token"`
}

func readDNeoGolden(t *testing.T) dneoGolden {
	t.Helper()
	b, err := os.ReadFile("testdata/dneo_tiny.json")
	if err != nil {
		t.Fatal(err)
	}
	var g dneoGolden
	if err := json.Unmarshal(b, &g); err != nil {
		t.Fatal(err)
	}
	g.State = make(map[string][]float32)
	for name, size := range g.Sizes {
		x := crc32.ChecksumIEEE([]byte(name))
		v := make([]float32, size)
		for i := range v {
			x = 1664525*x + 1013904223
			v[i] = float32(int32(x>>16)-32768) / 65536
			if strings.HasSuffix(name, "norm.weight") {
				v[i]++
			}
		}
		g.State[name] = v
	}
	return g
}

// TestReleasedDNeoParity runs the golden drafter through MoFA, Layer,
// Backbone and FoldedHead and compares with the released code.
func TestReleasedDNeoParity(t *testing.T) {
	g := readDNeoGolden(t)
	const (
		width, targets, prefix, memory, block = 32, 6, 5, 2, 4
		vocab, rank, folded                   = 50, 8, 6
	)
	st := func(name string) []float32 {
		v, ok := g.State[name]
		if !ok {
			t.Fatalf("golden lacks %s", name)
		}
		return v
	}
	cand := make([]bool, targets)
	for i, m := range g.Mask {
		cand[i] = m != 0
	}
	full, err := MoFAWeights(st("conditioner.router_logits"), cand)
	if err != nil {
		t.Fatal(err)
	}
	w, layers := Compact(full, cand)
	// The golden holds all 6 target layers per row; keep the candidates,
	// as a journal capturing only them would.
	pick := func(rows []float32) []float32 {
		var out []float32
		for r := 0; r < len(rows)/(targets*width); r++ {
			for _, l := range layers {
				out = append(out, rows[(r*targets+l)*width:][:width]...)
			}
		}
		return out
	}
	pctx, err := MoFA(pick(g.Prefix), w, width)
	if err != nil {
		t.Fatal(err)
	}
	mctx, err := MoFA(pick(g.Memory), w, width)
	if err != nil {
		t.Fatal(err)
	}
	bb := &Backbone{Norm: st("draft.norm.weight"), Eps: 1e-6, RoPE: RoPE{Theta: 1e6, BF16Frequencies: true}}
	for i := range 2 {
		p := func(s string) []float32 { return st(fmt.Sprintf("draft.layers.%d.%s", i, s)) }
		bb.Layers = append(bb.Layers, &Layer{
			Heads: Heads{Query: 4, KV: 2, Dim: 8}, Width: width, FFN: 48, Eps: 1e-6, Mode: PrefixOnly,
			Q: p("q_proj.weight"), K: p("k_proj.weight"), V: p("v_proj.weight"), O: p("o_proj.weight"),
			QNorm: p("q_norm.weight"), KNorm: p("k_norm.weight"),
			InputNorm: p("input_layernorm.weight"), MLPNorm: p("post_attention_layernorm.weight"),
			Gate: p("mlp.gate_proj.weight"), Up: p("mlp.up_proj.weight"), Down: p("mlp.down_proj.weight"),
			Group:        8,
			AttnConvBase: p("attention_conv.base_kernel"), AttnConvProjection: p("attention_conv.kernel_projection.weight"),
			MLPConvBase: p("mlp_conv.base_kernel"), MLPConvProjection: p("mlp_conv.kernel_projection.weight"),
		})
	}
	positions := BlockPositions(prefix, block)
	tests := []struct {
		name    string
		context []float32
		ctxPos  []int
		want    []float32
	}{
		{"with memory", append(append([]float32(nil), pctx...), mctx...), []int{0, 1, 2, 3, 4, 5, 6}, g.Hidden},
		{"no memory", pctx, []int{0, 1, 2, 3, 4}, g.HiddenNoMemory},
	}
	var hidden []float32
	for _, tt := range tests {
		got, err := bb.Forward(g.Block, tt.context, positions, tt.ctxPos)
		if err != nil {
			t.Fatal(err)
		}
		d := maxAbs(got, tt.want)
		t.Logf("%s: hidden max abs error %.3g", tt.name, d)
		if d > 2e-5 {
			t.Errorf("%s: hidden max abs error %g > 2e-5", tt.name, d)
		}
		if hidden == nil {
			hidden = got
		}
	}
	if maxAbs(g.Hidden, g.HiddenNoMemory) < 1e-3 {
		t.Error("golden: memory does not change the hidden state; the memory case tests nothing")
	}

	head := &FoldedHead{
		Vocab: vocab, Width: width, Rank: rank, Folded: folded,
		HiddenProjection: st("ar_head.hidden_projection.weight"), Codebook: st("ar_head.predecessor_codebook.weight"),
		FoldedEmbed: st("ar_head.folded_token_embed.weight"), LatentProjection: st("ar_head.df2_latent_projection.weight"),
		OutProjection: st("ar_head.folded_out_proj.weight"),
		DSparkScale:   st("ar_head.dspark_logit_scale"), DF2Scale: st("ar_head.df2_logit_scale"),
	}
	prev := g.AnchorToken
	var tokens []int32
	for p := range block - 1 {
		h := hidden[(p+1)*width : (p+2)*width]
		proj, err := head.Project(h)
		if err != nil {
			t.Fatal(err)
		}
		latent, err := head.Latent(proj, prev, p)
		if err != nil {
			t.Fatal(err)
		}
		logits, err := head.Logits(g.Base[p*vocab:(p+1)*vocab], latent, p)
		if err != nil {
			t.Fatal(err)
		}
		if d := maxAbs(logits, g.Logits[p]); d > 1e-4 {
			t.Errorf("position %d: logits max abs error %g > 1e-4", p, d)
		}
		prev = int(Argmax(g.Logits[p]))
		tokens = append(tokens, int32(prev))
	}
	got, err := head.Rollout(g.Base, hidden[width:], block-1, g.AnchorToken)
	if err != nil {
		t.Fatal(err)
	}
	if fmt.Sprint(got) != fmt.Sprint(tokens) {
		t.Errorf("Rollout = %v, released %v", got, tokens)
	}
}

func maxAbs(a, b []float32) float64 {
	if len(a) != len(b) {
		return math.Inf(1)
	}
	var m float64
	for i := range a {
		m = max(m, math.Abs(float64(a[i]-b[i])))
	}
	return m
}
