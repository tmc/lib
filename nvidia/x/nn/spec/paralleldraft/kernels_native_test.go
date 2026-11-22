// SPDX-License-Identifier: Apache-2.0

package paralleldraft_test

import (
	"context"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/nn/spec"
	pd "github.com/tmc/lib/nvidia/x/nn/spec/paralleldraft"
)

// TestKernelsCompile compiles KernelSource with NVRTC, without a device.
func TestKernelsCompile(t *testing.T) {
	major, minor := cudatest.RequireNVRTC(t)
	if _, err := pd.Compile(major, minor); err != nil {
		t.Fatal(err)
	}
}

// gpu is one test's device, stream and loaded module.
type gpu struct {
	t   *testing.T
	dev *cuda.Device
	s   *cuda.Stream
	m   *pd.Module
}

func up[T any](g *gpu, host []T) cuda.Slice[T] {
	g.t.Helper()
	if len(host) == 0 {
		return cuda.Slice[T]{}
	}
	d, err := cuda.Alloc[T](g.dev, len(host))
	if err != nil {
		g.t.Fatal(err)
	}
	g.t.Cleanup(func() { d.Close() })
	if err := d.CopyFromHost(host); err != nil {
		g.t.Fatal(err)
	}
	return d
}

func alloc[T any](g *gpu, n int) cuda.Slice[T] {
	g.t.Helper()
	return up(g, make([]T, n))
}

func down[T any](g *gpu, d cuda.Slice[T]) []T {
	g.t.Helper()
	if err := g.s.Synchronize(context.Background()); err != nil {
		g.t.Fatal(err)
	}
	h := make([]T, d.Len())
	if err := d.CopyToHost(h); err != nil {
		g.t.Fatal(err)
	}
	return h
}

func vec(r *rand.Rand, n int, scale float32) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = (2*r.Float32() - 1) * scale
	}
	return v
}

func bitsEqual(a, b []float32) (int, bool) {
	if len(a) != len(b) {
		return -1, false
	}
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return i, false
		}
	}
	return 0, true
}

// maxRel returns the largest |a-b| / max(1, |b|).
func maxRel(a, b []float32) float64 {
	var m float64
	for i := range b {
		d := math.Abs(float64(a[i]-b[i])) / max(1, math.Abs(float64(b[i])))
		if math.IsNaN(d) {
			return math.Inf(1)
		}
		m = max(m, d)
	}
	return m
}

// margin returns the gap between the largest and second largest value.
func margin(x []float32) float32 {
	s := slices.Clone(x)
	slices.Sort(s)
	return s[len(s)-1] - s[len(s)-2]
}

// TestKernelsNative checks every kernel against its CPU reference on the
// device, at DNeo's Qwen3-4B shapes where they are cheap enough.
func TestKernelsNative(t *testing.T) {
	dev, _ := cudatest.RequireOwned(context.Background(), t)
	var m *pd.Module
	var s *cuda.Stream
	err := dev.WithContext(func() error {
		var err error
		if m, err = pd.Load(dev); err != nil {
			return err
		}
		s, err = dev.NewStream()
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		dev.WithContext(func() error { s.Close(); return m.Close() })
	})
	g := &gpu{t: t, dev: dev, s: s, m: m}
	r := rand.New(rand.NewPCG(2611, 21925))
	const width, layers = 2560, 7

	run := func(name string, f func(t *testing.T)) {
		t.Run(name, func(t *testing.T) {
			g.t = t
			if err := dev.WithContext(func() error { f(t); return nil }); err != nil {
				t.Fatal(err)
			}
		})
	}

	run("capture", func(t *testing.T) {
		const rows = 17
		src := vec(r, rows*width, 1)
		j := alloc[float32](g, (rows+3)*layers*width)
		if err := m.Capture(s, up(g, src), j, width, layers, 4, 3); err != nil {
			t.Fatal(err)
		}
		got := down(g, j)
		for row := range rows {
			at := ((3+row)*layers + 4) * width
			if i, ok := bitsEqual(got[at:at+width], src[row*width:(row+1)*width]); !ok {
				t.Fatalf("row %d differs at %d", row, i)
			}
		}
	})

	run("mofa", func(t *testing.T) {
		const rows = 33
		f := vec(r, rows*layers*width, 4)
		logits := vec(r, 36, 2)
		cand := make([]bool, 36)
		for _, l := range []int{0, 17, 21, 24, 28, 31, 35} {
			cand[l] = true
		}
		full, err := pd.MoFAWeights(logits, cand)
		if err != nil {
			t.Fatal(err)
		}
		w, _ := pd.Compact(full, cand)
		want, err := pd.MoFA(f, w, width)
		if err != nil {
			t.Fatal(err)
		}
		out := alloc[float32](g, rows*width)
		if err := m.MoFA(s, up(g, f), up(g, w), out, width); err != nil {
			t.Fatal(err)
		}
		if i, ok := bitsEqual(down(g, out), want); !ok {
			t.Fatalf("differs from reference at %d", i)
		}
	})

	for _, dynamic := range []bool{false, true} {
		run(map[bool]string{false: "conv2 static", true: "conv2 dynamic"}[dynamic], func(t *testing.T) {
			const rows, block, group = 48, 16, 16
			x := vec(r, rows*width, 3)
			base := vec(r, 2*width, 1)
			var dyn []float32
			if dynamic {
				p := vec(r, rows*4*(width/group), 1)
				var err error
				if dyn, _, err = pd.SplitConvProjection(p, width/group); err != nil {
					t.Fatal(err)
				}
			}
			want, err := pd.Conv2(x, width, block, base, dyn, group)
			if err != nil {
				t.Fatal(err)
			}
			out := alloc[float32](g, rows*width)
			if err := m.Conv2(s, up(g, x), up(g, base), up(g, dyn), out, width, block, group); err != nil {
				t.Fatal(err)
			}
			if i, ok := bitsEqual(down(g, out), want); !ok {
				t.Fatalf("differs from reference at %d", i)
			}
		})
	}

	h := pd.Heads{Query: 32, KV: 8, Dim: 128}
	for _, mode := range []pd.Mode{pd.PrefixOnly, pd.Causal, pd.Bidirectional} {
		run("attend "+mode.String(), func(t *testing.T) {
			const prefix, memory, block = 37, 5, 16
			ctx := prefix + memory
			q := vec(r, block*h.Query*h.Dim, 1)
			ck, cv := vec(r, ctx*h.KV*h.Dim, 1), vec(r, ctx*h.KV*h.Dim, 2)
			bk, bv := vec(r, block*h.KV*h.Dim, 1), vec(r, block*h.KV*h.Dim, 2)
			want, err := pd.Attend(q, append(slices.Clone(ck), bk...), append(slices.Clone(cv), bv...), pd.Mask(prefix, memory, block, mode), h)
			if err != nil {
				t.Fatal(err)
			}
			out := alloc[float32](g, len(q))
			if err := m.Attend(s, up(g, q), up(g, ck), up(g, cv), up(g, bk), up(g, bv), out, h, mode); err != nil {
				t.Fatal(err)
			}
			if d := maxRel(down(g, out), want); d > 2e-5 {
				t.Fatalf("max relative error %g > 2e-5", d)
			}
		})
	}

	run("dense encode", func(t *testing.T) {
		const w = 512
		f := vec(r, 3*w, 4)
		proj, norm := vec(r, w*3*w, 0.5), vec(r, w, 2)
		want, err := pd.DenseEncode(f, proj, norm, 1e-6)
		if err != nil {
			t.Fatal(err)
		}
		out := alloc[float32](g, w)
		if err := m.DenseEncode(s, up(g, f), up(g, proj), up(g, norm), alloc[float32](g, w), out, 1e-6); err != nil {
			t.Fatal(err)
		}
		if d := maxRel(down(g, out), want); d > 1e-4 {
			t.Fatalf("max relative error %g > 1e-4", d)
		}
	})

	run("markov rollout", func(t *testing.T) {
		const rows, vocab, rank, w = 8, 4099, 64, 256
		head := &pd.MarkovHead{Vocab: vocab, Rank: rank, Width: w, W1: vec(r, vocab*rank, 1), W2: vec(r, vocab*rank, 1), Confidence: vec(r, w+rank, 0.1)}
		logits, hidden := vec(r, rows*vocab, 3), vec(r, rows*w, 1)
		for _, threshold := range []float32{0, 0.5} {
			want, wantP, err := head.Rollout(logits, hidden, rows, 17, threshold)
			if err != nil {
				t.Fatal(err)
			}
			proposal, prob := alloc[int32](g, rows), alloc[float32](g, rows)
			length := alloc[uint32](g, 1)
			dh := pd.DeviceMarkovHead{Vocab: vocab, Rank: rank, Width: w, W1: up(g, head.W1), W2: up(g, head.W2), Confidence: up(g, head.Confidence)}
			if err := m.MarkovRollout(s, dh, up(g, logits), up(g, hidden), rows, 17, threshold, alloc[float32](g, vocab), proposal, prob, length); err != nil {
				t.Fatal(err)
			}
			n := int(down(g, length)[0])
			got := down(g, proposal)[:n]
			if n != len(want) {
				t.Fatalf("threshold %v: length %d, reference %d", threshold, n, len(want))
			}
			for i := range want {
				if int(got[i]) != want[i] {
					t.Fatalf("threshold %v: token %d = %d, reference %d", threshold, i, got[i], want[i])
				}
			}
			if d := maxRel(down(g, prob)[:len(wantP)], wantP); d > 1e-5 {
				t.Fatalf("confidence relative error %g", d)
			}
		}
	})

	run("folded rollout", func(t *testing.T) {
		const rows, vocab, w, rank, folded = 15, 5003, 256, 64, 64
		head := &pd.FoldedHead{
			Vocab: vocab, Width: w, Rank: rank, Folded: folded,
			HiddenProjection: vec(r, rank*w, 0.2), Codebook: vec(r, vocab*rank, 1),
			FoldedEmbed: vec(r, vocab*folded, 1), LatentProjection: vec(r, folded*rank, 0.2),
			OutProjection: vec(r, vocab*folded, 0.5), DSparkScale: vec(r, rows, 1), DF2Scale: vec(r, rows, 1),
		}
		base, hidden := vec(r, rows*vocab, 3), vec(r, rows*w, 1)
		want, err := head.Rollout(base, hidden, rows, 11)
		if err != nil {
			t.Fatal(err)
		}
		// Rows whose top two logits are within float error could flip; check
		// the reference margins are clear.
		prev := 11
		for i := range rows {
			proj, _ := head.Project(hidden[i*w : (i+1)*w])
			latent, _ := head.Latent(proj, prev, i)
			l, _ := head.Logits(base[i*vocab:(i+1)*vocab], latent, i)
			if margin(l) < 1e-3 {
				t.Fatalf("row %d margin %g too small for a token check; change the seed", i, margin(l))
			}
			prev = int(want[i])
		}
		dh := pd.DeviceFoldedHead{
			Vocab: vocab, Width: w, Rank: rank, Folded: folded,
			HiddenProjection: up(g, head.HiddenProjection), Codebook: up(g, head.Codebook), FoldedEmbed: up(g, head.FoldedEmbed),
			LatentProjection: up(g, head.LatentProjection), OutProjection: up(g, head.OutProjection),
			DSparkScale: up(g, head.DSparkScale), DF2Scale: up(g, head.DF2Scale),
		}
		proposal := alloc[int32](g, rows)
		if err := m.FoldedRollout(s, dh, up(g, base), up(g, hidden), rows, 11, alloc[float32](g, rank), alloc[float32](g, folded), alloc[float32](g, vocab), proposal); err != nil {
			t.Fatal(err)
		}
		if got := down(g, proposal); !slices.Equal(got, want) {
			t.Fatalf("proposal %v, reference %v", got, want)
		}
	})

	run("accept greedy", func(t *testing.T) {
		for _, tt := range []struct{ target, draft []int32 }{
			{[]int32{1, 2, 3, 4}, []int32{1, 2, 3}},
			{[]int32{1, 2, 3, 4}, []int32{1, 9, 3}},
			{[]int32{5, 2}, []int32{1}},
			{[]int32{6}, nil},
		} {
			want := spec.VerifyGreedy(tt.target, tt.draft)
			res := alloc[int32](g, 2)
			if err := m.AcceptGreedy(s, up(g, tt.target), up(g, tt.draft), res); err != nil {
				t.Fatal(err)
			}
			got := down(g, res)
			if int(got[0]) != want.AcceptedCount || got[1] != want.BonusToken {
				t.Errorf("%v vs %v: got %v, VerifyGreedy %d %d", tt.target, tt.draft, got, want.AcceptedCount, want.BonusToken)
			}
		}
	})

	run("backbone", func(t *testing.T) {
		for _, tt := range []struct {
			mode  pd.Mode
			group int
		}{{pd.PrefixOnly, 16}, {pd.PrefixOnly, 0}, {pd.Causal, 16}} {
			b := deviceTestBackbone(r, tt.mode, tt.group)
			const block, prefix, memory = 6, 9, 3
			w := b.Layers[0].Width
			x, feats := vec(r, block*w, 1), vec(r, (prefix+memory)*w, 1)
			positions := []int{20, 21, 22, 23, 24, 25}
			ctxPos := []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 18, 19, 20}
			want, err := b.Forward(x, feats, positions, ctxPos)
			if err != nil {
				t.Fatal(err)
			}
			db, err := pd.UploadBackbone(dev, b)
			if err != nil {
				t.Fatal(err)
			}
			defer db.Close()
			c, err := pd.NewDeviceContext(dev, db, 32)
			if err != nil {
				t.Fatal(err)
			}
			defer c.Close()
			bs, err := pd.NewBackboneScratch(dev, db, 16)
			if err != nil {
				t.Fatal(err)
			}
			defer bs.Close()
			i32 := func(p []int) []int32 {
				out := make([]int32, len(p))
				for i, v := range p {
					out[i] = int32(v)
				}
				return out
			}
			if err := m.SetContext(s, db, c, up(g, feats[:prefix*w]), up(g, i32(ctxPos[:prefix])), 0); err != nil {
				t.Fatal(err)
			}
			c.Prefix = prefix
			if err := m.SetContext(s, db, c, up(g, feats[prefix*w:]), up(g, i32(ctxPos[prefix:])), prefix); err != nil {
				t.Fatal(err)
			}
			c.Memory = memory
			dx := up(g, x)
			if err := m.BackboneForward(s, db, c, dx, up(g, i32(positions)), bs); err != nil {
				t.Fatal(err)
			}
			if e := maxRel(down(g, dx), want); e > 1e-4 {
				t.Errorf("%v group %d: max relative error %.3g, want ≤ 1e-4", tt.mode, tt.group, e)
			}

			// Arguments that would slice past an allocation are errors, not panics.
			small, err := pd.NewBackboneScratch(dev, db, block-1)
			if err != nil {
				t.Fatal(err)
			}
			defer small.Close()
			if err := m.BackboneForward(s, db, c, dx, up(g, i32(positions)), small); err == nil {
				t.Errorf("BackboneForward with %d-row scratch for %d rows = nil, want an error", block-1, block)
			}
			over := *c
			over.Prefix, over.Memory = c.Capacity-1, 2
			if err := m.BackboneForward(s, db, &over, dx, up(g, i32(positions)), bs); err == nil {
				t.Error("BackboneForward past context capacity = nil, want an error")
			}
			over = *c
			over.Capacity = 2 * c.Capacity
			if err := m.SetContext(s, db, &over, up(g, feats[:prefix*w]), up(g, i32(ctxPos[:prefix])), c.Capacity); err == nil {
				t.Error("SetContext past the cache allocation = nil, want an error")
			}
		}
	})

	run("dneo draft", func(t *testing.T) {
		const vocab, block, layers, stride = 50, 5, 3, 8
		b := deviceTestBackbone(r, pd.PrefixOnly, 16)
		w := b.Layers[0].Width
		bf := func(n int, scale float32) []float32 {
			x := vec(r, n, scale)
			for i := range x {
				x[i] = pd.RoundBF16(x[i])
			}
			return x
		}
		d := &pd.DNeo{
			Config:  pd.DNeoConfig{BlockSize: block, MaskToken: vocab - 1, Hidden: w, Vocab: vocab, TargetLayers: []int{0, 1, 2}},
			Weights: []float32{0.5, 0.3, 0.2}, Backbone: b,
			Head: &pd.FoldedHead{
				Vocab: vocab, Width: w, Rank: 8, Folded: 6,
				HiddenProjection: vec(r, 8*w, 0.3), Codebook: vec(r, vocab*8, 1), FoldedEmbed: vec(r, vocab*6, 1),
				LatentProjection: vec(r, 6*8, 0.3), OutProjection: vec(r, vocab*6, 0.5),
				DSparkScale: vec(r, block-1, 1), DF2Scale: vec(r, block-1, 1),
			},
		}
		embed := bf(vocab*w, 1)
		// Two target steps: 6 committed rows, then a verification of 4 rows
		// that accepts 1 draft, leaving 2 rows of memory.
		taps := [][]float32{bf(layers*stride*w, 1), bf(layers*stride*w, 1)}
		var ctxFeat []float32
		var ctxPos []int
		mix := func(tap []float32, rows, pos int) {
			for row := range rows {
				var f []float32
				for l := range layers {
					f = append(f, tap[(l*stride+row)*w:][:w]...)
				}
				m, err := pd.MoFA(f, d.Weights, w)
				if err != nil {
					t.Fatal(err)
				}
				ctxFeat, ctxPos = append(ctxFeat, m...), append(ctxPos, pos+row)
			}
		}
		mix(taps[0], 6, 0)
		mix(taps[1], 4, 6)
		const anchor = 7
		tokens := []int{anchor, vocab - 1, vocab - 1, vocab - 1, vocab - 1}
		var x []float32
		for _, tok := range tokens {
			x = append(x, embed[tok*w:][:w]...)
		}
		hidden, err := b.Forward(x, ctxFeat, []int{8, 9, 10, 11, 12}, ctxPos)
		if err != nil {
			t.Fatal(err)
		}
		var base []float32
		for i := 1; i < block; i++ {
			for v := range vocab {
				var sum float32
				for c := range w {
					sum += embed[v*w+c] * hidden[i*w+c]
				}
				base = append(base, sum)
			}
		}
		want, err := d.Head.Rollout(base, hidden[w:], block-1, anchor)
		if err != nil {
			t.Fatal(err)
		}

		dd, err := pd.NewDeviceDNeo(dev, m, s, d, up(g, pd.BF16Bits(embed)), up(g, pd.BF16Bits(embed)), 32, stride)
		if err != nil {
			t.Fatal(err)
		}
		defer dd.Close()
		for i, step := range []struct{ rows, committed, pos int }{{6, 6, 0}, {4, 2, 6}} {
			if err := dd.Stage(up(g, pd.BF16Bits(taps[i])), 0, step.rows, stride, step.pos); err != nil {
				t.Fatal(err)
			}
			if err := dd.Commit(step.committed, step.rows); err != nil {
				t.Fatal(err)
			}
		}
		if err := dd.Commit(1, 1); err == nil {
			t.Fatal("Commit of rows already committed = nil, want an error")
		}
		if err := dd.Stage(cuda.Slice[uint16]{}, 0, 1, stride, 8); err == nil {
			t.Fatal("Stage of an empty tap = nil, want an error")
		}
		got, err := dd.Draft(anchor, 8)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, want) {
			t.Fatalf("device draft %v, reference %v", got, want)
		}
		if _, err := dd.Draft(anchor, 9); err == nil {
			t.Error("draft past the committed context succeeded")
		}
	})
}

// deviceTestBackbone returns a two-layer backbone whose matrices are
// already bfloat16, so the device's rounding changes nothing.
func deviceTestBackbone(r *rand.Rand, mode pd.Mode, group int) *pd.Backbone {
	h := pd.Heads{Query: 4, KV: 2, Dim: 32}
	const w, ffn = 64, 96
	v := func(n int, s float32, bf bool) []float32 {
		x := vec(r, n, s)
		if bf {
			for i := range x {
				x[i] = pd.RoundBF16(x[i])
			}
		}
		return x
	}
	b := &pd.Backbone{Eps: 1e-6, Norm: v(w, 1, false), RoPE: pd.RoPE{Theta: 1e6, BF16Frequencies: true}}
	for range 2 {
		l := &pd.Layer{
			Heads: h, Width: w, FFN: ffn, Eps: 1e-6, Mode: mode,
			Q: v(h.Query*h.Dim*w, 0.2, true), K: v(h.KV*h.Dim*w, 0.2, true), V: v(h.KV*h.Dim*w, 0.2, true), O: v(w*h.Query*h.Dim, 0.2, true),
			QNorm: v(h.Dim, 1, false), KNorm: v(h.Dim, 1, false), InputNorm: v(w, 1, false), MLPNorm: v(w, 1, false),
			Gate: v(ffn*w, 0.2, true), Up: v(ffn*w, 0.2, true), Down: v(w*ffn, 0.2, true),
			Group: group,
		}
		if group > 0 {
			g := w / group
			l.AttnConvBase, l.MLPConvBase = v(4*w, 1, false), v(4*w, 1, false)
			l.AttnConvProjection, l.MLPConvProjection = v(4*g*w, 0.2, true), v(4*g*w, 0.2, true)
		}
		b.Layers = append(b.Layers, l)
	}
	return b
}
