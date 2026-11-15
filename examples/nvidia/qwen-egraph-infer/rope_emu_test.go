package main

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
)

// ropeCase is one QwenFusedRoPEStoreKV launch.
type ropeCase struct {
	headDim, qHeads, kvHeads, pos int
}

// ropeCases are Qwen2.5's head sizes with grouped KV heads, at position
// 0, where the rotation is the identity, and at positions where it is not.
var ropeCases = []ropeCase{
	{64, 4, 2, 0}, {64, 4, 2, 1}, {64, 4, 2, 7}, {128, 4, 2, 513}, {128, 2, 2, 100},
}

const (
	ropeTheta  = 1e6
	ropeMaxSeq = 520
	ropeTol    = 1e-3
)

// rotateHalf returns x, one head of headDim elements, rotated to pos as
// Hugging Face's Qwen2 and Qwen3 rotate it: element i pairs with element
// i+headDim/2, with angle pos·theta^(-2i/headDim), in float64.
func rotateHalf(x []float32, pos int) []float64 {
	d := len(x)
	out := make([]float64, d)
	for i := range d / 2 {
		a := float64(pos) * math.Pow(ropeTheta, -float64(2*i)/float64(d))
		c, s := math.Cos(a), math.Sin(a)
		x1, x2 := float64(x[i]), float64(x[i+d/2])
		out[i] = x1*c - x2*s
		out[i+d/2] = x2*c + x1*s
	}
	return out
}

// rotateInterleaved is rotateHalf with element 2i paired with 2i+1.
func rotateInterleaved(x []float32, pos int) []float64 {
	d := len(x)
	out := make([]float64, d)
	for i := range d / 2 {
		a := float64(pos) * math.Pow(ropeTheta, -float64(2*i)/float64(d))
		c, s := math.Cos(a), math.Sin(a)
		x1, x2 := float64(x[2*i]), float64(x[2*i+1])
		out[2*i] = x1*c - x2*s
		out[2*i+1] = x1*s + x2*c
	}
	return out
}

// ropeResult is how far one launch's outputs are from a reference.
type ropeResult struct {
	maxErr float64 // over Q, K and the K cache slot at pos
	bad    int     // V cache slot elements not equal to V, and cache elements outside pos written
}

// ropeRun runs QwenFusedRoPEStoreKV from src for every case, as
// ForwardToken launches it, and compares the outputs with ref.
func ropeRun(t *testing.T, src string, cases []ropeCase, ref func([]float32, int) []float64) []ropeResult {
	t.Helper()
	r := rand.New(rand.NewPCG(3, 4))
	randVec := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(r.NormFloat64())
		}
		return v
	}
	var bufs []cudahostemu.Buffer
	var launch []string
	var qs, ks, vs [][]float32
	for c, tt := range cases {
		q, k, v := randVec(tt.qHeads*tt.headDim), randVec(tt.kvHeads*tt.headDim), randVec(tt.kvHeads*tt.headDim)
		qs, ks, vs = append(qs, q), append(ks, k), append(vs, v)
		cache := 4 * tt.kvHeads * ropeMaxSeq * tt.headDim
		bufs = append(bufs,
			cudahostemu.Buffer{Name: fmt.Sprint("q", c), CType: "float", Data: f32Bytes(q)},
			cudahostemu.Buffer{Name: fmt.Sprint("k", c), CType: "float", Data: f32Bytes(k)},
			cudahostemu.Buffer{Name: fmt.Sprint("v", c), CType: "float", Data: f32Bytes(v)},
			cudahostemu.Buffer{Name: fmt.Sprint("kc", c), CType: "float", Data: cudahostemu.Poison(cache)},
			cudahostemu.Buffer{Name: fmt.Sprint("vc", c), CType: "float", Data: cudahostemu.Poison(cache)},
		)
		launch = append(launch, fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(%d), 0, QwenFusedRoPEStoreKV, q%d, k%d, v%d, kc%d, vc%d, %d, %d, %d, %d, __uint_as_float(%#xu), %d)",
			tt.qHeads, tt.headDim/2, c, c, c, c, c, tt.pos, tt.qHeads, tt.kvHeads, tt.headDim, math.Float32bits(ropeTheta), ropeMaxSeq))
	}
	out := emuRun(t, src, strings.Join(launch, ";\n    "), bufs)
	f32 := func(b []byte, i int) float32 { return math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:])) }
	res := make([]ropeResult, len(cases))
	for c, tt := range cases {
		d := tt.headDim
		maxErr := func(got []byte, base int, want []float64) {
			for i, w := range want {
				if e := math.Abs(float64(f32(got, base+i)) - w); !(e <= res[c].maxErr) {
					res[c].maxErr = e
				}
			}
		}
		for h := range tt.qHeads {
			maxErr(out[fmt.Sprint("q", c)], h*d, ref(qs[c][h*d:(h+1)*d], tt.pos))
		}
		kc, vc := out[fmt.Sprint("kc", c)], out[fmt.Sprint("vc", c)]
		for h := range tt.kvHeads {
			want := ref(ks[c][h*d:(h+1)*d], tt.pos)
			maxErr(out[fmt.Sprint("k", c)], h*d, want)
			maxErr(kc, (h*ropeMaxSeq+tt.pos)*d, want)
			for i := range d {
				if f32(vc, (h*ropeMaxSeq+tt.pos)*d+i) != vs[c][h*d+i] {
					res[c].bad++
				}
			}
		}
		for i := range len(kc) / 4 {
			if (i/d)%ropeMaxSeq == tt.pos {
				continue
			}
			if binary.LittleEndian.Uint32(kc[4*i:]) != 0xffffffff || binary.LittleEndian.Uint32(vc[4*i:]) != 0xffffffff {
				res[c].bad++
			}
		}
	}
	return res
}

// TestQwenRoPEHost runs QwenFusedRoPEStoreKV, which every plan compiles
// the same, on the host against Hugging Face's rotate_half rotation in
// float64: it
// must rotate Q and K, store the rotated K and the unrotated V in the
// cache slot of each KV head at pos, and write no other slot.
func TestQwenRoPEHost(t *testing.T) {
	// Each case past position 0 must tell the two pairings apart.
	for _, tt := range ropeCases[1:] {
		x := make([]float32, tt.headDim)
		for i := range x {
			x[i] = float32(i%7) - 3
		}
		h, il := rotateHalf(x, tt.pos), rotateInterleaved(x, tt.pos)
		var diff float64
		for i := range h {
			diff = max(diff, math.Abs(h[i]-il[i]))
		}
		if diff < 0.1 {
			t.Fatalf("case %+v: pairings differ by %g; the case cannot discriminate", tt, diff)
		}
	}
	src := qwenSources(t)["fused"]
	half := ropeRun(t, src, ropeCases, rotateHalf)
	inter := ropeRun(t, src, ropeCases, rotateInterleaved)
	for c, tt := range ropeCases {
		t.Logf("%+v: max abs err %.3g vs rotate_half, %.3g vs interleaved", tt, half[c].maxErr, inter[c].maxErr)
		if !(half[c].maxErr <= ropeTol) {
			t.Errorf("%+v: max abs err %g from rotate_half, want <= %g", tt, half[c].maxErr, ropeTol)
		}
		if half[c].bad != 0 {
			t.Errorf("%+v: %d V cache or untouched cache elements wrong", tt, half[c].bad)
		}
	}
}
