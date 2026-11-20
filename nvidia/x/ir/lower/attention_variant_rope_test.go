package lower

import (
	"math"
	"math/rand/v2"
	"strings"
	"testing"
)

// ropeRef rotates the first rd lanes of x, a head at position pos, in
// float64 with base theta. It reads no table, so it checks RoPETable as
// well as the kernel.
func ropeRef(x []float64, pos int, theta float64, rd int, interleaved bool) []float64 {
	out := append([]float64(nil), x...)
	half := rd / 2
	for i := range half {
		ang := float64(pos) * math.Pow(theta, -float64(2*i)/float64(rd))
		c, s := math.Cos(ang), math.Sin(ang)
		a, b := i, i+half
		if interleaved {
			a, b = 2*i, 2*i+1
		}
		out[a] = x[a]*c - x[b]*s
		out[b] = x[b]*c + x[a]*s
	}
	return out
}

const ropeTol = 1e-4

// TestQKNormRoPEKVAppendVariants checks a layer's local RoPE facts, its
// theta and rotary dim, through RoPETable and the emulated kernel against
// a float64 rotation, and that a mutant of each fact fails that check.
func TestQKNormRoPEKVAppendVariants(t *testing.T) {
	parallelTest(t)
	const (
		headDim = 64
		local   = 10000.0
		global  = 1000000.0
	)
	tests := []struct {
		name        string
		v           AttentionVariant
		interleaved bool
		mutant      func(AttentionVariant) AttentionVariant
	}{
		// Gemma 3: local layers rotate with base 1e4, global with 1e6.
		{"gemma3_local", AttentionVariant{Window: 1024, Theta: local}, false,
			func(v AttentionVariant) AttentionVariant { v.Theta = global; return v }},
		{"gemma3_global", AttentionVariant{Theta: global, RotaryDim: headDim}, false,
			func(v AttentionVariant) AttentionVariant { v.Theta = local; return v }},
		{"partial_rotary", AttentionVariant{Theta: local, RotaryDim: 32}, false,
			func(v AttentionVariant) AttentionVariant { v.RotaryDim = headDim; return v }},
		{"partial_rotary_interleaved", AttentionVariant{Theta: global, RotaryDim: 16}, true,
			func(v AttentionVariant) AttentionVariant { v.RotaryDim = headDim; return v }},
	}
	positions := []int32{3, 200, 517, 1000}
	const m, numHeads, kvHeads, pageSize = 4, 4, 2, 16
	r := rand.New(rand.NewPCG(90, 1))
	qkvStride := (numHeads + 2*kvHeads) * headDim
	qkv := randVals(r, m*qkvStride, 1)
	cacheElems := m * pageSize * kvHeads * headDim

	kernel := func(v AttentionVariant, interleaved bool) QKNormRoPEKVAppend {
		return QKNormRoPEKVAppend{Name: "qk_rope_var", NumHeads: numHeads, KVHeads: kvHeads, HeadDim: headDim,
			RotaryDim: v.RotaryDim, PageSize: pageSize, MaxPages: 1, InterleavedRoPE: interleaved, DType: F32}
	}
	run := func(t *testing.T, v AttentionVariant, interleaved bool) (q, k []float64) {
		t.Helper()
		kern := kernel(v, interleaved)
		if err := kern.CheckVariant(v); err != nil {
			t.Fatal(err)
		}
		tab, err := v.RoPETable(1024+1, headDim, interleaved)
		if err != nil {
			t.Fatal(err)
		}
		in := &QKNormRoPEKVInputs{
			QKV:         qkv,
			CosSinTable: tab,
			Positions:   positions,
			SeqIDs:      []int32{0, 1, 2, 3},
			KVPositions: []int32{0, 1, 2, 3},
			PageTable:   []int32{0, 1, 2, 3},
			KCache:      make([]float64, cacheElems),
			VCache:      make([]float64, cacheElems),
		}
		q, k, _ = runQKNormRoPEKVAppendEmu(t, kern, m, in)
		return q, k
	}
	// want returns the float64 rotation of every query head and of each
	// key head at its cache slot, the only entries the kernel writes.
	want := func(v AttentionVariant, interleaved bool) (q, k []float64) {
		rd := v.RotaryDim
		if rd == 0 {
			rd = headDim
		}
		q = make([]float64, m*numHeads*headDim)
		k = make([]float64, cacheElems)
		for row, pos := range positions {
			x := qkv[row*qkvStride : (row+1)*qkvStride]
			for h := range numHeads {
				copy(q[(row*numHeads+h)*headDim:], ropeRef(x[h*headDim:(h+1)*headDim], int(pos), v.Theta, rd, interleaved))
			}
			for h := range kvHeads {
				src := x[(numHeads+h)*headDim : (numHeads+h+1)*headDim]
				slot := row*pageSize + row // page row, offset row
				copy(k[(slot*kvHeads+h)*headDim:], ropeRef(src, int(pos), v.Theta, rd, interleaved))
			}
		}
		return q, k
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			wq, wk := want(tt.v, tt.interleaved)
			q, k := run(t, tt.v, tt.interleaved)
			eq, ek := maxAbsErr(q, wq), maxAbsErr(k, wk)
			if !(eq <= ropeTol && ek <= ropeTol) {
				t.Errorf("max |q - reference| = %g, max |k - reference| = %g, want <= %g", eq, ek, ropeTol)
			}
			t.Logf("max abs error q %.2e k %.2e", eq, ek)
			mv := tt.mutant(tt.v)
			q, k = run(t, mv, tt.interleaved)
			if e := max(maxAbsErr(q, wq), maxAbsErr(k, wk)); e <= ropeTol {
				t.Errorf("mutant %+v survived: max abs error %g", mv, e)
			} else {
				t.Logf("mutant %+v killed: %g", mv, e)
			}
		})
	}
	// The local and global layers of one model share one kernel. The
	// sources are built here, not taken from the subtests, so that the
	// check runs whichever subtests -run selects.
	var srcs [2]string
	for i, tt := range tests[:2] {
		src, err := kernel(tt.v, tt.interleaved).Source()
		if err != nil {
			t.Fatalf("%s: %v", tt.name, err)
		}
		if src == "" {
			t.Fatalf("%s: empty kernel source", tt.name)
		}
		srcs[i] = src
	}
	if srcs[0] != srcs[1] {
		t.Error("gemma3 local and global layers compile different kernels, want one")
	}
}

func TestAttentionVariantRoPETable(t *testing.T) {
	v := AttentionVariant{Theta: 10000, RotaryDim: 8}
	tab, err := v.RoPETable(3, 16, false)
	if err != nil {
		t.Fatal(err)
	}
	if len(tab) != 3*8 {
		t.Fatalf("len %d, want %d", len(tab), 3*8)
	}
	// Pair 1 at position 2: angle 2·1e4^(-2/8) = 0.2.
	if c, s := tab[2*8+1], tab[2*8+1+4]; math.Abs(float64(c)-math.Cos(0.2)) > 1e-7 || math.Abs(float64(s)-math.Sin(0.2)) > 1e-7 {
		t.Errorf("pair 1 at position 2: cos %v sin %v, want %v %v", c, s, math.Cos(0.2), math.Sin(0.2))
	}
	for _, tt := range []struct {
		name string
		v    AttentionVariant
		bad  string
	}{
		{"no_theta", AttentionVariant{RotaryDim: 8}, "theta"},
		{"odd_rotary", AttentionVariant{Theta: 1e4, RotaryDim: 7}, "rotary"},
	} {
		if _, err := tt.v.RoPETable(3, 16, false); err == nil || !strings.Contains(err.Error(), tt.bad) {
			t.Errorf("%s: error %v, want one naming %s", tt.name, err, tt.bad)
		}
	}
	k := QKNormRoPEKVAppend{Name: "r", NumHeads: 4, KVHeads: 2, HeadDim: 64, RotaryDim: 32, PageSize: 16, MaxPages: 1}
	if err := k.CheckVariant(AttentionVariant{Theta: 1e4}); err == nil || !strings.Contains(err.Error(), "rotates 64 lanes") {
		t.Errorf("full-head variant on a 32-lane kernel: error %v, want a refusal", err)
	}
	if err := k.CheckVariant(AttentionVariant{Theta: 1e4, RotaryDim: 32}); err != nil {
		t.Error(err)
	}
}
