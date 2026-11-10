package cudalower

import (
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudadtype"
)

// prefillCase is a PrefillAttention input: a chunk of n BF16 query rows at
// positions start .. start+n-1 over a cache of pages pages, with a permuted
// page table.
type prefillCase struct {
	a        PrefillAttention
	start, n int
	q, k, v  []float32
	table    []int32
}

func newPrefillCase(t *testing.T, a PrefillAttention, start, n int) prefillCase {
	t.Helper()
	rng := rand.New(rand.NewPCG(1, uint64(n)))
	rnd := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = cudadtype.BF16frombits(cudadtype.BF16bits(float32(rng.NormFloat64())))
		}
		return v
	}
	c := prefillCase{a: a, start: start, n: n, table: make([]int32, a.MaxPages)}
	for i, p := range rng.Perm(a.MaxPages) {
		c.table[i] = int32(p)
	}
	slots := a.MaxPages * a.PageSize
	if start+n > slots {
		t.Fatalf("%d positions exceed %d slots", start+n, slots)
	}
	c.q = rnd(n * a.NumHeads * a.HeadDim)
	c.k, c.v = rnd(slots*a.KVHeads*a.HeadDim), rnd(slots*a.KVHeads*a.HeadDim)
	return c
}

// run runs src, c.a's kernel or a mutant of it, on the emulator and returns
// the output. The output starts as NaN, so a row the kernel never writes
// shows.
func (c prefillCase) run(t *testing.T, src string) []float64 {
	t.Helper()
	grid, block := c.a.Grid(c.n)
	res := runEmu(t, src, fmt.Sprintf("eg_emu_launch(dim3(%d, %d, %d), dim3(%d), 0, %s, q, k_cache, v_cache, page_table, %d, %d, out)",
		grid[0], grid[1], grid[2], block[0], c.a.Name, c.start, c.n),
		emuBuf{"q", "uint16_t", toBF16Buf(c.q)},
		emuBuf{"k_cache", "uint16_t", toBF16Buf(c.k)},
		emuBuf{"v_cache", "uint16_t", toBF16Buf(c.v)},
		emuBuf{"page_table", "int32_t", i32Bytes(c.table)},
		emuBuf{"out", "uint16_t", poison(2 * c.n * c.a.NumHeads * c.a.HeadDim)})
	got := bytesU16(res["out"])
	out := make([]float64, len(got))
	for i, u := range got {
		out[i] = float64(cudadtype.BF16frombits(u))
	}
	return out
}

// reference returns the causal attention output in float64.
func (c prefillCase) reference() []float64 {
	a := c.a
	d, hq, hkv := a.HeadDim, a.NumHeads, a.KVHeads
	slot := func(p int) int { return int(c.table[p/a.PageSize])*a.PageSize + p%a.PageSize }
	scale := 1 / math.Sqrt(float64(d))
	out := make([]float64, c.n*hq*d)
	for i := range c.n {
		pos := c.start + i
		for h := range hq {
			kvh := h / (hq / hkv)
			qv := c.q[(i*hq+h)*d:][:d]
			s := make([]float64, pos+1)
			mx := math.Inf(-1)
			for p := range s {
				kv := c.k[(slot(p)*hkv+kvh)*d:][:d]
				for j := range d {
					s[p] += float64(qv[j]) * float64(kv[j])
				}
				s[p] *= scale
				mx = max(mx, s[p])
			}
			var sum float64
			for p := range s {
				s[p] = math.Exp(s[p] - mx)
				sum += s[p]
			}
			for j := range d {
				var o float64
				for p := range s {
					o += s[p] / sum * float64(c.v[(slot(p)*hkv+kvh)*d+j])
				}
				out[(i*hq+h)*d+j] = o
			}
		}
	}
	return out
}

func maxAbsErr(got, want []float64) float64 {
	var e float64
	for i := range want {
		d := math.Abs(got[i] - want[i])
		if math.IsNaN(d) {
			return math.NaN()
		}
		e = max(e, d)
	}
	return e
}

// prefillTol bounds max |out - reference|: P is rounded to BF16 before P·V,
// and out is BF16.
const prefillTol = 2e-2

func TestPrefillAttentionEmulated(t *testing.T) {
	parallelTest(t)
	tests := []struct {
		name        string
		hq, hkv, d  int
		start, n    int
		page, pages int
	}{
		{"gqa4_d128", 8, 2, 128, 5, 70, 16, 8},
		{"mha_d128_one_tile", 2, 2, 128, 0, 33, 16, 4},
		{"gqa8_d64_two_tiles", 8, 1, 64, 17, 128, 16, 12},
		// Llama-3.2-1B: 32 query heads over 8 KV heads of 64, 16-token
		// pages, a ragged chunk after 100 cached positions.
		{"llama1b_ctx100", 32, 8, 64, 100, 77, 16, 12},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			parallelTest(t)
			a := PrefillAttention{Name: "pfa_" + tt.name, NumHeads: tt.hq, KVHeads: tt.hkv, HeadDim: tt.d, PageSize: tt.page, MaxPages: tt.pages}
			src, err := a.CUDA()
			if err != nil {
				t.Fatal(err)
			}
			c := newPrefillCase(t, a, tt.start, tt.n)
			if e := maxAbsErr(c.run(t, src), c.reference()); !(e <= prefillTol) {
				t.Errorf("max |out - reference| = %g, want <= %g", e, prefillTol)
			}
		})
	}
}

// TestPrefillAttentionMutants checks that the emulated prefill kernel fails
// the float64 reference when it skips the wait for a step's K and V copies
// (the emulator lands cp.async data only at the wait), or when it lets a
// row attend positions after its own.
func TestPrefillAttentionMutants(t *testing.T) {
	parallelTest(t)
	a := PrefillAttention{Name: "pfa_mut", NumHeads: 32, KVHeads: 8, HeadDim: 64, PageSize: 16, MaxPages: 12}
	src, err := a.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	c := newPrefillCase(t, a, 100, 77)
	want := c.reference()
	tests := []struct {
		name, old, repl string
	}{
		{"kv_wait",
			"        eg_cp_async_commit();\n        eg_cp_async_wait<0>();\n",
			"        eg_cp_async_commit();\n"},
		{"causal_mask",
			"key <= (hi ? pos1 : pos0)",
			"key < kv_end"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			parallelTest(t)
			if n := strings.Count(src, tt.old); n != 1 {
				t.Fatalf("%q appears %d times, want 1", tt.old, n)
			}
			msrc := strings.Replace(src, tt.old, tt.repl, 1)
			if e := maxAbsErr(c.run(t, msrc), want); e <= prefillTol {
				t.Errorf("mutant survived: max |out - reference| = %g", e)
			} else {
				t.Logf("mutant killed: max |out - reference| = %g", e)
			}
		})
	}
}

func TestPrefillAttentionErrors(t *testing.T) {
	ok := PrefillAttention{Name: "p", NumHeads: 8, KVHeads: 2, HeadDim: 128, PageSize: 16, MaxPages: 4}
	for _, tt := range []struct {
		name string
		mod  func(*PrefillAttention)
	}{
		{"no_name", func(a *PrefillAttention) { a.Name = "" }},
		{"heads", func(a *PrefillAttention) { a.NumHeads = 7 }},
		{"head_dim", func(a *PrefillAttention) { a.HeadDim = 96 }},
		{"page", func(a *PrefillAttention) { a.PageSize = 0 }},
	} {
		a := ok
		tt.mod(&a)
		if _, err := a.CUDA(); err == nil {
			t.Errorf("%s: no error", tt.name)
		}
	}
	if _, err := ok.CUDA(); err != nil {
		t.Error(err)
	}
}
