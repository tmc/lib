package cudalower

import (
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudadtype"
)

// prefillCase is a PrefillAttention input: per request b, a chunk of
// ns[b] BF16 query rows at positions starts[b] .. starts[b]+ns[b]-1, packed
// back to back in q, over a page table row of MaxPages pages. The pages
// are a permutation of the pool, and a slot holding no position of its
// request holds NaN.
type prefillCase struct {
	a          PrefillAttention
	starts, ns []int
	q, k, v    []float32
	table      []int32
}

func newPrefillCase(t *testing.T, a PrefillAttention, start, n int) prefillCase {
	t.Helper()
	return newPrefillBatch(t, a, []int{start}, []int{n})
}

func newPrefillBatch(t *testing.T, a PrefillAttention, starts, ns []int) prefillCase {
	t.Helper()
	rows := 0
	for _, n := range ns {
		rows += n
	}
	rng := rand.New(rand.NewPCG(1, uint64(rows)))
	bf := func() float32 { return cudadtype.BF16frombits(cudadtype.BF16bits(float32(rng.NormFloat64()))) }
	batch := len(ns)
	c := prefillCase{a: a, starts: starts, ns: ns, table: make([]int32, batch*a.MaxPages)}
	for i, p := range rng.Perm(len(c.table)) {
		c.table[i] = int32(p)
	}
	row := a.KVHeads * a.HeadDim
	slots := len(c.table) * a.PageSize
	c.k, c.v = make([]float32, slots*row), make([]float32, slots*row)
	for i := range c.k {
		c.k[i], c.v[i] = float32(math.NaN()), float32(math.NaN())
	}
	for b := range batch {
		if starts[b]+ns[b] > a.MaxPages*a.PageSize {
			t.Fatalf("request %d: %d positions exceed %d", b, starts[b]+ns[b], a.MaxPages*a.PageSize)
		}
		for p := range starts[b] + ns[b] {
			s := c.slot(b, p)
			for i := range row {
				c.k[s*row+i], c.v[s*row+i] = bf(), bf()
			}
		}
	}
	c.q = make([]float32, rows*a.NumHeads*a.HeadDim)
	for i := range c.q {
		c.q[i] = bf()
	}
	return c
}

// slot returns the cache slot of request b's position p.
func (c prefillCase) slot(b, p int) int {
	return int(c.table[b*c.a.MaxPages+p/c.a.PageSize])*c.a.PageSize + p%c.a.PageSize
}

// run runs src, c.a's kernel or a mutant of it, on the emulator and returns
// the output. The output starts as NaN, so a row the kernel never writes
// shows.
func (c prefillCase) run(t *testing.T, src string) []float64 {
	t.Helper()
	var launch string
	bufs := []emuBuf{
		{"q", "uint16_t", toBF16Buf(c.q)},
		{"k_cache", "uint16_t", toBF16Buf(c.k)},
		{"v_cache", "uint16_t", toBF16Buf(c.v)},
		{"page_table", "int32_t", i32Bytes(c.table)},
	}
	if c.a.Batched {
		offsets := []int32{0}
		starts := make([]int32, len(c.ns))
		maxRows := 0
		for b, n := range c.ns {
			offsets = append(offsets, offsets[b]+int32(n))
			starts[b] = int32(c.starts[b])
			maxRows = max(maxRows, n)
		}
		grid, block := c.a.BatchedGrid(maxRows, len(c.ns))
		launch = fmt.Sprintf("eg_emu_launch(dim3(%d, %d, %d), dim3(%d), 0, %s, q, k_cache, v_cache, page_table, starts, row_offsets, out)",
			grid[0], grid[1], grid[2], block[0], c.a.Name)
		bufs = append(bufs, emuBuf{"starts", "int32_t", i32Bytes(starts)}, emuBuf{"row_offsets", "int32_t", i32Bytes(offsets)})
	} else {
		grid, block := c.a.Grid(c.ns[0])
		launch = fmt.Sprintf("eg_emu_launch(dim3(%d, %d, %d), dim3(%d), 0, %s, q, k_cache, v_cache, page_table, %d, %d, out)",
			grid[0], grid[1], grid[2], block[0], c.a.Name, c.starts[0], c.ns[0])
	}
	bufs = append(bufs, emuBuf{"out", "uint16_t", poison(2 * len(c.q))})
	res := runEmu(t, src, launch, bufs...)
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
	scale := 1 / math.Sqrt(float64(d))
	out := make([]float64, len(c.q))
	row0 := 0
	for b, n := range c.ns {
		for i := range n {
			pos := c.starts[b] + i
			for h := range hq {
				kvh := h / (hq / hkv)
				qv := c.q[((row0+i)*hq+h)*d:][:d]
				s := make([]float64, pos+1)
				mx := math.Inf(-1)
				for p := range s {
					kv := c.k[(c.slot(b, p)*hkv+kvh)*d:][:d]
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
						o += s[p] / sum * float64(c.v[(c.slot(b, p)*hkv+kvh)*d+j])
					}
					out[((row0+i)*hq+h)*d+j] = o
				}
			}
		}
		row0 += n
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

// TestPrefillAttentionBatched runs a batch of chunks, each with its own
// start, length and page table row, in one launch against the float64
// reference, and checks that mutants which take another request's
// position, page table, query rows or output rows fail it.
func TestPrefillAttentionBatched(t *testing.T) {
	parallelTest(t)
	a := PrefillAttention{Name: "pfa_batch", NumHeads: 32, KVHeads: 8, HeadDim: 64, PageSize: 16, MaxPages: 12, Batched: true}
	src, err := a.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	// A two-tile chunk after 50 positions, a fresh 1-row chunk, a ragged
	// chunk after 100, and a fresh full tile.
	c := newPrefillBatch(t, a, []int{50, 0, 100, 0}, []int{77, 1, 33, 64})
	want := c.reference()
	if e := maxAbsErr(c.run(t, src), want); !(e <= prefillTol) {
		t.Fatalf("max |out - reference| = %g, want <= %g", e, prefillTol)
	}
	tests := []struct {
		name, old, repl string
	}{
		{"request0_start", "starts[blockIdx.z]", "starts[0]"},
		{"request0_page_row", "    page_table += (size_t)blockIdx.z * 12;\n", ""},
		{"rows_not_offset", "    q += (size_t)row_base * HQ * D;\n", ""},
		// Every request writes request 0's rows; the poisoned output shows
		// the rows nobody wrote.
		{"out_not_offset", "    out += (size_t)row_base * HQ * D;\n", ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			parallelTest(t)
			if n := strings.Count(src, tt.old); n != 1 {
				t.Fatalf("%q appears %d times, want 1", tt.old, n)
			}
			if e := maxAbsErr(c.run(t, strings.Replace(src, tt.old, tt.repl, 1)), want); e <= prefillTol {
				t.Errorf("mutant survived: max |out - reference| = %g", e)
			} else {
				t.Logf("mutant killed: max |out - reference| = %g", e)
			}
		})
	}
}
