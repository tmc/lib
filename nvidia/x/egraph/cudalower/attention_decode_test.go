package cudalower

import (
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudadtype"
	"github.com/tmc/lib/nvidia/x/cudakv"
)

// decodeCase is a DecodeAttention input whose block tables come from a
// cudakv.BlockAllocator, grown one token at a time round robin so the
// requests' blocks interleave in the pool.
type decodeCase struct {
	a        DecodeAttention
	seqlens  []int32
	q, k, v  []float32
	table    []int32
	maxPages int
	av       AttentionVariant
	sinks    []float32 // a logit per query head when av has Sinks
}

func newDecodeCase(t *testing.T, a DecodeAttention, seqlens []int32, seed uint64) decodeCase {
	t.Helper()
	r := rand.New(rand.NewPCG(seed, uint64(len(seqlens))))
	c := decodeCase{a: a, seqlens: seqlens}
	blocks := 0
	for _, n := range seqlens {
		pages := (int(n) + a.PageSize - 1) / a.PageSize
		c.maxPages = max(c.maxPages, pages)
		blocks += pages
	}
	blocks += 3 // free blocks the kernel must not read
	alloc := cudakv.NewBlockAllocator(a.PageSize, blocks)
	for b := range seqlens {
		if err := alloc.AllocSequence(int64(b), nil, 0); err != nil {
			t.Fatal(err)
		}
	}
	for grew := true; grew; {
		grew = false
		for b, n := range seqlens {
			if l, _ := alloc.SequenceLength(int64(b)); l < int(n) {
				if err := alloc.AppendToken(int64(b)); err != nil {
					t.Fatal(err)
				}
				grew = true
			}
		}
	}
	c.table = make([]int32, len(seqlens)*c.maxPages)
	for b := range seqlens {
		for i := range c.table[b*c.maxPages : (b+1)*c.maxPages] {
			c.table[b*c.maxPages+i] = -1
		}
		for i, blk := range alloc.Table(int64(b)) {
			c.table[b*c.maxPages+i] = int32(blk)
		}
	}
	// NaN in every slot no request holds, as BF16 0xffff.
	row := a.KVHeads * a.HeadDim
	c.k = make([]float32, blocks*a.PageSize*row)
	c.v = make([]float32, len(c.k))
	for i := range c.k {
		c.k[i], c.v[i] = float32(math.NaN()), float32(math.NaN())
	}
	bf := func() float32 { return cudadtype.BF16frombits(cudadtype.BF16bits(float32(r.NormFloat64()))) }
	for b, n := range seqlens {
		for tok := range int(n) {
			slot := int(c.table[b*c.maxPages+tok/a.PageSize])*a.PageSize + tok%a.PageSize
			for i := range row {
				c.k[slot*row+i], c.v[slot*row+i] = bf(), bf()
			}
		}
	}
	c.q = make([]float32, len(seqlens)*a.NumHeads*a.HeadDim)
	for i := range c.q {
		c.q[i] = bf()
	}
	return c
}

func (c decodeCase) reference() ([]float64, error) {
	return c.a.Reference(c.q, c.k, c.v, c.table, c.maxPages, c.seqlens, c.av, c.sinks)
}

// run launches src (c.a's kernel and launcher, or a mutant of them)
// launches times with plan p and returns the output and the workspace.
func (c decodeCase) run(t *testing.T, src string, p DecodePlan, launches int) ([]float64, []byte) {
	t.Helper()
	batch := len(c.seqlens)
	ws := poison(c.a.WorkspaceBytes(batch, p.Splits))
	clear(ws[:c.a.counterBytes(batch)])
	av := ""
	if c.a.Variants != 0 {
		av = " " + c.av.CInit("sinks") + ","
	}
	one := fmt.Sprintf("%s_launch(%d, %d, q, k_cache, v_cache, block_table, %d, seqlens, %d,%s out, ws, nullptr)",
		c.a.Name, batch, p.Splits, c.maxPages, p.Chunk, av)
	launch := one
	for range launches - 1 {
		launch += ";\n    " + one
	}
	res := runEmu(t, src, launch,
		emuBuf{"q", "uint16_t", toBF16Buf(c.q)},
		emuBuf{"k_cache", "uint16_t", toBF16Buf(c.k)},
		emuBuf{"v_cache", "uint16_t", toBF16Buf(c.v)},
		emuBuf{"block_table", "int32_t", i32Bytes(c.table)},
		emuBuf{"seqlens", "int32_t", i32Bytes(c.seqlens)},
		emuBuf{"sinks", "float", f32Bytes(append(c.sinks[:len(c.sinks):len(c.sinks)], 0))},
		emuBuf{"out", "uint16_t", poison(2 * len(c.q))},
		emuBuf{"ws", "unsigned char", ws})
	return decode(BF16, res["out"]), res["ws"]
}

// worstHeadErr returns the largest relative L2 error over the (request,
// query head) rows of got, so one wrong head is not averaged away.
func worstHeadErr(got, want []float64, d int) float64 {
	var worst float64
	for i := 0; i < len(want); i += d {
		e := relErr(got[i:i+d], want[i:i+d])
		if math.IsNaN(e) {
			return e
		}
		worst = max(worst, e)
	}
	return worst
}

// decodeTol bounds worstHeadErr: out is BF16 (relative error 2⁻⁹ per
// value), accumulation is FP32.
const decodeTol = 4e-3

func TestDecodeAttentionEmulated(t *testing.T) {
	parallelTest(t)
	llama := DecodeAttention{NumHeads: 32, KVHeads: 8, HeadDim: 64, PageSize: 16}
	tests := []struct {
		name     string
		a        DecodeAttention
		seqlens  []int32
		chunk    int // keys per split; 0 means one split
		launches int
	}{
		{"llama1b_one_split", llama, []int32{37, 100, 1}, 0, 1},
		{"llama1b_uniform_2splits", llama, []int32{256, 256}, 128, 1},
		// 5, 1, 3 and 1 splits of 64 keys, launched twice: the counters
		// must be zero again after the first launch.
		{"llama1b_mixed_5splits", llama, []int32{300, 37, 129, 1}, 64, 2},
		// Splits that end mid-step and pages of one token.
		{"page1_chunk96", DecodeAttention{NumHeads: 8, KVHeads: 2, HeadDim: 64, PageSize: 1}, []int32{200, 97, 5}, 96, 1},
		{"g8_d128", DecodeAttention{NumHeads: 16, KVHeads: 2, HeadDim: 128, PageSize: 16}, []int32{200, 70}, 64, 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			parallelTest(t)
			a := tt.a
			a.Name = "dattn_" + tt.name
			src, err := a.Source()
			if err != nil {
				t.Fatal(err)
			}
			src = strings.TrimPrefix(src, Prelude)
			c := newDecodeCase(t, a, tt.seqlens, 7)
			want, err := c.reference()
			if err != nil {
				t.Fatal(err)
			}
			maxLen := 0
			for _, n := range tt.seqlens {
				maxLen = max(maxLen, int(n))
			}
			p := DecodePlan{Splits: 1, Chunk: maxLen}
			if tt.chunk > 0 {
				p = DecodePlan{Splits: (maxLen + tt.chunk - 1) / tt.chunk, Chunk: tt.chunk}
			}
			got, ws := c.run(t, src, p, tt.launches)
			if e := worstHeadErr(got, want, a.HeadDim); !(e <= decodeTol) {
				t.Errorf("worst head relative L2 error %.2e, want <= %.0e", e, decodeTol)
			} else {
				t.Logf("worst head relative L2 error %.2e", e)
			}
			for i, b := range ws[:a.counterBytes(len(tt.seqlens))] {
				if b != 0 {
					t.Fatalf("counter byte %d = %d after launch, want 0", i, b)
				}
			}
		})
	}
}

// TestDecodeAttentionMutants checks that the emulated decode kernel fails
// the float64 reference when the split merge does not wait for its peers'
// partials, when a step's K and V are read before their cp.async wait,
// when keys past a split's end are attended, and when one head's output
// is scaled by 1 + 1e-2 (the lane's perturbed-kernel control).
func TestDecodeAttentionMutants(t *testing.T) {
	parallelTest(t)
	a := DecodeAttention{Name: "dattn_mut", NumHeads: 32, KVHeads: 8, HeadDim: 64, PageSize: 16}
	src, err := a.Source()
	if err != nil {
		t.Fatal(err)
	}
	src = strings.TrimPrefix(src, Prelude)
	seqlens := []int32{300, 37, 129, 1}
	c := newDecodeCase(t, a, seqlens, 11)
	want, err := c.reference()
	if err != nil {
		t.Fatal(err)
	}
	p := DecodePlan{Splits: 5, Chunk: 64}
	if got, _ := c.run(t, src, p, 1); worstHeadErr(got, want, a.HeadDim) > decodeTol {
		t.Fatalf("unmutated kernel fails")
	}
	tests := []struct {
		name  string
		edits [][2]string
	}{
		{"merge_without_wait", [][2]string{
			// The first split to finish merges; with the reset kept, every
			// later split would merge again and the last would hide it.
			{"last = atomicAdd(cnt, 1) == nsplit - 1;", "last = atomicAdd(cnt, 1) == 0;"},
			{"if (tid == 0) *cnt = 0;", ""},
		}},
		{"kv_wait", [][2]string{{"        eg_cp_async_wait<1>();\n", ""}}},
		{"key_mask", [][2]string{{"                s[h] = acc;\n            }\n            if (key >= k1) continue;\n", "                s[h] = acc;\n            }\n"}}},
		{"head0_scaled", [][2]string{{
			"*reinterpret_cast<uint32_t*>(out + ((size_t)b * HQ + kvh * G + h) * D + d) = eg_pack_bf16x2(acc.x / sum, acc.y / sum);",
			"*reinterpret_cast<uint32_t*>(out + ((size_t)b * HQ + kvh * G + h) * D + d) = eg_pack_bf16x2(acc.x / sum * (kvh * G + h == 0 ? 1.01f : 1.0f), acc.y / sum * (kvh * G + h == 0 ? 1.01f : 1.0f));",
		}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			parallelTest(t)
			msrc := src
			for _, e := range tt.edits {
				if n := strings.Count(msrc, e[0]); n != 1 {
					t.Fatalf("%q appears %d times, want 1", e[0], n)
				}
				msrc = strings.Replace(msrc, e[0], e[1], 1)
			}
			got, _ := c.run(t, msrc, p, 1)
			if e := worstHeadErr(got, want, a.HeadDim); e <= decodeTol {
				t.Errorf("mutant survived: worst head relative L2 error %.2e", e)
			} else {
				t.Logf("mutant killed: worst head relative L2 error %.2e", e)
			}
		})
	}
}

// TestDecodeAttentionPlan pins the split the cost model picks for the
// Llama-3.2-1B layout on an L4 (58 SMs, 3 resident blocks each) at the
// lane's batch and context classes, uniform and mixed. The values are the
// model's; the L4 runbook measures them.
func TestDecodeAttentionPlan(t *testing.T) {
	a := DecodeAttention{Name: "dattn", NumHeads: 32, KVHeads: 8, HeadDim: 64, PageSize: 16}
	uniform := func(b, n int) []int32 {
		s := make([]int32, b)
		for i := range s {
			s[i] = int32(n)
		}
		return s
	}
	tests := []struct {
		name          string
		seqlens       []int32
		splits, chunk int
	}{
		{"b1_ctx512", uniform(1, 512), 8, 64},
		{"b1_ctx8192", uniform(1, 8192), 43, 192},
		{"b16_ctx2048", uniform(16, 2048), 4, 512},
		{"b64_ctx512", uniform(64, 512), 1, 512},
		{"b64_ctx8192", uniform(64, 8192), 1, 8192},
		// One long request among short ones takes the splits.
		{"b16_mixed", append(uniform(15, 128), 8192), 64, 128},
	}
	for _, tt := range tests {
		p, err := a.Plan(tt.seqlens, CostConfig{Device: "NVIDIA L4"})
		if err != nil {
			t.Fatal(err)
		}
		if p.Splits != tt.splits || p.Chunk != tt.chunk || p.Slots != 174 {
			t.Errorf("%s: plan %+v, want %d splits of %d keys on 174 slots", tt.name, p, tt.splits, tt.chunk)
		}
		if want := fmt.Sprintf("dattn/splits=%d/chunk=%d", tt.splits, tt.chunk); p.Signature(a.Name) != want {
			t.Errorf("%s: signature %q, want %q", tt.name, p.Signature(a.Name), want)
		}
		if !(p.PredictedNs > 0) {
			t.Errorf("%s: predicted %v ns", tt.name, p.PredictedNs)
		}
	}
}

// TestDecodeAttentionPlanCombineCost checks what decodeCombineNs's doc
// comment claims: the unmeasured merge cost decides no split for the
// Llama-3.2-1B layout on an L4 at batch 1 to 64 and 64 to 8192 keys.
// When a measurement moves the constant, or the model changes, so that
// this fails, pin the cells it decides in TestDecodeAttentionPlan.
func TestDecodeAttentionPlanCombineCost(t *testing.T) {
	a := DecodeAttention{Name: "dattn", NumHeads: 32, KVHeads: 8, HeadDim: 64, PageSize: 16}
	cfg := CostConfig{Device: "NVIDIA L4"}
	for b := 1; b <= 64; b *= 2 {
		for n := 64; n <= 8192; n *= 2 {
			s := make([]int32, b)
			for i := range s {
				s[i] = int32(n)
			}
			var picks [3]DecodePlan
			for i, c := range []float64{0, decodeCombineNs, 2 * decodeCombineNs} {
				p, err := a.plan(s, cfg, c)
				if err != nil {
					t.Fatal(err)
				}
				picks[i] = p
			}
			for _, p := range picks[1:] {
				if p.Splits != picks[0].Splits {
					t.Errorf("b%d ctx%d: merge cost 0, %v, %v ns picks %d, %d, %d splits",
						b, n, decodeCombineNs, 2*decodeCombineNs, picks[0].Splits, picks[1].Splits, picks[2].Splits)
					break
				}
			}
		}
	}
}

func TestDecodeAttentionErrors(t *testing.T) {
	ok := DecodeAttention{Name: "d", NumHeads: 32, KVHeads: 8, HeadDim: 64, PageSize: 16}
	for _, tt := range []struct {
		name string
		mod  func(*DecodeAttention)
	}{
		{"name", func(a *DecodeAttention) { a.Name = "1d" }},
		{"heads", func(a *DecodeAttention) { a.NumHeads = 30 }},
		{"group", func(a *DecodeAttention) { a.NumHeads, a.KVHeads = 32, 2 }},
		{"head_dim", func(a *DecodeAttention) { a.HeadDim = 96 }},
		{"page", func(a *DecodeAttention) { a.PageSize = 0 }},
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
	if _, err := ok.Plan(nil, CostConfig{Device: "NVIDIA L4"}); err == nil {
		t.Error("plan of no requests: no error")
	}
	if _, err := ok.Plan([]int32{4, 0}, CostConfig{Device: "NVIDIA L4"}); err == nil {
		t.Error("plan of an empty request: no error")
	}
}

// TestDecodeAttentionVariants runs the decode kernel compiled with every
// variant path on the emulator against the float64 reference, for each
// variant alone and together, split and unsplit, with lengths inside and
// past the window. Each case also launches with the variant's value
// wrong, as the lane's mutants state it (window + 1, softcap dropped,
// sinks dropped), and that launch must fail the same gate.
func TestDecodeAttentionVariants(t *testing.T) {
	parallelTest(t)
	all := AttnWindow | AttnSoftcap | AttnSinks
	tests := []struct {
		name    string
		v       AttentionVariant
		chunk   int // keys per split; 0 means one split
		mutant  func(AttentionVariant) AttentionVariant
		seqlens []int32
	}{
		{"off", AttentionVariant{}, 64, nil, []int32{300, 37, 1}},
		{"window", AttentionVariant{Window: 100}, 0, func(v AttentionVariant) AttentionVariant { v.Window++; return v }, []int32{300, 37, 101}},
		{"window_splits", AttentionVariant{Window: 200}, 64, func(v AttentionVariant) AttentionVariant { v.Window++; return v }, []int32{300, 37, 201}},
		{"softcap", AttentionVariant{Softcap: 1.5}, 64, func(v AttentionVariant) AttentionVariant { v.Softcap = 0; return v }, []int32{300, 37, 1}},
		{"sinks", AttentionVariant{Sinks: true}, 64, func(v AttentionVariant) AttentionVariant { v.Sinks = false; return v }, []int32{300, 37, 1}},
		{"sinks_one_split", AttentionVariant{Sinks: true}, 0, func(v AttentionVariant) AttentionVariant { v.Sinks = false; return v }, []int32{30, 7, 1}},
		{"all", AttentionVariant{Window: 150, Softcap: 1.5, Sinks: true}, 64, func(v AttentionVariant) AttentionVariant { v.Window++; return v }, []int32{300, 37, 151}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			parallelTest(t)
			a := DecodeAttention{Name: "dattn_var_" + tt.name, NumHeads: 32, KVHeads: 8, HeadDim: 64, PageSize: 16, Variants: all}
			if err := a.CheckVariant(tt.v); err != nil {
				t.Fatal(err)
			}
			src, err := a.Source()
			if err != nil {
				t.Fatal(err)
			}
			src = strings.TrimPrefix(src, Prelude)
			c := newDecodeCase(t, a, tt.seqlens, 13)
			c.av = tt.v
			if tt.v.Sinks {
				// Sink logits near the scores' scale, so they move the output.
				c.sinks = make([]float32, a.NumHeads)
				for h := range c.sinks {
					c.sinks[h] = float32(h%5) - 1
				}
			}
			want, err := c.reference()
			if err != nil {
				t.Fatal(err)
			}
			maxKeys := 0
			for _, n := range tt.seqlens {
				n := int(n)
				if tt.v.Window > 0 {
					n = min(n, tt.v.Window)
				}
				maxKeys = max(maxKeys, n)
			}
			p := DecodePlan{Splits: 1, Chunk: maxKeys}
			if tt.chunk > 0 {
				p = DecodePlan{Splits: (maxKeys + tt.chunk - 1) / tt.chunk, Chunk: tt.chunk}
			}
			got, _ := c.run(t, src, p, 1)
			if e := worstHeadErr(got, want, a.HeadDim); !(e <= decodeTol) {
				t.Errorf("worst head relative L2 error %.2e, want <= %.0e", e, decodeTol)
			}
			if tt.mutant == nil {
				return
			}
			m := c
			m.av = tt.mutant(tt.v)
			if m.av.Window > 0 && tt.chunk > 0 {
				p.Splits = (maxKeys + 1 + tt.chunk - 1) / tt.chunk
			} else if m.av.Window > 0 {
				p.Chunk++
			}
			got, _ = m.run(t, src, p, 1)
			if e := worstHeadErr(got, want, a.HeadDim); e <= decodeTol {
				t.Errorf("mutant %+v survived: worst head relative L2 error %.2e", m.av, e)
			} else {
				t.Logf("mutant %+v killed: %.2e", m.av, e)
			}
		})
	}
}
