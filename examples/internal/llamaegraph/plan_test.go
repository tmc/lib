package llamaegraph

import (
	"slices"
	"strings"
	"testing"

	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
)

// small is a small Llama: two KV heads shared by four query heads of 64.
var small = Dims{
	Hidden:       256,
	Intermediate: 512,
	Heads:        4,
	KVHeads:      2,
	HeadDim:      64,
	Vocab:        512,
	MaxSeqLen:    128,
	Eps:          1e-5,
}

// counts are a plan's kernels by form.
type counts struct{ gemm, tail, mma, tile, row int }

func count(t *testing.T, p *cudalower.Plan) counts {
	t.Helper()
	var c counts
	for _, k := range p.Kernels {
		switch {
		case k.GEMM != nil:
			c.gemm++
			if k.GEMM.Tail != nil {
				c.tail++
			}
		case k.MMA != nil:
			c.mma++
		case k.Tile != nil:
			c.tile++
		case k.Row != nil:
			c.row++
		default:
			t.Errorf("%s: unexpected kernel %+v", p.Name, k)
		}
	}
	return c
}

func TestDecodeRows(t *testing.T) {
	// The skinny GEMMs run single-CTA row kernels as tails up to 8 rows;
	// at 16 the norms' grids have 16 CTAs and run on their own. From 17
	// rows the GEMMs take BF16 operands only, so the F32 attention output
	// and the SwiGLU product are cast by row kernels first.
	fused := counts{gemm: 3, tail: 2}
	unfused := counts{gemm: 3, row: 2}
	mma := counts{mma: 3, row: 4}
	tile := counts{tile: 3, row: 4}
	tests := []struct {
		rows   int
		family Family
		attnIn counts
		post   counts
		head   counts
	}{
		{1, Skinny, counts{gemm: 1}, fused, counts{gemm: 1}},
		{2, Skinny, counts{gemm: 1}, fused, counts{gemm: 1}},
		{4, Skinny, counts{gemm: 1}, fused, counts{gemm: 1}},
		{8, Skinny, counts{gemm: 1}, fused, counts{gemm: 1}},
		{16, Skinny, counts{gemm: 1}, unfused, counts{gemm: 1}},
		{24, SkinnyMMA, counts{mma: 1}, mma, counts{mma: 1}},
		{32, SkinnyMMA, counts{mma: 1}, mma, counts{mma: 1}},
		{48, Tile, counts{tile: 1}, tile, counts{tile: 1}},
		{64, Tile, counts{tile: 1}, tile, counts{tile: 1}},
	}
	for _, tt := range tests {
		p, err := Decode(small, Options{Prefix: "llama", Rows: tt.rows, Target: "sm_89", Attn: true, SMs: 128})
		if err != nil {
			t.Fatalf("rows %d: %v", tt.rows, err)
		}
		if p.Rows != tt.rows || p.Family != tt.family || FamilyOf(tt.rows) != tt.family {
			t.Errorf("rows %d: plans for %d rows, family %v; want %v", tt.rows, p.Rows, p.Family, tt.family)
		}
		for _, c := range []struct {
			plan *cudalower.Plan
			want counts
		}{
			{p.Norm, counts{row: 1}},
			{p.AttnIn, tt.attnIn},
			{p.Post, tt.post},
			{p.Head, tt.head},
		} {
			if got := count(t, c.plan); got != c.want {
				t.Errorf("rows %d: %s kernels %+v, want %+v", tt.rows, c.plan.Name, got, c.want)
			}
			for _, k := range c.plan.Kernels {
				if n := max(k.M, k.Rows); n != tt.rows {
					t.Errorf("rows %d: %s kernel over %d rows", tt.rows, c.plan.Name, n)
				}
			}
		}
		if p.AttnIn.Output.DType != cudalower.BF16 || p.Post.Output.DType != cudalower.BF16 || p.Head.Output.DType != cudalower.F32 {
			t.Errorf("rows %d: qkv %v, xn %v, logits %v; want bf16, bf16, f32",
				tt.rows, p.AttnIn.Output.DType, p.Post.Output.DType, p.Head.Output.DType)
		}
		if !hasTemp(p.Post, p.PostRes) {
			t.Errorf("rows %d: residual %q is not a temporary of %s", tt.rows, p.PostRes, p.Post.Name)
		}
	}
}

func hasTemp(p *cudalower.Plan, name string) bool {
	for _, t := range p.Temps {
		if t.Name == name {
			return true
		}
	}
	return false
}

// TestDecodeQKVOut checks that without generated attention the QKV
// projection is written in F32, and that a bias is added.
func TestDecodeQKVOut(t *testing.T) {
	d := small
	d.QKVBias = true
	p, err := Decode(d, Options{Prefix: "llama", Target: "sm_89"})
	if err != nil {
		t.Fatal(err)
	}
	if p.AttnIn.Output.DType != cudalower.F32 {
		t.Errorf("qkv in %v, want f32", p.AttnIn.Output.DType)
	}
	if !strings.Contains(p.Signature(), " b_qkv ") {
		t.Errorf("no b_qkv argument:\n%s", p.Signature())
	}
}

// TestSignature pins the plans' structure. The goldens were captured from
// this package's own output, so they guard against change, not error. The
// independent check that the extraction preserved the plans is a byte
// comparison of llama-infer's emitted source before and after it.
func TestSignature(t *testing.T) {
	tests := []struct {
		rows int
		want string
	}{
		{1, `rows 1 skinny
llama_norm -> llama_norm_out bf16
	row llama_norm_llama_norm_out m=1 (x norm llama_norm_out)
llama_attn_in -> llama_attn_in_out bf16
	gemm llama_attn_in_llama_attn_in_out m=1 (xn w_qkv llama_attn_in_out)
llama_post -> llama_post_out bf16
	gemm+tail llama_post_llama_post_t4 m=1 (attn w_o x llama_post_t4 ffn_norm llama_post_t3 llama_post_llama_post_t4_count)
	gemm llama_post_llama_post_t2 m=1 (llama_post_t3 w_gu llama_post_t2)
	gemm+tail llama_post_llama_post_t1 m=1 (llama_post_t2 w_down llama_post_t4 llama_post_t1 next_norm llama_post_out llama_post_llama_post_t1_count)
llama_head -> llama_head_out f32
	gemm llama_head_llama_head_out m=1 (xn lm_head llama_head_out)
residual llama_post_t1
`},
		{24, `rows 24 skinny-mma
llama_norm -> llama_norm_out bf16
	row llama_norm_llama_norm_out m=24 (x norm llama_norm_out)
llama_attn_in -> llama_attn_in_out bf16
	mma llama_attn_in_llama_attn_in_out m=24 (xn w_qkv llama_attn_in_out)
llama_post -> llama_post_out bf16
	row llama_post_llama_post_t6 m=24 (attn llama_post_t6)
	mma llama_post_llama_post_t5 m=24 (llama_post_t6 w_o x llama_post_t5)
	row llama_post_llama_post_t4 m=24 (llama_post_t5 ffn_norm llama_post_t4)
	mma llama_post_llama_post_t3 m=24 (llama_post_t4 w_gu llama_post_t3)
	row llama_post_llama_post_t2 m=24 (llama_post_t3 llama_post_t2)
	mma llama_post_llama_post_t1 m=24 (llama_post_t2 w_down llama_post_t5 llama_post_t1)
	row llama_post_llama_post_out m=24 (llama_post_t1 next_norm llama_post_out)
llama_head -> llama_head_out f32
	mma llama_head_llama_head_out m=24 (xn lm_head llama_head_out)
residual llama_post_t1
`},
	}
	for _, tt := range tests {
		p, err := Decode(small, Options{Prefix: "llama", Rows: tt.rows, Target: "sm_89", Attn: true, SMs: 128})
		if err != nil {
			t.Fatal(err)
		}
		if got := p.Signature(); got != tt.want {
			t.Errorf("rows %d: signature\n%s\nwant\n%s", tt.rows, got, tt.want)
		}
	}
}

// TestSignatureStable checks that rebuilding gives the same signature and
// that every row bucket has its own.
func TestSignatureStable(t *testing.T) {
	seen := make(map[string]int)
	for _, rows := range []int{1, 2, 4, 8, 16, 24, 32, 48, 64} {
		var sigs [2]string
		for i := range sigs {
			p, err := Decode(small, Options{Prefix: "llama", Rows: rows, Target: "sm_89", Attn: true, SMs: 128})
			if err != nil {
				t.Fatal(err)
			}
			sigs[i] = p.Signature()
		}
		if sigs[0] != sigs[1] {
			t.Errorf("rows %d: signature changed between builds:\n%s\n%s", rows, sigs[0], sigs[1])
		}
		if prev, ok := seen[sigs[0]]; ok {
			t.Errorf("rows %d and %d have one signature", prev, rows)
		}
		seen[sigs[0]] = rows
	}
}

func TestLayerUnchained(t *testing.T) {
	attnIn, post, err := Layer(small, LayerOptions{Prefix: "pf", Rows: 128, Attn: true, AttnDType: cudalower.BF16, Target: "sm_89"})
	if err != nil {
		t.Fatal(err)
	}
	if attnIn.Name != "pf_attn_in" || post.Name != "pf_post" {
		t.Errorf("plans %s, %s; want pf_attn_in, pf_post", attnIn.Name, post.Name)
	}
	// attnIn normalizes x itself, and post writes the F32 residual.
	if c := count(t, attnIn); c != (counts{tile: 1, row: 1}) {
		t.Errorf("%s kernels %+v", attnIn.Name, c)
	}
	if post.Output.DType != cudalower.F32 {
		t.Errorf("%s writes %v, want f32", post.Name, post.Output.DType)
	}
	for _, in := range attnIn.Inputs {
		if in.Name == "xn" {
			t.Errorf("%s reads xn", attnIn.Name)
		}
	}
}

func TestAttentionKernels(t *testing.T) {
	r := Rope(small, "llama_rope_kv", PageSize, 8)
	a := Attention(small, "llama_sdpa", "sm_89", AttnSplits(58, small.KVHeads))
	if a.Splits != 29 || a.MaxPages != 8 || a.SeqLen != small.MaxSeqLen {
		t.Errorf("attention %d splits over %d pages of %d positions; want 29, 8, %d", a.Splits, a.MaxPages, a.SeqLen, small.MaxSeqLen)
	}
	for _, k := range []interface{ CUDA() (string, error) }{r, a} {
		if _, err := k.CUDA(); err != nil {
			t.Error(err)
		}
	}
	if AttnSplits(4, 8) != 1 {
		t.Errorf("AttnSplits(4, 8) = %d, want 1", AttnSplits(4, 8))
	}
}

func TestDecodeErrors(t *testing.T) {
	bad := small
	bad.KVHeads = 3
	tests := []struct {
		name string
		d    Dims
		opt  Options
	}{
		{"no dims", Dims{}, Options{Prefix: "llama"}},
		{"kv heads", bad, Options{Prefix: "llama"}},
		{"no prefix", small, Options{}},
		{"negative rows", small, Options{Prefix: "llama", Rows: -1}},
		{"skinny mma without sms", small, Options{Prefix: "llama", Rows: 24, Target: "sm_89", Attn: true}},
	}
	for _, tt := range tests {
		if _, err := Decode(tt.d, tt.opt); err == nil {
			t.Errorf("%s: no error", tt.name)
		}
	}
}

// TestLayerRewrites checks that a layer's plans name the rules that shaped
// them: each projection's matmul became a gemm by matmul-gemm.
func TestLayerRewrites(t *testing.T) {
	attnIn, post, err := Layer(small, LayerOptions{Prefix: "l", Rows: 1, Attn: true, AttnDType: cudalower.BF16, Target: "sm_89"})
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range []*cudalower.Plan{attnIn, post} {
		if !slices.Contains(p.Rewrites, "matmul-gemm") || !slices.IsSorted(p.Rewrites) {
			t.Errorf("%s: rewrites %q, want matmul-gemm among them, sorted", p.Name, p.Rewrites)
		}
	}
}

// TestDecodeSMs checks that Decode gives every skinny gemm the SM count of
// its options, from which it chooses its rows per block, and none without.
func TestDecodeSMs(t *testing.T) {
	for _, sms := range []int{0, 48} {
		p, err := Decode(small, Options{Prefix: "llama", Rows: 1, Target: "sm_89", Attn: true, SMs: sms})
		if err != nil {
			t.Fatal(err)
		}
		n := 0
		for _, plan := range []*cudalower.Plan{p.AttnIn, p.Post, p.Head} {
			for _, k := range plan.Kernels {
				if k.GEMM == nil {
					continue
				}
				n++
				if k.GEMM.SMs != sms {
					t.Errorf("SMs %d: %s has %d SMs", sms, k.GEMM.Name, k.GEMM.SMs)
				}
			}
		}
		if n == 0 {
			t.Errorf("SMs %d: no skinny gemms", sms)
		}
	}
}
