package lower

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/nn/attn"
	"math"
)

// A PrefillAttention is causal attention for a chunk of prompt rows over a
// paged BF16 KV cache, on mma.sync tensor cores (sm_80 and later). The
// chunk's n rows sit at positions start .. start+n-1, and row i attends the
// cache's positions 0 .. start+i, which must already hold the chunk's own
// keys and values.
//
// The kernel takes
//
//	q        BF16 [n, NumHeads, HeadDim]
//	k_cache  BF16 [slots, KVHeads, HeadDim]
//	v_cache  BF16 [slots, KVHeads, HeadDim]
//	page_table int32 [MaxPages]: position p is in slot
//	         page_table[p / PageSize]·PageSize + p % PageSize
//	start, n int32
//	out      BF16 [n, NumHeads, HeadDim]
//
// Each block of 128 threads serves 64 rows of one query head, 16 per warp.
// It walks the keys up to its last row 64 at a time: S = Q·Kᵀ on mma.sync,
// an online softmax in registers, and O += P·V with P reused as the A
// operand. Q, K and V pass through 48 KB of static shared memory in 128-byte
// XOR-swizzled rows, so ldmatrix reads are free of bank conflicts.
//
// With Batched, one launch serves a batch of chunks, one per request, and
// the kernel takes
//
//	q          BF16 [rows, NumHeads, HeadDim], the chunks back to back
//	k_cache, v_cache as above
//	page_table int32 [batch, MaxPages], one row per request
//	starts     int32 [batch]: request b's chunk sits at positions
//	           starts[b] .. starts[b]+n_b-1
//	row_offsets int32 [batch+1]: request b's rows are
//	           row_offsets[b] .. row_offsets[b+1]-1, so n_b is their count
//	out        BF16 [rows, NumHeads, HeadDim]
//
// on the grid [PrefillAttention.BatchedGrid] returns.
type PrefillAttention struct {
	Name     string
	NumHeads int // query heads, a multiple of KVHeads
	KVHeads  int
	HeadDim  int     // 64 or 128
	PageSize int     // positions per page
	MaxPages int     // entries in page_table
	Scale    float32 // softmax scale; zero means 1/sqrt(HeadDim)
	Batched  bool    // a chunk per request in one launch

	// Variants are the variant paths compiled in. With any, the kernel
	// takes an eg_attn_variant before out, whose values pick each path's
	// behavior per launch: a zero window or softcap or a null sinks pointer
	// turns that path off. See [PrefillAttention.CheckVariant].
	Variants AttentionFeatures
}

// prefillAttnVariants are the variant paths PrefillAttention implements.
const prefillAttnVariants = AttnWindow | AttnSoftcap | AttnSinks

// CheckVariant reports whether a launch of a can serve a layer of variant
// v, naming each feature v needs that a was not compiled with.
func (a PrefillAttention) CheckVariant(v AttentionVariant) error {
	a, err := a.norm()
	if err != nil {
		return err
	}
	return checkAttentionVariant("prefill attention "+a.Name, a.Variants, v, a.HeadDim)
}

// prefillAttnRows is the query rows each PrefillAttention block serves, and
// the keys it takes per step.
const prefillAttnRows = 64

func (a PrefillAttention) norm() (PrefillAttention, error) {
	if a.Name == "" {
		return a, fmt.Errorf("prefill attention: no name")
	}
	if a.KVHeads < 1 || a.NumHeads < a.KVHeads || a.NumHeads%a.KVHeads != 0 {
		return a, fmt.Errorf("prefill attention %s: %d query heads over %d KV heads", a.Name, a.NumHeads, a.KVHeads)
	}
	if a.HeadDim != 64 && a.HeadDim != 128 {
		return a, fmt.Errorf("prefill attention %s: head dim %d, want 64 or 128", a.Name, a.HeadDim)
	}
	if a.PageSize < 1 || a.MaxPages < 1 {
		return a, fmt.Errorf("prefill attention %s: page size %d, %d pages", a.Name, a.PageSize, a.MaxPages)
	}
	if bad := a.Variants &^ prefillAttnVariants; bad != 0 {
		return a, fmt.Errorf("prefill attention %s: variant paths %s not implemented", a.Name, bad)
	}
	if a.Scale == 0 {
		a.Scale = float32(1 / math.Sqrt(float64(a.HeadDim)))
	}
	return a, nil
}

// Grid returns the launch shape for a chunk of n rows.
func (a PrefillAttention) Grid(n int) (grid, block [3]int) {
	return a.BatchedGrid(n, 1)
}

// BatchedGrid returns the launch shape of a Batched kernel for batch
// chunks of at most maxRows rows. Blocks past a shorter chunk's rows
// return at once.
func (a PrefillAttention) BatchedGrid(maxRows, batch int) (grid, block [3]int) {
	return [3]int{(maxRows + prefillAttnRows - 1) / prefillAttnRows, a.NumHeads, batch}, [3]int{128, 1, 1}
}

// CUDA returns the kernel source.
func (a PrefillAttention) CUDA() (string, error) {
	a, err := a.norm()
	if err != nil {
		return "", err
	}
	return attn.CUDALowerPrefillAttnOpts{
		Name: a.Name, NumHeads: a.NumHeads, KVHeads: a.KVHeads,
		HeadDim: a.HeadDim, PageSize: a.PageSize, MaxPages: a.MaxPages,
		Scale: a.Scale, Batched: a.Batched, Variants: a.Variants,
	}.CUDA()
}
