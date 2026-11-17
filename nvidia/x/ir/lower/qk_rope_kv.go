package lower

import (
	"cmp"
	"fmt"
	"github.com/tmc/lib/nvidia/x/nn/attn"
	"math"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// QKNormRoPEKVAppend fuses 5 post-QKV operations into a single kernel launch
// between a fused QKV projection [M, (NumHeads + 2*KVHeads)*HeadDim] and
// [PagedAttention] or [MTPPagedAttention]:
//  1. Unpacks packed qkv[m, :] into Q [NumHeads, HeadDim], K [KVHeads, HeadDim],
//     and V [KVHeads, HeadDim];
//  2. Applies optional per-head RMSNorm (QKNorm: true) to each Q head (using
//     q_norm_weight[HeadDim] and Eps) and each K head (using
//     k_norm_weight[HeadDim] and Eps);
//  3. Applies Rotary Position Embedding (RoPE) to the first RotaryDim (default
//     HeadDim) elements of each Q head and each K head using
//     cos_sin_table[pos * RotaryDim + ...], where pos = positions[m],
//     supporting both NeoX half-rotated pairs (i, i + RotaryDim/2) and
//     interleaved pairs (2*i, 2*i + 1) via InterleavedRoPE;
//  4. Writes rotated Q to q_out[m, h, d] (in BF16 or F32);
//  5. Writes rotated K and unpacked V directly into the paged KV cache
//     (k_cache, v_cache) at page_id = page_table[seq_id * MaxPages + token_pos / PageSize]
//     and page_offset = token_pos % PageSize (where seq_id = seq_ids[m] and
//     token_pos = kv_positions[m] if kv_positions != nullptr else seqlens[seq_id] - 1),
//     with optional FP8 (E4M3) quantization (KVFP8: true, dividing by k_scale /
//     v_scale and converting via eg_f32_to_e4m3).
type QKNormRoPEKVAppend struct {
	Name            string
	NumHeads        int     // H_q
	KVHeads         int     // H_kv
	HeadDim         int     // D (e.g., 64, 128)
	RotaryDim       int     // D_rope <= D (0 defaults to HeadDim)
	PageSize        int     // tokens per KV page
	MaxPages        int     // stride of page_table per sequence
	Eps             float32 // RMSNorm epsilon when QKNorm is true
	QKNorm          bool    // apply per-head RMSNorm to Q and K before RoPE
	InterleavedRoPE bool    // true: (2i, 2i+1) pairs; false: NeoX (i, i + RotaryDim/2) pairs
	KVFP8           bool    // quantize K and V to FP8 E4M3 (with inv_k_scale, inv_v_scale) when writing to paged cache
	DType           DType   // BF16 or F32 for qkv input and q_out
}

func (k QKNormRoPEKVAppend) norm() (QKNormRoPEKVAppend, error) {
	if k.Name == "" {
		k.Name = "qk_norm_rope_kv_append"
	}
	if !cIdent(k.Name) {
		return k, fmt.Errorf("qk norm rope kv append: bad name %q", k.Name)
	}
	if k.NumHeads < 1 || k.KVHeads < 1 || k.NumHeads%k.KVHeads != 0 {
		return k, fmt.Errorf("qk norm rope kv append %s: bad heads %d/%d", k.Name, k.NumHeads, k.KVHeads)
	}
	if k.HeadDim < 2 || k.HeadDim > 1024 || k.HeadDim%2 != 0 {
		return k, fmt.Errorf("qk norm rope kv append %s: bad head dim %d", k.Name, k.HeadDim)
	}
	if k.RotaryDim == 0 {
		k.RotaryDim = k.HeadDim
	}
	if k.RotaryDim < 2 || k.RotaryDim > k.HeadDim || k.RotaryDim%2 != 0 {
		return k, fmt.Errorf("qk norm rope kv append %s: bad rotary dim %d for head dim %d", k.Name, k.RotaryDim, k.HeadDim)
	}
	if k.PageSize < 1 {
		return k, fmt.Errorf("qk norm rope kv append %s: bad page size %d", k.Name, k.PageSize)
	}
	if k.MaxPages < 1 {
		return k, fmt.Errorf("qk norm rope kv append %s: bad max pages %d", k.Name, k.MaxPages)
	}
	if k.DType == 0 {
		k.DType = BF16
	}
	if k.DType != BF16 && k.DType != F32 {
		return k, fmt.Errorf("qk norm rope kv append %s: dtype must be BF16 or F32, got %v", k.Name, k.DType)
	}
	if k.Eps <= 0 {
		k.Eps = 1e-5
	}
	return k, nil
}

// CheckVariant returns an error if k cannot apply v's RoPE: k must rotate
// v's rotary dim, the whole head when either is 0. The theta is not k's:
// it is in the table [AttentionVariant.RoPETable] builds.
func (k QKNormRoPEKVAppend) CheckVariant(v AttentionVariant) error {
	k, err := k.norm()
	if err != nil {
		return err
	}
	if err := v.Validate(k.HeadDim); err != nil {
		return fmt.Errorf("qk norm rope kv append %s: %w", k.Name, err)
	}
	if rd := cmp.Or(v.RotaryDim, k.HeadDim); rd != k.RotaryDim {
		return fmt.Errorf("qk norm rope kv append %s: attention variant rotates %d lanes, the kernel rotates %d", k.Name, rd, k.RotaryDim)
	}
	return nil
}

// Grid returns the launch grid and block dimensions for m tokens. Each
// token row has a CTA of 128 threads (4 warps) per 4 heads, so a single
// token's heads still spread across SMs. The kernel is correct for any
// gridDim.y: each CTA strides over the heads by 4·gridDim.y.
func (k QKNormRoPEKVAppend) Grid(m int) (grid, block [3]int) {
	return [3]int{m, (max(k.NumHeads, k.KVHeads) + 3) / 4, 1}, [3]int{128, 1, 1}
}

func (k QKNormRoPEKVAppend) params() []string {
	qType := k.DType.cType()
	kvType := qType
	if k.KVFP8 {
		kvType = "uint8_t"
	}
	p := []string{
		"const " + qType + "* __restrict__ qkv",
	}
	if k.QKNorm {
		p = append(p,
			"const "+qType+"* __restrict__ q_norm_weight",
			"const "+qType+"* __restrict__ k_norm_weight",
		)
	}
	p = append(p,
		"const float* __restrict__ cos_sin_table",
		"const int32_t* __restrict__ positions",
		"const int32_t* __restrict__ seq_ids",
		"const int32_t* __restrict__ seqlens",
		"const int32_t* __restrict__ kv_positions",
		"const int32_t* __restrict__ page_table",
	)
	if k.KVFP8 {
		p = append(p,
			"const float* __restrict__ k_scale",
			"const float* __restrict__ v_scale",
		)
	}
	p = append(p,
		qType+"* __restrict__ q_out",
		kvType+"* __restrict__ k_cache",
		kvType+"* __restrict__ v_cache",
	)
	return p
}

// CUDA returns the device kernel source.
func (k QKNormRoPEKVAppend) CUDA() (string, error) {
	k, err := k.norm()
	if err != nil {
		return "", err
	}
	return attn.CUDALowerQKRopeKVOpts{
		Name:            k.Name,
		NumHeads:        k.NumHeads,
		KVHeads:         k.KVHeads,
		HeadDim:         k.HeadDim,
		RotaryDim:       k.RotaryDim,
		PageSize:        k.PageSize,
		MaxPages:        k.MaxPages,
		Eps:             k.Eps,
		QKNorm:          k.QKNorm,
		InterleavedRoPE: k.InterleavedRoPE,
		KVFP8:           k.KVFP8,
		DType:           attn.CUDALowerDType(k.DType),
		Params:          k.params(),
	}.CUDA()
}

// Launcher returns a host function
//
//	void Name_launch(int m, <kernel params...>, cudaStream_t stream)
func (k QKNormRoPEKVAppend) Launcher() (string, error) {
	k, err := k.norm()
	if err != nil {
		return "", err
	}
	params := k.params()
	names := paramNames(params)
	var b strings.Builder
	fmt.Fprintf(&b, "inline void %s_launch(int m, %s, cudaStream_t stream) {\n", k.Name, strings.Join(params, ", "))
	_, block := k.Grid(1)
	fmt.Fprintf(&b, "    const dim3 grid(m, %d, 1), block(%d, 1, 1);\n", (max(k.NumHeads, k.KVHeads)+3)/4, block[0])
	fmt.Fprintf(&b, "    if (m > 0) EG_LAUNCH(%s, grid, block, 0, stream, %s);\n}\n", k.Name, strings.Join(names, ", "))
	return b.String(), nil
}

// Source returns [Prelude], the kernel and its launcher.
func (k QKNormRoPEKVAppend) Source() (string, error) {
	src, err := k.CUDA()
	if err != nil {
		return "", err
	}
	l, err := k.Launcher()
	if err != nil {
		return "", err
	}
	return Prelude + "\n" + src + "\n" + l, nil
}

// QKNormRoPEKVInputs holds the inputs and in-place paged KV cache buffers for
// [QKNormRoPEKVAppend.Reference].
type QKNormRoPEKVInputs struct {
	QKV         []float64 // [M, (NumHeads + 2*KVHeads) * HeadDim]
	QNormWeight []float64 // [HeadDim] when QKNorm is true
	KNormWeight []float64 // [HeadDim] when QKNorm is true
	CosSinTable []float32 // [maxPos * RotaryDim]
	Positions   []int32   // [M]: RoPE position per token
	SeqIDs      []int32   // [M]: sequence index per token (nil defaults to 0..M-1)
	SeqLens     []int32   // [batch]: sequence lengths (used when KVPositions is nil)
	KVPositions []int32   // [M]: explicit KV cache token position per token (optional)
	PageTable   []int32   // [batch, MaxPages]
	KScale      float32   // when KVFP8 (0 defaults to 1)
	VScale      float32   // when KVFP8 (0 defaults to 1)
	KCache      []float64 // [totalPages * PageSize, KVHeads, HeadDim], updated in place
	VCache      []float64 // [totalPages * PageSize, KVHeads, HeadDim], updated in place
}

// Reference computes the float64 reference for [QKNormRoPEKVAppend]: it returns
// q_out [M * NumHeads * HeadDim] (rounded to k.DType) and scatters the rotated
// K and unpacked V into in.KCache and in.VCache in place (rounded to E4M3 when
// k.KVFP8 is true, or k.DType otherwise).
func (k QKNormRoPEKVAppend) Reference(m int, in *QKNormRoPEKVInputs) ([]float64, error) {
	k, err := k.norm()
	if err != nil {
		return nil, err
	}
	if in == nil {
		return nil, fmt.Errorf("qk norm rope kv append %s reference: nil inputs", k.Name)
	}
	qkvStride := (k.NumHeads + 2*k.KVHeads) * k.HeadDim
	if len(in.QKV) != m*qkvStride {
		return nil, fmt.Errorf("qk norm rope kv append %s reference: len(qkv) = %d, want %d", k.Name, len(in.QKV), m*qkvStride)
	}
	if k.QKNorm {
		if len(in.QNormWeight) != k.HeadDim || len(in.KNormWeight) != k.HeadDim {
			return nil, fmt.Errorf("qk norm rope kv append %s reference: norm weight lengths (%d, %d), want %d",
				k.Name, len(in.QNormWeight), len(in.KNormWeight), k.HeadDim)
		}
	}
	if len(in.Positions) != m {
		return nil, fmt.Errorf("qk norm rope kv append %s reference: len(positions) = %d, want %d", k.Name, len(in.Positions), m)
	}
	if in.SeqIDs != nil && len(in.SeqIDs) != m {
		return nil, fmt.Errorf("qk norm rope kv append %s reference: len(seq_ids) = %d, want %d", k.Name, len(in.SeqIDs), m)
	}
	if in.KVPositions != nil && len(in.KVPositions) != m {
		return nil, fmt.Errorf("qk norm rope kv append %s reference: len(kv_positions) = %d, want %d", k.Name, len(in.KVPositions), m)
	}
	if in.KVPositions == nil && len(in.SeqLens) == 0 {
		return nil, fmt.Errorf("qk norm rope kv append %s reference: need seqlens or kv_positions", k.Name)
	}

	ks := in.KScale
	if ks == 0 {
		ks = 1
	}
	vs := in.VScale
	if vs == 0 {
		vs = 1
	}

	roundIn := func(v float64) float64 {
		return float64(k.DType.Round(float32(v)))
	}
	roundQOut := func(v float64) float64 {
		return float64(k.DType.Round(float32(v)))
	}
	roundK := func(v float64) float64 {
		if k.KVFP8 {
			return float64(cuda.E4M3frombits(cuda.E4M3bits(float32(v) / ks)))
		}
		return float64(k.DType.Round(float32(v)))
	}
	roundV := func(v float64) float64 {
		if k.KVFP8 {
			return float64(cuda.E4M3frombits(cuda.E4M3bits(float32(v) / vs)))
		}
		return float64(k.DType.Round(float32(v)))
	}

	rmsNorm := func(head, weight []float64) []float64 {
		out := make([]float64, k.HeadDim)
		var ss float64
		for d := range k.HeadDim {
			v := roundIn(head[d])
			out[d] = v
			ss += v * v
		}
		if !k.QKNorm {
			return out
		}
		inv := 1.0 / math.Sqrt(ss/float64(k.HeadDim)+float64(k.Eps))
		for d := range k.HeadDim {
			w := roundIn(weight[d])
			out[d] = out[d] * inv * w
		}
		return out
	}

	applyRoPE := func(vec []float64, pos int) ([]float64, error) {
		if pos < 0 || (pos+1)*k.RotaryDim > len(in.CosSinTable) {
			return nil, fmt.Errorf("position %d out of cos_sin_table range (len %d, rotary_dim %d)",
				pos, len(in.CosSinTable), k.RotaryDim)
		}
		cs := in.CosSinTable[pos*k.RotaryDim : (pos+1)*k.RotaryDim]
		out := make([]float64, k.HeadDim)
		copy(out, vec)
		half := k.RotaryDim / 2
		if k.InterleavedRoPE {
			for i := range half {
				x0 := vec[2*i]
				x1 := vec[2*i+1]
				c := float64(cs[2*i])
				s := float64(cs[2*i+1])
				out[2*i] = x0*c - x1*s
				out[2*i+1] = x1*c + x0*s
			}
		} else {
			for i := range half {
				x0 := vec[i]
				x1 := vec[i+half]
				c := float64(cs[i])
				s := float64(cs[i+half])
				out[i] = x0*c - x1*s
				out[i+half] = x1*c + x0*s
			}
		}
		return out, nil
	}

	qOut := make([]float64, m*k.NumHeads*k.HeadDim)
	for row := range m {
		pos := int(in.Positions[row])
		seqID := row
		if in.SeqIDs != nil {
			seqID = int(in.SeqIDs[row])
		}
		var tokPos int
		if in.KVPositions != nil {
			tokPos = int(in.KVPositions[row])
		} else {
			if seqID < 0 || seqID >= len(in.SeqLens) {
				return nil, fmt.Errorf("qk norm rope kv append %s reference: seq_id %d out of range", k.Name, seqID)
			}
			tokPos = int(in.SeqLens[seqID]) - 1
		}

		qkvRow := in.QKV[row*qkvStride : (row+1)*qkvStride]
		qIn := qkvRow[:k.NumHeads*k.HeadDim]
		kIn := qkvRow[k.NumHeads*k.HeadDim : (k.NumHeads+k.KVHeads)*k.HeadDim]
		vIn := qkvRow[(k.NumHeads+k.KVHeads)*k.HeadDim:]

		for h := range k.NumHeads {
			normed := rmsNorm(qIn[h*k.HeadDim:(h+1)*k.HeadDim], in.QNormWeight)
			rot, err := applyRoPE(normed, pos)
			if err != nil {
				return nil, fmt.Errorf("qk norm rope kv append %s reference: %w", k.Name, err)
			}
			dst := qOut[(row*k.NumHeads+h)*k.HeadDim : (row*k.NumHeads+h+1)*k.HeadDim]
			for d := range k.HeadDim {
				dst[d] = roundQOut(rot[d])
			}
		}

		if tokPos < 0 {
			continue
		}
		pageIdx := seqID*k.MaxPages + tokPos/k.PageSize
		if pageIdx < 0 || pageIdx >= len(in.PageTable) {
			return nil, fmt.Errorf("qk norm rope kv append %s reference: page_table index %d out of range", k.Name, pageIdx)
		}
		pageID := int(in.PageTable[pageIdx])
		if pageID < 0 {
			continue
		}
		slot := pageID*k.PageSize + tokPos%k.PageSize
		for kh := range k.KVHeads {
			normedK := rmsNorm(kIn[kh*k.HeadDim:(kh+1)*k.HeadDim], in.KNormWeight)
			rotK, err := applyRoPE(normedK, pos)
			if err != nil {
				return nil, fmt.Errorf("qk norm rope kv append %s reference: %w", k.Name, err)
			}
			kvBase := (slot*k.KVHeads + kh) * k.HeadDim
			if kvBase < 0 || kvBase+k.HeadDim > len(in.KCache) || kvBase+k.HeadDim > len(in.VCache) {
				return nil, fmt.Errorf("qk norm rope kv append %s reference: kv cache slot %d out of range", k.Name, slot)
			}
			vHead := vIn[kh*k.HeadDim : (kh+1)*k.HeadDim]
			for d := range k.HeadDim {
				in.KCache[kvBase+d] = roundK(rotK[d])
				in.VCache[kvBase+d] = roundV(roundIn(vHead[d]))
			}
		}
	}
	return qOut, nil
}
