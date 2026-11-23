package lower

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/nn/attn"
	"math"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// MLAPagedAttention configures a Multi-head Latent Attention (MLA) kernel with
// matrix absorption over a paged compressed KV cache.
//
// With matrix absorption, the key up-projection is absorbed into the non-RoPE
// query vectors q_nope [batch, NumHeads, LatentDim] and the value up-projection
// is absorbed into the output projection after attention. All NumHeads query
// heads therefore share a single compressed latent KV head (KVHeads = 1) per
// token:
//   - c_kv [totalSlots, LatentDim]: compressed latent KV vector
//   - k_pe [totalSlots, RopeDim]:   decoupled shared RoPE key vector
//
// Each query head h in 0..NumHeads-1 has q_nope[b, h, LatentDim] and
// q_pe[b, h, RopeDim]. Its logit against token t is:
//
//	score(b, h, t) = Scale * (dot(q_nope[b, h], c_kv[b, t]) + dot(q_pe[b, h], k_pe[b, t]))
//
// and its latent attention output is:
//
//	out[b, h, d] = sum_t P(b, h, t) * c_kv[b, t, d]   for d in 0..LatentDim-1.
//
// Because all NumHeads query heads share the single (c_kv, k_pe) tile per
// sequence, a CTA loads c_kv and k_pe into shared memory once and computes
// Q_nope*C_KV^T + Q_pe*K_pe^T and P*C_KV across up to 64 query heads
// simultaneously, naturally filling a Hopper warpgroup WGMMA tile whenever
// NumHeads >= 8, LatentDim%32 == 0, and RopeDim%32 == 0.
type MLAPagedAttention struct {
	Name      string
	NumHeads  int     // H (all NumHeads share the single latent KV head!)
	LatentDim int     // D_c (kv_lora_rank, e.g., 64, 128, 512)
	RopeDim   int     // D_r (qk_rope_head_dim, e.g., 32, 64)
	PageSize  int     // tokens per page
	MaxPages  int     // page_table stride per batch row
	Scale     float32 // softmax scale (defaults to 1/sqrt(LatentDim + RopeDim))
	KVFP8     bool    // E4M3 c_kv and k_pe with c_scale, kpe_scale
	Swizzle   bool    // 128B XOR shared-memory swizzling
	WGMMA     bool    // Hopper warpgroup m64n64k32 FP8 WGMMA when KVFP8 && NumHeads >= 8 && LatentDim%32 == 0 && RopeDim%32 == 0
}

func (a MLAPagedAttention) norm() (MLAPagedAttention, error) {
	if a.Name == "" {
		a.Name = "mla_paged_attn"
	}
	if !cIdent(a.Name) {
		return a, fmt.Errorf("mla paged attention: bad name %q", a.Name)
	}
	if a.NumHeads < 1 || a.NumHeads > 128 {
		return a, fmt.Errorf("mla paged attention %s: bad NumHeads %d, want 1..128", a.Name, a.NumHeads)
	}
	if a.LatentDim < 16 || a.LatentDim > 512 || a.LatentDim%16 != 0 {
		return a, fmt.Errorf("mla paged attention %s: bad LatentDim %d, want multiple of 16 in 16..512", a.Name, a.LatentDim)
	}
	if a.RopeDim < 16 || a.RopeDim > 256 || a.RopeDim%16 != 0 {
		return a, fmt.Errorf("mla paged attention %s: bad RopeDim %d, want multiple of 16 in 16..256", a.Name, a.RopeDim)
	}
	if a.PageSize < 1 {
		return a, fmt.Errorf("mla paged attention %s: bad PageSize %d", a.Name, a.PageSize)
	}
	if a.MaxPages < 1 {
		return a, fmt.Errorf("mla paged attention %s: bad MaxPages %d", a.Name, a.MaxPages)
	}
	if a.WGMMA {
		if !a.KVFP8 {
			return a, fmt.Errorf("mla paged attention %s: WGMMA requires KVFP8", a.Name)
		}
		if a.NumHeads < 8 {
			return a, fmt.Errorf("mla paged attention %s: WGMMA requires NumHeads >= 8, got %d", a.Name, a.NumHeads)
		}
		if a.LatentDim%32 != 0 || a.RopeDim%32 != 0 {
			return a, fmt.Errorf("mla paged attention %s: WGMMA requires LatentDim (%d) and RopeDim (%d) multiples of 32", a.Name, a.LatentDim, a.RopeDim)
		}
	}
	if n := a.staticBytes(); n > 48<<10 {
		return a, fmt.Errorf("mla paged attention %s: %d bytes of static shared memory for %d heads of latent %d and rope %d, want at most 48 KiB; use WGMMA or fewer heads per CTA", a.Name, n, a.NumHeads, a.LatentDim, a.RopeDim)
	}
	if a.Scale == 0 {
		a.Scale = 1 / float32(math.Sqrt(float64(a.LatentDim+a.RopeDim)))
	}
	return a, nil
}

// staticBytes returns the static shared memory of the kernel without
// WGMMA, which stages fp32 queries of up to 64 heads and a 16-key tile:
// 4·(LatentDim+RopeDim)·(min(64, NumHeads)+16) bytes. The WGMMA kernel
// uses dynamic shared memory instead.
func (a MLAPagedAttention) staticBytes() int {
	if a.WGMMA {
		return 0
	}
	return 4 * (a.LatentDim + a.RopeDim) * (min(64, a.NumHeads) + 16)
}

// headGroups returns the number of 64-head tiles needed to cover NumHeads.
func (a MLAPagedAttention) headGroups() int {
	return (a.NumHeads + 63) / 64
}

// Grid returns the launch grid and block dimensions for batch sequences.
// One CTA of 128 threads serves up to 64 query heads of one sequence and loads
// the sequence's shared c_kv and k_pe tiles once across all heads in the CTA.
func (a MLAPagedAttention) Grid(batch int) (grid, block [3]int) {
	return [3]int{batch, max(1, a.headGroups()), 1}, [3]int{128, 1, 1}
}

// SharedBytes returns the dynamic shared memory size in bytes required by the
// kernel, or 0 if static shared memory is used.
func (a MLAPagedAttention) SharedBytes() int {
	a, err := a.norm()
	if err != nil || !a.WGMMA {
		return 0
	}
	kcBlocks := (a.LatentDim/32 + 3) / 4
	krBlocks := (a.RopeDim/32 + 3) / 4
	cBytes := kcBlocks * 8192
	rBytes := krBlocks * 8192
	vBytes := 64 * a.LatentDim * 4
	return 2*cBytes + 2*rBytes + vBytes
}

func (a MLAPagedAttention) params() []string {
	kvType := "uint16_t"
	if a.KVFP8 {
		kvType = "uint8_t"
	}
	p := []string{
		"const uint16_t* __restrict__ q_nope",
		"const uint16_t* __restrict__ q_pe",
		"const " + kvType + "* __restrict__ c_kv_cache",
		"const " + kvType + "* __restrict__ k_pe_cache",
		"const int32_t* __restrict__ page_table",
		"const int32_t* __restrict__ seqlens",
	}
	if a.KVFP8 {
		p = append(p,
			"const float* __restrict__ c_scale",
			"const float* __restrict__ kpe_scale",
		)
	}
	p = append(p, "uint16_t* __restrict__ out")
	return p
}

// CUDA returns the kernel source.
func (a MLAPagedAttention) CUDA() (string, error) {
	a, err := a.norm()
	if err != nil {
		return "", err
	}
	return attn.CUDALowerMLAAttnOpts{
		Name: a.Name, NumHeads: a.NumHeads, LatentDim: a.LatentDim,
		RopeDim: a.RopeDim, PageSize: a.PageSize, MaxPages: a.MaxPages,
		Scale: a.Scale, KVFP8: a.KVFP8, Swizzle: a.Swizzle, WGMMA: a.WGMMA,
		Params: a.params(),
	}.CUDA()
}

// Launcher returns a host function
//
//	void Name_launch(int batch, <kernel params...>, cudaStream_t stream)
//
// that configures dynamic shared memory if needed and launches the kernel.
func (a MLAPagedAttention) Launcher() (string, error) {
	a, err := a.norm()
	if err != nil {
		return "", err
	}
	params := a.params()
	names := paramNames(params)
	var b strings.Builder
	fmt.Fprintf(&b, "inline void %s_launch(int batch, %s, cudaStream_t stream) {\n", a.Name, strings.Join(params, ", "))
	smem := "0"
	if a.WGMMA {
		smem = "smem"
		dsmem := a.SharedBytes()
		fmt.Fprintf(&b, "    constexpr int smem = %d;\n", dsmem)
		fmt.Fprintf(&b, "    static const cudaError_t attr = cudaFuncSetAttribute(%s, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n    (void)attr;\n", a.Name)
	}
	fmt.Fprintf(&b, "    const dim3 grid(batch, %d, 1), block(128, 1, 1);\n", a.headGroups())
	fmt.Fprintf(&b, "    if (batch > 0) EG_LAUNCH(%s, grid, block, %s, stream, %s);\n}\n", a.Name, smem, strings.Join(names, ", "))
	return b.String(), nil
}

// Source returns [Prelude], the kernel and its launcher.
func (a MLAPagedAttention) Source() (string, error) {
	src, err := a.CUDA()
	if err != nil {
		return "", err
	}
	l, err := a.Launcher()
	if err != nil {
		return "", err
	}
	return Prelude + "\n" + src + "\n" + l, nil
}

// MLAPagedCache holds the paged latent KV cache inputs for [MLAPagedAttention.Reference].
type MLAPagedCache struct {
	CKVBF16, KPEBF16 []uint16 // when !KVFP8: c_kv [totalSlots, LatentDim], k_pe [totalSlots, RopeDim]
	CKVFP8, KPEFP8   []uint8  // when KVFP8:  c_kv [totalSlots, LatentDim], k_pe [totalSlots, RopeDim]
	PageTable        []int32  // [batch, MaxPages]
	SeqLens          []int32  // [batch]
	CScale           float32  // when KVFP8 (0 defaults to 1)
	KPEScale         float32  // when KVFP8 (0 defaults to 1)
}

// Reference computes the float64 reference output of [MLAPagedAttention] for
// BF16 queries qNope ([batch, NumHeads, LatentDim]) and qPe ([batch, NumHeads, RopeDim]).
func (a MLAPagedAttention) Reference(qNope, qPe []uint16, c MLAPagedCache) ([]float64, error) {
	a, err := a.norm()
	if err != nil {
		return nil, err
	}
	batch := len(c.SeqLens)
	wantNope := batch * a.NumHeads * a.LatentDim
	wantPe := batch * a.NumHeads * a.RopeDim
	if len(qNope) != wantNope {
		return nil, fmt.Errorf("mla paged attention %s reference: len(qNope) = %d, want %d", a.Name, len(qNope), wantNope)
	}
	if len(qPe) != wantPe {
		return nil, fmt.Errorf("mla paged attention %s reference: len(qPe) = %d, want %d", a.Name, len(qPe), wantPe)
	}
	if len(c.PageTable) != batch*a.MaxPages {
		return nil, fmt.Errorf("mla paged attention %s reference: len(page_table) = %d, want %d", a.Name, len(c.PageTable), batch*a.MaxPages)
	}
	cs := c.CScale
	if cs == 0 {
		cs = 1
	}
	kpes := c.KPEScale
	if kpes == 0 {
		kpes = 1
	}
	out := make([]float64, wantNope)

	for b := range batch {
		seqlen := int(c.SeqLens[b])
		if seqlen < 1 {
			return nil, fmt.Errorf("mla paged attention %s reference: seqlen[%d] = %d < 1", a.Name, b, seqlen)
		}
		for h := range a.NumHeads {
			qnOff := (b*a.NumHeads + h) * a.LatentDim
			qrOff := (b*a.NumHeads + h) * a.RopeDim
			qn := qNope[qnOff : qnOff+a.LatentDim]
			qr := qPe[qrOff : qrOff+a.RopeDim]

			logits := make([]float64, seqlen)
			mx := math.Inf(-1)
			for t := range seqlen {
				page := int(c.PageTable[b*a.MaxPages+t/a.PageSize])
				slot := page*a.PageSize + (t % a.PageSize)
				cOff := slot * a.LatentDim
				rOff := slot * a.RopeDim

				var dotNope, dotPe float64
				for d := range a.LatentDim {
					var qf float64
					if a.WGMMA {
						qf = float64(cuda.E4M3frombits(cuda.E4M3bits(cuda.BF16frombits(qn[d]))))
					} else {
						qf = float64(cuda.BF16frombits(qn[d]))
					}
					var cf float64
					if a.KVFP8 {
						cf = float64(cuda.E4M3frombits(c.CKVFP8[cOff+d])) * float64(cs)
					} else {
						cf = float64(cuda.BF16frombits(c.CKVBF16[cOff+d]))
					}
					dotNope += qf * cf
				}
				for d := range a.RopeDim {
					var qf float64
					if a.WGMMA {
						qf = float64(cuda.E4M3frombits(cuda.E4M3bits(cuda.BF16frombits(qr[d]))))
					} else {
						qf = float64(cuda.BF16frombits(qr[d]))
					}
					var kf float64
					if a.KVFP8 {
						kf = float64(cuda.E4M3frombits(c.KPEFP8[rOff+d])) * float64(kpes)
					} else {
						kf = float64(cuda.BF16frombits(c.KPEBF16[rOff+d]))
					}
					dotPe += qf * kf
				}
				s := (dotNope + dotPe) * float64(a.Scale)
				logits[t] = s
				if s > mx {
					mx = s
				}
			}

			var sum float64
			for t := range seqlen {
				logits[t] = math.Exp(logits[t] - mx)
				sum += logits[t]
			}

			oSlice := out[qnOff : qnOff+a.LatentDim]
			if sum > 0 {
				for t := range seqlen {
					w := logits[t] / sum
					page := int(c.PageTable[b*a.MaxPages+t/a.PageSize])
					slot := page*a.PageSize + (t % a.PageSize)
					cOff := slot * a.LatentDim
					for d := range a.LatentDim {
						var cf float64
						if a.KVFP8 {
							cf = float64(cuda.E4M3frombits(c.CKVFP8[cOff+d])) * float64(cs)
						} else {
							cf = float64(cuda.BF16frombits(c.CKVBF16[cOff+d]))
						}
						oSlice[d] += w * cf
					}
				}
			}
			for d := range a.LatentDim {
				oSlice[d] = float64(cuda.BF16frombits(cuda.BF16bits(float32(oSlice[d]))))
			}
		}
	}
	return out, nil
}
