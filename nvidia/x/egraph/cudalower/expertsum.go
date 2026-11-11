package cudalower

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudadtype"
)

// ExpertSum is the MoE post-expert norm and top-K weighted sum
// (moe8_moe_w4a16/reference.py:88-90, 106):
//
//	out[t] = Σ over routes k of token t with r = slots[t·K + k] ≥ 0 of
//	         (y[r] · rsqrt(Σ_j ss[r][j] / Width + Eps)) · weights[t·K + k]
//
// where y [rows, Width] is the down projection with the (1 + post_w) gain
// applied and ss [rows, Width/32] its row sums of squares, as [TileGEMM]
// writes them with SumSq and the epilogue (mul $0 (add 1 $1)); slots is
// [ExpertAlign]'s route-to-row map and weights [RowTopK]'s routing weights.
// The routes of a token are summed in increasing row order, which is
// increasing local expert, the order of reference.py's loop over experts.
// A token with no local route gets zeros.
//
// Acc is the format of the sum. FP32 (the zero value) adds the terms in
// FP32 registers and rounds once to Out. BF16 rounds each weighted term
// and each partial sum to BF16, as a BF16 model's index_add_ does
// (Hugging Face Experts.forward); [ExpertSum.WithSite] sets Out and Acc
// from a [cudadtype.Site].
//
// One block of 256 threads owns a token.
type ExpertSum struct {
	Name  string
	Width int     // columns, a multiple of 32
	K     int     // routes per token, 1 to 32
	Y     DType   // BF16 or F32
	Out   DType   // BF16 or F32
	Acc   DType   // F32 (or 0) or BF16
	Eps   float32 // 0 means 1e-8
	// PreNormed, when true, sums already-normalized rows y weighted by
	// weights without reading ss.
	PreNormed bool
}

func (s ExpertSum) norm() (ExpertSum, error) {
	if !cIdent(s.Name) {
		return s, fmt.Errorf("expert sum: bad name %q", s.Name)
	}
	if s.Width < 32 || s.Width%32 != 0 || s.K < 1 || s.K > 32 {
		return s, fmt.Errorf("expert sum %s: width %d must be a multiple of 32 and K %d in 1..32", s.Name, s.Width, s.K)
	}
	if s.Y != BF16 && s.Y != F32 || s.Out != BF16 && s.Out != F32 {
		return s, fmt.Errorf("expert sum %s: y and out must be BF16 or F32", s.Name)
	}
	if s.Acc == 0 {
		s.Acc = F32
	}
	if s.Acc != BF16 && s.Acc != F32 {
		return s, fmt.Errorf("expert sum %s: acc must be BF16 or F32", s.Name)
	}
	if s.Eps == 0 {
		s.Eps = 1e-8
	}
	return s, nil
}

// WithSite returns s with Out and Acc set from site. It is an error for
// site to ask for what the kernel cannot do: a store other than BF16 or
// F32, an accumulator other than BF16 or F32, or rounding other than to
// nearest even.
func (s ExpertSum) WithSite(site cudadtype.Site) (ExpertSum, error) {
	if err := site.Validate(); err != nil {
		return s, fmt.Errorf("expert sum %s: %w", s.Name, err)
	}
	if site.Rounding != cudadtype.RoundNearestEven {
		return s, fmt.Errorf("expert sum %s: rounding %v is not supported", s.Name, site.Rounding)
	}
	dt := map[cudadtype.DType]DType{cudadtype.BF16: BF16, cudadtype.F32: F32}
	out, ok := dt[site.Store]
	if !ok {
		return s, fmt.Errorf("expert sum %s: store %v is not supported", s.Name, site.Store)
	}
	acc, ok := dt[site.Acc]
	if !ok {
		return s, fmt.Errorf("expert sum %s: acc %v is not supported", s.Name, site.Acc)
	}
	s.Out, s.Acc = out, acc
	return s, nil
}

func (s ExpertSum) params() []string {
	if s.PreNormed {
		return []string{"int tokens", "const " + s.Y.cType() + "* __restrict__ y",
			"const int32_t* __restrict__ slots", "const float* __restrict__ weights", s.Out.cType() + "* __restrict__ out"}
	}
	return []string{"int tokens", "const " + s.Y.cType() + "* __restrict__ y", "const float* __restrict__ ss",
		"const int32_t* __restrict__ slots", "const float* __restrict__ weights", s.Out.cType() + "* __restrict__ out"}
}

// Grid returns the grid and block for tokens tokens.
func (s ExpertSum) Grid(tokens int) (grid, block [3]int) {
	return [3]int{tokens, 1, 1}, [3]int{256, 1, 1}
}

// CUDA returns the kernel source (without [Prelude]):
//
//	__global__ void Name(int tokens, y, ss, slots, weights, out)
func (s ExpertSum) CUDA() (string, error) {
	s, err := s.norm()
	if err != nil {
		return "", err
	}
	var b strings.Builder
	fmt.Fprintf(&b, "// %s: post-expert norm and top-%d weighted sum over %d columns.\n", s.Name, s.K, s.Width)
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(256) %s(\n    %s) {\n", s.Name, strings.Join(s.params(), ",\n    "))
	fmt.Fprintf(&b, "    constexpr int W = %d, K = %d, G = W / 32;\n    constexpr float EPS = %s;\n", s.Width, s.K, floatLiteral(s.Eps))
	b.WriteString(`    const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ int row[K];
    __shared__ float inv[K], wt[K];
`)
	if s.PreNormed {
		b.WriteString(`    for (int k = warp; k < K; k += 8) {
        const int r = slots[(size_t)t * K + k];
        if (lane == 0) {
            row[k] = r;
            inv[k] = 1.0f;
            wt[k] = weights[(size_t)t * K + k];
        }
    }
`)
	} else {
		b.WriteString(`    // A warp per route: the row's rsqrt of mean square, from its 32-column sums.
    for (int k = warp; k < K; k += 8) {
        const int r = slots[(size_t)t * K + k];
        float sum = 0.0f;
        for (int j = lane; j < G && r >= 0; j += 32) sum += ss[(size_t)r * G + j];
        sum = eg_warp_sum(sum);
        if (lane == 0) {
            row[k] = r;
            inv[k] = rsqrtf(sum / W + EPS);
            wt[k] = weights[(size_t)t * K + k];
        }
    }
`)
	}
	add := "acc[i] += v[i] * inv[k] * wt[k];"
	if s.Acc == BF16 {
		add = "acc[i] = eg_bf16_to_f32(eg_f32_to_bf16(acc[i] + eg_bf16_to_f32(eg_f32_to_bf16(v[i] * inv[k] * wt[k]))));"
	}
	b.WriteString(`    __syncthreads();
    // Routes in increasing row order (local expert order), absent ones last.
    if (tid == 0) {
        for (int i = 1; i < K; ++i) {
            const int r = row[i];
            const float v = inv[i], w = wt[i];
            int j = i;
            for (; j > 0 && (unsigned)row[j - 1] > (unsigned)r; --j) {
                row[j] = row[j - 1]; inv[j] = inv[j - 1]; wt[j] = wt[j - 1];
            }
            row[j] = r; inv[j] = v; wt[j] = w;
        }
    }
    __syncthreads();
    for (int c = tid * 8; c < W; c += 256 * 8) {
        float acc[8] = {};
        for (int k = 0; k < K && row[k] >= 0; ++k) {
            float v[8];
            eg_load<8>(y + (size_t)row[k] * W + c, v);
#pragma unroll
            for (int i = 0; i < 8; ++i) ` + add + `
        }
        eg_store<8>(out + (size_t)t * W + c, acc);
    }
}
`)
	return b.String(), nil
}

// Launcher returns
//
//	void Name_launch(int tokens, y, ss, slots, weights, out, cudaStream_t stream)
func (s ExpertSum) Launcher() (string, error) {
	s, err := s.norm()
	if err != nil {
		return "", err
	}
	params := s.params()
	var b strings.Builder
	fmt.Fprintf(&b, "inline void %s_launch(%s, cudaStream_t stream) {\n", s.Name, strings.Join(params, ", "))
	fmt.Fprintf(&b, "    if (tokens > 0) EG_LAUNCH(%s, dim3(tokens), dim3(256), 0, stream, %s);\n}\n",
		s.Name, strings.Join(paramNames(params), ", "))
	return b.String(), nil
}

// Source returns [Prelude], the kernel and its launcher.
func (s ExpertSum) Source() (string, error) {
	src, err := s.CUDA()
	if err != nil {
		return "", err
	}
	l, err := s.Launcher()
	if err != nil {
		return "", err
	}
	return Prelude + "\n" + src + "\n" + l, nil
}

// Reference computes out [tokens, Width] in Acc in the kernel's order from
// y values (as stored), ss, slots and weights, rounded to Out.
func (s ExpertSum) Reference(tokens int, y, ss []float32, slots []int32, weights []float32) ([]float32, error) {
	s, err := s.norm()
	if err != nil {
		return nil, err
	}
	g := s.Width / 32
	if len(slots) != tokens*s.K || len(weights) != tokens*s.K || len(y)%s.Width != 0 || (!s.PreNormed && len(ss) != len(y)/32) {
		return nil, fmt.Errorf("expert sum %s reference: bad input sizes", s.Name)
	}
	out := make([]float32, tokens*s.Width)
	for t := range tokens {
		type route struct {
			r       int
			inv, wt float32
		}
		var rs []route
		for k := range s.K {
			r := int(slots[t*s.K+k])
			if r < 0 {
				continue
			}
			if (r+1)*s.Width > len(y) {
				return nil, fmt.Errorf("expert sum %s reference: row %d out of range", s.Name, r)
			}
			inv := float32(1)
			if !s.PreNormed {
				var sum float32
				for _, v := range ss[r*g : (r+1)*g] {
					sum += v
				}
				inv = float32(1 / math.Sqrt(float64(sum/float32(s.Width)+s.Eps)))
			}
			rs = append(rs, route{r, inv, weights[t*s.K+k]})
		}
		sort.SliceStable(rs, func(i, j int) bool { return rs[i].r < rs[j].r })
		o := out[t*s.Width : (t+1)*s.Width]
		for _, rt := range rs {
			for c, v := range y[rt.r*s.Width : (rt.r+1)*s.Width] {
				if s.Acc == BF16 {
					o[c] = BF16.Round(o[c] + BF16.Round(v*rt.inv*rt.wt))
				} else {
					o[c] += v * rt.inv * rt.wt
				}
			}
		}
		for c := range o {
			o[c] = s.Out.Round(o[c])
		}
	}
	return out, nil
}
