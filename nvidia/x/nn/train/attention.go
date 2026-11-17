package train

import (
	"fmt"
	"math"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// A Mask reports whether query i may attend to key j.
type Mask func(i, j int) bool

// Full lets every query attend to every key.
func Full(i, j int) bool { return true }

// Causal lets query i attend to keys 0 through i.
func Causal(i, j int) bool { return j <= i }

// SlidingWindow lets query i attend to keys within w positions on either
// side, as local attention layers such as ModernBERT's do.
func SlidingWindow(w int) Mask {
	return func(i, j int) bool { return i-w <= j && j <= i+w }
}

// Segments packs sequences of the given lengths end to end, as ragged
// batches are packed: a query attends only to keys of its own sequence, and
// m applies to positions counted from the start of that sequence. Positions
// past the sum of the lengths attend to nothing, so their rows are fully
// masked.
func Segments(lengths []int, m Mask) Mask {
	var starts []int
	start := 0
	for _, n := range lengths {
		starts = append(starts, start)
		start += n
	}
	seg := func(i int) int {
		for s := len(starts) - 1; s >= 0; s-- {
			if i >= starts[s] {
				if i < starts[s]+lengths[s] {
					return s
				}
				return -1
			}
		}
		return -1
	}
	return func(i, j int) bool {
		s := seg(i)
		return s >= 0 && s == seg(j) && m(i-starts[s], j-starts[s])
	}
}

// Attention computes single-head attention softmax(scale*q·kᵀ)·v, with q of
// tq rows and k and v of tk rows, all of d columns, and keys hidden by m
// excluded. It also returns the log-sum-exp of each row's scaled scores. A
// row m hides entirely has output zero and log-sum-exp -Inf.
func Attention(q, k, v []float64, tq, tk, d int, scale float64, m Mask) (out, lse []float64) {
	out = make([]float64, tq*d)
	lse = make([]float64, tq)
	for i := range tq {
		p, l := probs(q, k, i, tk, d, scale, m)
		lse[i] = l
		for j, pj := range p {
			for c := range d {
				out[i*d+c] += pj * v[j*d+c]
			}
		}
	}
	return out, lse
}

// probs returns the attention probabilities of query i and its log-sum-exp.
// A fully masked row has all probabilities zero.
func probs(q, k []float64, i, tk, d int, scale float64, m Mask) ([]float64, float64) {
	s := make([]float64, tk)
	mx := math.Inf(-1)
	for j := range tk {
		if !m(i, j) {
			s[j] = math.Inf(-1)
			continue
		}
		var dot float64
		for c := range d {
			dot += q[i*d+c] * k[j*d+c]
		}
		s[j] = scale * dot
		mx = max(mx, s[j])
	}
	if math.IsInf(mx, -1) {
		return make([]float64, tk), mx
	}
	var sum float64
	for j := range s {
		s[j] = math.Exp(s[j] - mx) // exp(-Inf) is 0 for masked keys
		sum += s[j]
	}
	for j := range s {
		s[j] /= sum
	}
	return s, mx + math.Log(sum)
}

// AttentionBackward returns the gradients of [Attention] with respect to q,
// k and v given the upstream gradient dout. It recomputes the forward.
func AttentionBackward(q, k, v, dout []float64, tq, tk, d int, scale float64, m Mask) (dq, dk, dv []float64) {
	dq = make([]float64, tq*d)
	dk = make([]float64, tk*d)
	dv = make([]float64, tk*d)
	if dropped == "attention.mask" {
		m = Full
	}
	for i := range tq {
		p, _ := probs(q, k, i, tk, d, scale, m)
		// delta = rowsum(dout*out) = Σ_j p_j (dout·v_j).
		dp := make([]float64, tk)
		var delta float64
		for j, pj := range p {
			for c := range d {
				dp[j] += dout[i*d+c] * v[j*d+c]
				dv[j*d+c] += pj * dout[i*d+c]
			}
			delta += pj * dp[j]
		}
		delta *= keep("attention.delta")
		kscale := scale
		if dropped == "attention.dk-scale" {
			kscale = 1
		}
		for j, pj := range p {
			ds := pj * (dp[j] - delta)
			for c := range d {
				dq[i*d+c] += scale * ds * k[j*d+c]
				dk[j*d+c] += kscale * ds * q[i*d+c]
			}
		}
	}
	return dq, dk, dv
}

// CausalGQAAttention emits an FP32 CUDA C++ kernel for causal attention
// with grouped KV heads over one sequence of rows tokens:
//
//	o[i, h] = Σ_{u≤i} softmax_u(Scale · q[i, h]·k[u, h/G]) v[u, h/G],  G = Heads/KVHeads
//
// Q and O hold rows of Heads heads of HeadDim values, K and V rows of
// KVHeads heads. It also writes LSE[i, h], the log-sum-exp of row i's
// scaled scores, which [CausalGQAAttentionBackward] reads. One CTA serves
// one (row, head) on the grid (rows, Heads); rows must be at most MaxSeq.
type CausalGQAAttention struct {
	Name    string
	Heads   int
	KVHeads int // divides Heads
	HeadDim int
	MaxSeq  int        // rows per launch at most
	Scale   float32    // zero means 1/sqrt(HeadDim)
	DType   cuda.DType // F32 (the default); no other type is supported
	Threads int
}

// CausalGQAAttentionBackward emits the FP32 backward of
// [CausalGQAAttention]: from Q, K, V, O, LSE and the output gradient dO it
// computes dQ, dK and dV, with
//
//	dS[i, h, u] = P[i, h, u] (dO[i, h]·V[u, h/G] − dO[i, h]·O[i, h]) · Scale
//
// It is two kernels, Name_dq on the grid (rows, Heads) and Name_dkv on the
// grid (rows, KVHeads); each writes its outputs without atomics.
type CausalGQAAttentionBackward CausalGQAAttention

func (k CausalGQAAttention) norm(def, what string) (CausalGQAAttention, error) {
	if k.Name == "" {
		k.Name = def
	}
	if !cIdent(k.Name) {
		return k, fmt.Errorf("%s: bad name %q", what, k.Name)
	}
	if k.KVHeads < 1 || k.Heads < k.KVHeads || k.Heads%k.KVHeads != 0 {
		return k, fmt.Errorf("%s %s: %d query heads over %d kv heads", what, k.Name, k.Heads, k.KVHeads)
	}
	if k.HeadDim < 1 {
		return k, fmt.Errorf("%s %s: head dim %d must be positive", what, k.Name, k.HeadDim)
	}
	// The backward keeps two floats per (group head, row) in shared memory.
	if k.MaxSeq < 1 || 2*4*(k.Heads/k.KVHeads)*k.MaxSeq > 48<<10 {
		return k, fmt.Errorf("%s %s: max seq %d with %d heads per kv head exceeds 48 KiB of shared memory", what, k.Name, k.MaxSeq, k.Heads/k.KVHeads)
	}
	if k.Scale < 0 || math.IsNaN(float64(k.Scale)) || math.IsInf(float64(k.Scale), 0) {
		return k, fmt.Errorf("%s %s: bad scale %g", what, k.Name, k.Scale)
	}
	if k.Scale == 0 {
		k.Scale = float32(1 / math.Sqrt(float64(k.HeadDim)))
	}
	if err := f32Only(k.DType); err != nil {
		return k, fmt.Errorf("%s %s: %w", what, k.Name, err)
	}
	k.DType = cuda.F32
	if k.Threads == 0 {
		k.Threads = 128
	}
	var err error
	if k.Threads, err = normThreads(k.Threads); err != nil {
		return k, fmt.Errorf("%s %s: %w", what, k.Name, err)
	}
	return k, nil
}

// constants returns the constexpr block every attention kernel starts with.
func (k CausalGQAAttention) constants() string {
	return fmt.Sprintf("    constexpr int H = %d, KVH = %d, D = %d, GROUP = H / KVH, MAX_SEQ = %d, THREADS = %d;\n    constexpr float SCALE = %s;\n",
		k.Heads, k.KVHeads, k.HeadDim, k.MaxSeq, k.Threads, floatLiteral(k.Scale))
}

func (CausalGQAAttention) params() []string {
	return []string{
		"float* __restrict__ O",
		"float* __restrict__ LSE",
		"const float* __restrict__ Q",
		"const float* __restrict__ K",
		"const float* __restrict__ V",
		"int rows",
	}
}

// Grid returns the launch grid and block for rows rows.
func (k CausalGQAAttention) Grid(rows int) (grid, block [3]int) {
	return [3]int{rows, k.Heads, 1}, [3]int{cmp0(k.Threads, 128), 1, 1}
}

// attnDot is the device helper every attention kernel uses for a dot
// product of two head vectors.
const attnDot = `#ifndef EG_ATTN_DOT
#define EG_ATTN_DOT
template <int D> EG_DEV float eg_attn_dot(const float* a, const float* b) {
    float s = 0.0f;
    for (int d = 0; d < D; ++d) s += a[d] * b[d];
    return s;
}
#endif
`

// CUDA returns the kernel source without [Prelude].
func (k CausalGQAAttention) CUDA() (string, error) {
	k, err := k.norm("causal_gqa_attn", "causal gqa attention")
	if err != nil {
		return "", err
	}
	var b strings.Builder
	b.WriteString(attnDot)
	fmt.Fprintf(&b, "\n// %s: causal attention, %d heads over %d kv heads of dim %d.\n", k.Name, k.Heads, k.KVHeads, k.HeadDim)
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(%d) %s(\n    %s) {\n", k.Threads, k.Name, strings.Join(k.params(), ",\n    "))
	b.WriteString(k.constants())
	b.WriteString(`    const int i = blockIdx.x, h = blockIdx.y;
    if (i >= rows || rows > MAX_SEQ) return;
    const int kh = h / GROUP;
    __shared__ float s[MAX_SEQ];
    __shared__ float eg_red[32];
    const float* q = Q + ((size_t)i * H + h) * D;
    float mx = -__uint_as_float(0x7f800000u);
    for (int u = threadIdx.x; u <= i; u += THREADS) {
        s[u] = eg_attn_dot<D>(q, K + ((size_t)u * KVH + kh) * D) * SCALE;
        mx = fmaxf(mx, s[u]);
    }
    mx = eg_block_combine<1>(eg_warp_max(mx), eg_red);
    float sum = 0.0f;
    for (int u = threadIdx.x; u <= i; u += THREADS) {
        s[u] = expf(s[u] - mx);
        sum += s[u];
    }
    sum = eg_block_combine<0>(eg_warp_sum(sum), eg_red);
    const float inv = 1.0f / sum;
    for (int d = threadIdx.x; d < D; d += THREADS) {
        float acc = 0.0f;
        for (int u = 0; u <= i; ++u) acc += s[u] * V[((size_t)u * KVH + kh) * D + d];
        O[((size_t)i * H + h) * D + d] = acc * inv;
    }
    if (threadIdx.x == 0) LSE[(size_t)i * H + h] = mx + logf(sum);
}
`)
	return b.String(), nil
}

// Launcher returns void Name_launch(<params...>, cudaStream_t stream).
func (k CausalGQAAttention) Launcher() (string, error) {
	k, err := k.norm("causal_gqa_attn", "causal gqa attention")
	if err != nil {
		return "", err
	}
	return launcher(k.Name, k.params(), func(b *strings.Builder) {
		fmt.Fprintf(b, "    const dim3 grid(rows > 0 ? rows : 0, %d), block(%d);\n", k.Heads, k.Threads)
	}), nil
}

// Emit returns the complete CUDA C++ translation unit ([Prelude], kernel, and launcher).
func (k CausalGQAAttention) Emit() (string, error) { return emit(k) }

func (CausalGQAAttentionBackward) params() []string {
	return []string{
		"float* __restrict__ dQ",
		"float* __restrict__ dK",
		"float* __restrict__ dV",
		"const float* __restrict__ Q",
		"const float* __restrict__ K",
		"const float* __restrict__ V",
		"const float* __restrict__ O",
		"const float* __restrict__ LSE",
		"const float* __restrict__ dO",
		"int rows",
	}
}

// Grids returns the launch grids of Name_dq and Name_dkv, and their block,
// for rows rows.
func (k CausalGQAAttentionBackward) Grids(rows int) (dq, dkv, block [3]int) {
	return [3]int{rows, k.Heads, 1}, [3]int{rows, k.KVHeads, 1}, [3]int{cmp0(k.Threads, 128), 1, 1}
}

// CUDA returns the source of Name_dq and Name_dkv without [Prelude].
//
//	Name_dq(dQ, Q, K, V, O, LSE, dO, rows)
//	Name_dkv(dK, dV, Q, K, V, O, LSE, dO, rows)
func (k CausalGQAAttentionBackward) CUDA() (string, error) {
	a, err := CausalGQAAttention(k).norm("causal_gqa_attn_bwd", "causal gqa attention backward")
	if err != nil {
		return "", err
	}
	const in = "const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,\n    const float* __restrict__ O, const float* __restrict__ LSE, const float* __restrict__ dO, int rows"
	var b strings.Builder
	b.WriteString(attnDot)
	fmt.Fprintf(&b, "\n// %s_dq: dQ of causal attention, one CTA per (row, head).\n", a.Name)
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(%d) %s_dq(\n    float* __restrict__ dQ,\n    %s) {\n", a.Threads, a.Name, in)
	b.WriteString(a.constants())
	b.WriteString(`    const int i = blockIdx.x, h = blockIdx.y;
    if (i >= rows || rows > MAX_SEQ) return;
    const int kh = h / GROUP;
    __shared__ float ds[MAX_SEQ];
    __shared__ float eg_red[32];
    const size_t qi = ((size_t)i * H + h) * D;
    float di = 0.0f;
    for (int d = threadIdx.x; d < D; d += THREADS) di += dO[qi + d] * O[qi + d];
    di = eg_block_combine<0>(eg_warp_sum(di), eg_red);
    const float lse = LSE[(size_t)i * H + h];
    for (int u = threadIdx.x; u <= i; u += THREADS) {
        const size_t ku = ((size_t)u * KVH + kh) * D;
        const float p = expf(eg_attn_dot<D>(Q + qi, K + ku) * SCALE - lse);
        const float dp = eg_attn_dot<D>(dO + qi, V + ku);
        ds[u] = p * (dp - di) * SCALE;
    }
    __syncthreads();
    for (int d = threadIdx.x; d < D; d += THREADS) {
        float acc = 0.0f;
        for (int u = 0; u <= i; ++u) acc += ds[u] * K[((size_t)u * KVH + kh) * D + d];
        dQ[qi + d] = acc;
    }
}
`)
	fmt.Fprintf(&b, "\n// %s_dkv: dK and dV of causal attention, one CTA per (row, kv head).\n", a.Name)
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(%d) %s_dkv(\n    float* __restrict__ dK, float* __restrict__ dV,\n    %s) {\n", a.Threads, a.Name, in)
	b.WriteString(a.constants())
	b.WriteString(`    const int u = blockIdx.x, kh = blockIdx.y;
    if (u >= rows || rows > MAX_SEQ) return;
    // Pair idx is query row u + idx % n of head kh*GROUP + idx / n.
    __shared__ float ps[GROUP * MAX_SEQ], dss[GROUP * MAX_SEQ];
    const int n = rows - u;
    const size_t ku = ((size_t)u * KVH + kh) * D;
    for (int idx = threadIdx.x; idx < GROUP * n; idx += THREADS) {
        const int i = u + idx % n, h = kh * GROUP + idx / n;
        const size_t qi = ((size_t)i * H + h) * D;
        const float p = expf(eg_attn_dot<D>(Q + qi, K + ku) * SCALE - LSE[(size_t)i * H + h]);
        const float dp = eg_attn_dot<D>(dO + qi, V + ku);
        const float di = eg_attn_dot<D>(dO + qi, O + qi);
        ps[idx] = p;
        dss[idx] = p * (dp - di) * SCALE;
    }
    __syncthreads();
    for (int d = threadIdx.x; d < D; d += THREADS) {
        float dk = 0.0f, dv = 0.0f;
        for (int idx = 0; idx < GROUP * n; ++idx) {
            const size_t qi = ((size_t)(u + idx % n) * H + kh * GROUP + idx / n) * D + d;
            dk += dss[idx] * Q[qi];
            dv += ps[idx] * dO[qi];
        }
        dK[ku + d] = dk;
        dV[ku + d] = dv;
    }
}
`)
	return b.String(), nil
}

// Launcher returns void Name_launch(<params...>, cudaStream_t stream), which
// launches Name_dq and Name_dkv.
func (k CausalGQAAttentionBackward) Launcher() (string, error) {
	a, err := CausalGQAAttention(k).norm("causal_gqa_attn_bwd", "causal gqa attention backward")
	if err != nil {
		return "", err
	}
	var b strings.Builder
	fmt.Fprintf(&b, "inline void %s_launch(%s, cudaStream_t stream) {\n", a.Name, strings.Join(k.params(), ", "))
	fmt.Fprintf(&b, "    if (rows <= 0) return;\n    const dim3 gq(rows, %d), gkv(rows, %d), block(%d);\n", a.Heads, a.KVHeads, a.Threads)
	fmt.Fprintf(&b, "    EG_LAUNCH(%s_dq, gq, block, 0, stream, dQ, Q, K, V, O, LSE, dO, rows);\n", a.Name)
	fmt.Fprintf(&b, "    EG_LAUNCH(%s_dkv, gkv, block, 0, stream, dK, dV, Q, K, V, O, LSE, dO, rows);\n}\n", a.Name)
	return b.String(), nil
}

// Emit returns the complete CUDA C++ translation unit ([Prelude], kernels, and launcher).
func (k CausalGQAAttentionBackward) Emit() (string, error) { return emit(k) }
