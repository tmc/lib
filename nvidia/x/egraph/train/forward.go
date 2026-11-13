package train

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudadtype"
)

// RMSNorm emits a CUDA C++ forward kernel for root-mean-square layer
// normalization, the forward of [RMSNormBackward]:
//
//	y[r, i] = x[r, i] * rsqrt(mean_j(x[r, j]^2) + Eps) * w[i]
//
// One CTA normalizes one row r = blockIdx.x.
type RMSNorm struct {
	Name    string
	Cols    int
	Eps     float32
	DType   cudadtype.DType // BF16 (the default), F16, F32
	Threads int
}

func (k RMSNorm) norm() (RMSNorm, string, error) {
	if k.Name == "" {
		k.Name = "rmsnorm"
	}
	if !cIdent(k.Name) {
		return k, "", fmt.Errorf("rmsnorm: bad name %q", k.Name)
	}
	if k.Cols < 1 {
		return k, "", fmt.Errorf("rmsnorm %s: cols %d must be positive", k.Name, k.Cols)
	}
	if k.Eps < 0 {
		return k, "", fmt.Errorf("rmsnorm %s: negative eps %g", k.Name, k.Eps)
	}
	if k.Eps == 0 {
		k.Eps = 1e-5
	}
	if k.DType == 0 {
		k.DType = cudadtype.BF16
	}
	ct, err := bwdCType(k.DType)
	if err != nil {
		return k, "", fmt.Errorf("rmsnorm %s: %w", k.Name, err)
	}
	if k.Threads, err = normThreads(k.Threads); err != nil {
		return k, "", fmt.Errorf("rmsnorm %s: %w", k.Name, err)
	}
	return k, ct, nil
}

func (k RMSNorm) params(ct string) []string {
	return []string{
		ct + "* __restrict__ Y",
		"const " + ct + "* __restrict__ X",
		"const " + ct + "* __restrict__ W",
		"int rows",
	}
}

// Grid returns the launch grid and block for rows rows.
func (k RMSNorm) Grid(rows int) (grid, block [3]int) {
	return [3]int{rows, 1, 1}, [3]int{cmp0(k.Threads, 256), 1, 1}
}

// CUDA returns the kernel source (with [backwardPrelude], without [Prelude]).
func (k RMSNorm) CUDA() (string, error) {
	k, ct, err := k.norm()
	if err != nil {
		return "", err
	}
	var b strings.Builder
	b.WriteString(backwardPrelude)
	fmt.Fprintf(&b, "\n// %s: RMSNorm forward over rows of %d values.\n", k.Name, k.Cols)
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(%d) %s(\n    %s) {\n", k.Threads, k.Name, strings.Join(k.params(ct), ",\n    "))
	fmt.Fprintf(&b, "    constexpr int COLS = %d, THREADS = %d;\n", k.Cols, k.Threads)
	fmt.Fprintf(&b, "    constexpr float EPS = %s, INV_COLS = 1.0f / (float)COLS;\n", floatLiteral(k.Eps))
	fmt.Fprintf(&b, "    using T = %s;\n", ct)
	b.WriteString(`    const int r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float eg_red[32];
    const T* x_row = X + (size_t)r * COLS;
    T* y_row = Y + (size_t)r * COLS;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < COLS; i += THREADS) {
        const float x = eg_to_f32(x_row[i]);
        ss += x * x;
    }
    ss = eg_block_combine<0>(eg_warp_sum(ss), eg_red);
    const float inv_rms = rsqrtf(ss * INV_COLS + EPS);
    for (int i = threadIdx.x; i < COLS; i += THREADS) {
        y_row[i] = eg_from_f32<T>(eg_to_f32(x_row[i]) * inv_rms * eg_to_f32(W[i]));
    }
}
`)
	return b.String(), nil
}

// Launcher returns void Name_launch(<params...>, cudaStream_t stream).
func (k RMSNorm) Launcher() (string, error) {
	k, ct, err := k.norm()
	if err != nil {
		return "", err
	}
	return launcher(k.Name, k.params(ct), func(b *strings.Builder) {
		fmt.Fprintf(b, "    const dim3 grid(rows > 0 ? rows : 0), block(%d);\n", k.Threads)
	}), nil
}

// Emit returns the complete CUDA C++ translation unit ([Prelude], kernel, and launcher).
func (k RMSNorm) Emit() (string, error) { return emit(k) }

// SwiGLU emits a CUDA C++ forward kernel for SwiGLU, the forward of
// [SwiGLUBackward]:
//
//	y[r, i] = silu(g[r, i]) * u[r, i],  silu(g) = g * sigmoid(g)
//
// where GateUp has 2*Cols columns per row (g in 0..Cols-1, u in Cols..2*Cols-1).
type SwiGLU struct {
	Name    string
	Cols    int // output cols (GateUp has 2*Cols)
	DType   cudadtype.DType
	Threads int
}

func (k SwiGLU) norm() (SwiGLU, string, error) {
	if k.Name == "" {
		k.Name = "swiglu"
	}
	if !cIdent(k.Name) {
		return k, "", fmt.Errorf("swiglu: bad name %q", k.Name)
	}
	if k.Cols < 1 {
		return k, "", fmt.Errorf("swiglu %s: cols %d must be positive", k.Name, k.Cols)
	}
	if k.DType == 0 {
		k.DType = cudadtype.BF16
	}
	ct, err := bwdCType(k.DType)
	if err != nil {
		return k, "", fmt.Errorf("swiglu %s: %w", k.Name, err)
	}
	if k.Threads, err = normThreads(k.Threads); err != nil {
		return k, "", fmt.Errorf("swiglu %s: %w", k.Name, err)
	}
	return k, ct, nil
}

func (k SwiGLU) params(ct string) []string {
	return []string{
		ct + "* __restrict__ Y",
		"const " + ct + "* __restrict__ GateUp",
		"int rows",
	}
}

// Grid returns the launch grid and block for rows rows.
func (k SwiGLU) Grid(rows int) (grid, block [3]int) {
	return [3]int{rows, 1, 1}, [3]int{cmp0(k.Threads, 256), 1, 1}
}

// CUDA returns the kernel source (with [backwardPrelude], without [Prelude]).
func (k SwiGLU) CUDA() (string, error) {
	k, ct, err := k.norm()
	if err != nil {
		return "", err
	}
	var b strings.Builder
	b.WriteString(backwardPrelude)
	fmt.Fprintf(&b, "\n// %s: SwiGLU forward over rows of %d values (GateUp width %d).\n", k.Name, k.Cols, 2*k.Cols)
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(%d) %s(\n    %s) {\n", k.Threads, k.Name, strings.Join(k.params(ct), ",\n    "))
	fmt.Fprintf(&b, "    constexpr int COLS = %d, THREADS = %d;\n", k.Cols, k.Threads)
	fmt.Fprintf(&b, "    using T = %s;\n", ct)
	b.WriteString(`    const int r = blockIdx.x;
    if (r >= rows) return;
    const T* gu_row = GateUp + (size_t)r * (2 * COLS);
    T* y_row = Y + (size_t)r * COLS;
    for (int i = threadIdx.x; i < COLS; i += THREADS) {
        const float g = eg_to_f32(gu_row[i]);
        y_row[i] = eg_from_f32<T>(g / (1.0f + expf(-g)) * eg_to_f32(gu_row[COLS + i]));
    }
}
`)
	return b.String(), nil
}

// Launcher returns void Name_launch(<params...>, cudaStream_t stream).
func (k SwiGLU) Launcher() (string, error) {
	k, ct, err := k.norm()
	if err != nil {
		return "", err
	}
	return launcher(k.Name, k.params(ct), func(b *strings.Builder) {
		fmt.Fprintf(b, "    const dim3 grid(rows > 0 ? rows : 0), block(%d);\n", k.Threads)
	}), nil
}

// Emit returns the complete CUDA C++ translation unit ([Prelude], kernel, and launcher).
func (k SwiGLU) Emit() (string, error) { return emit(k) }

// Embedding emits an FP32 CUDA C++ kernel gathering rows of an embedding
// table:
//
//	y[r, :] = table[ids[r], :]
//
// An id outside 0..vocab-1 yields a row of NaNs. One CTA serves one row.
type Embedding struct {
	Name    string
	Cols    int
	DType   cudadtype.DType // F32 (the default); no other type is supported
	Threads int
}

// EmbeddingBackward emits an FP32 CUDA C++ kernel scattering the gradient
// of [Embedding] into the table gradient:
//
//	dTable[ids[r], :] += dY[r, :]
//
// It adds with atomics, so rows sharing an id accumulate, and it skips ids
// outside 0..vocab-1.
type EmbeddingBackward Embedding

func (k Embedding) norm(def, what string) (Embedding, error) {
	if k.Name == "" {
		k.Name = def
	}
	if !cIdent(k.Name) {
		return k, fmt.Errorf("%s: bad name %q", what, k.Name)
	}
	if k.Cols < 1 {
		return k, fmt.Errorf("%s %s: cols %d must be positive", what, k.Name, k.Cols)
	}
	if err := f32Only(k.DType); err != nil {
		return k, fmt.Errorf("%s %s: %w", what, k.Name, err)
	}
	k.DType = cudadtype.F32
	var err error
	if k.Threads, err = normThreads(k.Threads); err != nil {
		return k, fmt.Errorf("%s %s: %w", what, k.Name, err)
	}
	return k, nil
}

func (Embedding) params() []string {
	return []string{
		"float* __restrict__ Y",
		"const float* __restrict__ Table",
		"const int* __restrict__ ids",
		"int rows",
		"int vocab",
	}
}

// Grid returns the launch grid and block for rows rows.
func (k Embedding) Grid(rows int) (grid, block [3]int) {
	return [3]int{rows, 1, 1}, [3]int{cmp0(k.Threads, 256), 1, 1}
}

// CUDA returns the kernel source without [Prelude].
func (k Embedding) CUDA() (string, error) {
	k, err := k.norm("embedding", "embedding")
	if err != nil {
		return "", err
	}
	var b strings.Builder
	fmt.Fprintf(&b, "// %s: gathers rows of %d values from an embedding table.\n", k.Name, k.Cols)
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(%d) %s(\n    %s) {\n", k.Threads, k.Name, strings.Join(k.params(), ",\n    "))
	fmt.Fprintf(&b, "    constexpr int COLS = %d, THREADS = %d;\n", k.Cols, k.Threads)
	b.WriteString(`    const int r = blockIdx.x;
    if (r >= rows) return;
    const int id = ids[r];
    const bool ok = id >= 0 && id < vocab;
    float* y_row = Y + (size_t)r * COLS;
    for (int i = threadIdx.x; i < COLS; i += THREADS) {
        y_row[i] = ok ? Table[(size_t)id * COLS + i] : __uint_as_float(0x7fc00000u);
    }
}
`)
	return b.String(), nil
}

// Launcher returns void Name_launch(<params...>, cudaStream_t stream).
func (k Embedding) Launcher() (string, error) {
	k, err := k.norm("embedding", "embedding")
	if err != nil {
		return "", err
	}
	return launcher(k.Name, k.params(), func(b *strings.Builder) {
		fmt.Fprintf(b, "    const dim3 grid(rows > 0 ? rows : 0), block(%d);\n", k.Threads)
	}), nil
}

// Emit returns the complete CUDA C++ translation unit ([Prelude], kernel, and launcher).
func (k Embedding) Emit() (string, error) { return emit(k) }

func (EmbeddingBackward) params() []string {
	return []string{
		"float* __restrict__ dTable",
		"const float* __restrict__ dY",
		"const int* __restrict__ ids",
		"int rows",
		"int vocab",
	}
}

// Grid returns the launch grid and block for rows rows.
func (k EmbeddingBackward) Grid(rows int) (grid, block [3]int) { return Embedding(k).Grid(rows) }

// CUDA returns the kernel source without [Prelude].
func (k EmbeddingBackward) CUDA() (string, error) {
	e, err := Embedding(k).norm("embedding_bwd", "embedding backward")
	if err != nil {
		return "", err
	}
	var b strings.Builder
	fmt.Fprintf(&b, "// %s: scatters rows of %d gradient values into an embedding table gradient.\n", e.Name, e.Cols)
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(%d) %s(\n    %s) {\n", e.Threads, e.Name, strings.Join(k.params(), ",\n    "))
	fmt.Fprintf(&b, "    constexpr int COLS = %d, THREADS = %d;\n", e.Cols, e.Threads)
	b.WriteString(`    const int r = blockIdx.x;
    if (r >= rows) return;
    const int id = ids[r];
    if (id < 0 || id >= vocab) return;
    const float* dy_row = dY + (size_t)r * COLS;
    float* dt_row = dTable + (size_t)id * COLS;
    for (int i = threadIdx.x; i < COLS; i += THREADS) {
        atomicAdd(&dt_row[i], dy_row[i]);
    }
}
`)
	return b.String(), nil
}

// Launcher returns void Name_launch(<params...>, cudaStream_t stream).
func (k EmbeddingBackward) Launcher() (string, error) {
	e, err := Embedding(k).norm("embedding_bwd", "embedding backward")
	if err != nil {
		return "", err
	}
	return launcher(e.Name, k.params(), func(b *strings.Builder) {
		fmt.Fprintf(b, "    const dim3 grid(rows > 0 ? rows : 0), block(%d);\n", e.Threads)
	}), nil
}

// Emit returns the complete CUDA C++ translation unit ([Prelude], kernel, and launcher).
func (k EmbeddingBackward) Emit() (string, error) { return emit(k) }

// RoPE emits an FP32 CUDA C++ kernel applying rotary position embeddings in
// place, in the rotate-half layout of Llama and Hugging Face models. X holds
// rows of Heads heads of HeadDim values, and row r is at position r. For
// each head and each d < HeadDim/2, with a = r * InvFreq[d],
//
//	x[d]           ←  x[d] cos(a) − x[d+HeadDim/2] sign·sin(a)
//	x[d+HeadDim/2] ←  x[d] sign·sin(a) + x[d+HeadDim/2] cos(a)
//
// sign = 1 rotates; sign = −1 applies the transpose, which is the backward.
// InvFreq holds HeadDim/2 inverse frequencies, so the caller chooses the
// base and any frequency scaling (Llama-3, YaRN).
type RoPE struct {
	Name    string
	Heads   int
	HeadDim int             // even
	DType   cudadtype.DType // F32 (the default); no other type is supported
	Threads int
}

func (k RoPE) norm() (RoPE, error) {
	if k.Name == "" {
		k.Name = "rope"
	}
	if !cIdent(k.Name) {
		return k, fmt.Errorf("rope: bad name %q", k.Name)
	}
	if k.Heads < 1 || k.HeadDim < 2 || k.HeadDim%2 != 0 {
		return k, fmt.Errorf("rope %s: %d heads of dim %d, want positive heads and an even dim", k.Name, k.Heads, k.HeadDim)
	}
	if err := f32Only(k.DType); err != nil {
		return k, fmt.Errorf("rope %s: %w", k.Name, err)
	}
	k.DType = cudadtype.F32
	var err error
	if k.Threads, err = normThreads(k.Threads); err != nil {
		return k, fmt.Errorf("rope %s: %w", k.Name, err)
	}
	return k, nil
}

func (RoPE) params() []string {
	return []string{
		"float* __restrict__ X",
		"const float* __restrict__ InvFreq",
		"int rows",
		"float sign",
	}
}

// Grid returns the launch grid and block for rows rows.
func (k RoPE) Grid(rows int) (grid, block [3]int) {
	return [3]int{rows, 1, 1}, [3]int{cmp0(k.Threads, 256), 1, 1}
}

// CUDA returns the kernel source without [Prelude].
func (k RoPE) CUDA() (string, error) {
	k, err := k.norm()
	if err != nil {
		return "", err
	}
	var b strings.Builder
	fmt.Fprintf(&b, "// %s: rotary embedding of %d heads of dim %d, row r at position r.\n", k.Name, k.Heads, k.HeadDim)
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(%d) %s(\n    %s) {\n", k.Threads, k.Name, strings.Join(k.params(), ",\n    "))
	fmt.Fprintf(&b, "    constexpr int H = %d, D = %d, HALF = D / 2, THREADS = %d;\n", k.Heads, k.HeadDim, k.Threads)
	b.WriteString(`    const int r = blockIdx.x;
    if (r >= rows) return;
    float* x_row = X + (size_t)r * H * D;
    for (int idx = threadIdx.x; idx < H * HALF; idx += THREADS) {
        const int h = idx / HALF, d = idx % HALF;
        float sn, cs;
        sincosf((float)r * InvFreq[d], &sn, &cs);
        sn *= sign;
        float* x = x_row + h * D;
        const float x0 = x[d], x1 = x[d + HALF];
        x[d] = x0 * cs - x1 * sn;
        x[d + HALF] = x0 * sn + x1 * cs;
    }
}
`)
	return b.String(), nil
}

// Launcher returns void Name_launch(<params...>, cudaStream_t stream).
func (k RoPE) Launcher() (string, error) {
	k, err := k.norm()
	if err != nil {
		return "", err
	}
	return launcher(k.Name, k.params(), func(b *strings.Builder) {
		fmt.Fprintf(b, "    const dim3 grid(rows > 0 ? rows : 0), block(%d);\n", k.Threads)
	}), nil
}

// Emit returns the complete CUDA C++ translation unit ([Prelude], kernel, and launcher).
func (k RoPE) Emit() (string, error) { return emit(k) }

// A source is a kernel descriptor: its kernels and their host launchers.
type source interface {
	CUDA() (string, error)
	Launcher() (string, error)
}

func emit(k source) (string, error) {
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

func f32Only(d cudadtype.DType) error {
	if d != 0 && d != cudadtype.F32 {
		return fmt.Errorf("unsupported dtype %v (want f32)", d)
	}
	return nil
}

// cmp0 returns v, or def when v is zero.
func cmp0(v, def int) int {
	if v == 0 {
		return def
	}
	return v
}
