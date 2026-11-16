package nvl72

import (
	"fmt"
	"math"
	"strings"
)

// RubinTargetArch is the target the Rubin collective kernel builds for:
// nvcc 13.4 lists compute_107, and sm_107f is its family target.
const RubinTargetArch = "sm_107f"

const rubinNVLink6MultimemPrelude = `#ifndef EG_RUBIN_NVLINK6_MULTIMEM_PRELUDE
#define EG_RUBIN_NVLINK6_MULTIMEM_PRELUDE

EG_DEV float eg_rubin_multimem_ld_reduce_relaxed_sys_add_f32(const float* sym_base, size_t elem_idx) {
#if defined(EG_HOST_EMU) || defined(EG_EMU)
    return eg_emu_multimem_ld_reduce_add_f32(sym_base, elem_idx);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float r;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.f32 %0, [%1];" : "=f"(r) : "l"(sym_base + elem_idx));
    return r;
#else
    return sym_base[elem_idx];
#endif
}

EG_DEV void eg_rubin_multimem_st_relaxed_sys_f32(float* sym_base, size_t elem_idx, float val) {
#if defined(EG_HOST_EMU) || defined(EG_EMU)
    eg_emu_multimem_st_f32(sym_base, elem_idx, val);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("multimem.st.relaxed.sys.global.f32 [%0], %1;" :: "l"(sym_base + elem_idx), "f"(val) : "memory");
#else
    sym_base[elem_idx] = val;
#endif
}

#endif // EG_RUBIN_NVLINK6_MULTIMEM_PRELUDE
`

// RubinNVL144AllReduceResidualRMSNorm wraps an NVLink symmetric-memory
// collective kernel (Target "sm_107f", NumRanks ranks, which the caller must
// set) that fuses multimem.ld_reduce.relaxed.sys.global.add.f32
// across all ranks with residual addition, multimem.st.relaxed.sys.global.f32
// broadcast of the post-residual sum, and RMSNorm.
type RubinNVL144AllReduceResidualRMSNorm struct {
	Name      string
	Target    string
	NumRanks  int
	HiddenDim int
	Cols      int
	Eps       float32
	Threads   int
}

func (k RubinNVL144AllReduceResidualRMSNorm) norm() (RubinNVL144AllReduceResidualRMSNorm, error) {
	if k.Name == "" {
		k.Name = "rubin_nvl144_allreduce_residual_rmsnorm"
	}
	if !cIdent(k.Name) {
		return k, fmt.Errorf("rubin nvl144 allreduce residual rmsnorm: bad kernel name %q", k.Name)
	}
	if k.Target == "" {
		k.Target = RubinTargetArch
	}
	if k.Target != RubinTargetArch {
		return k, fmt.Errorf("rubin nvl144 allreduce residual rmsnorm %s: target %q must be %q", k.Name, k.Target, RubinTargetArch)
	}
	if k.NumRanks < 1 {
		return k, fmt.Errorf("rubin nvl144 allreduce residual rmsnorm %s: NumRanks %d must be >= 1", k.Name, k.NumRanks)
	}
	cols := k.HiddenDim
	if cols == 0 {
		cols = k.Cols
	}
	if cols == 0 {
		cols = 128
	}
	if cols < 2 || cols%2 != 0 {
		return k, fmt.Errorf("rubin nvl144 allreduce residual rmsnorm %s: HiddenDim %d must be a positive multiple of 2", k.Name, cols)
	}
	k.HiddenDim = cols
	k.Cols = cols
	if k.Eps == 0 {
		k.Eps = 1e-6
	}
	if k.Threads == 0 {
		k.Threads = 256
	}
	if k.Threads < 32 || k.Threads > 1024 || k.Threads%32 != 0 {
		return k, fmt.Errorf("rubin nvl144 allreduce residual rmsnorm %s: Threads %d must be a multiple of 32 in 32..1024",
			k.Name, k.Threads)
	}
	return k, nil
}

func (k RubinNVL144AllReduceResidualRMSNorm) params() []string {
	return []string{
		"int rows",
		"const float* __restrict__ sym_partials",
		"const float* __restrict__ residual",
		"const float* __restrict__ weight",
		"float* __restrict__ sum_out",
		"float* __restrict__ norm_out",
	}
}

// Grid returns the launch grid and CTA block dimensions for rows token rows.
func (k RubinNVL144AllReduceResidualRMSNorm) Grid(rows int) (grid, block [3]int) {
	threads := k.Threads
	if threads == 0 {
		threads = 256
	}
	if rows < 1 {
		rows = 1
	}
	return [3]int{rows, 1, 1}, [3]int{threads, 1, 1}
}

// CUDA returns the device kernel source for RubinNVL144AllReduceResidualRMSNorm
// without file preludes.
func (k RubinNVL144AllReduceResidualRMSNorm) CUDA() (string, error) {
	k, err := k.norm()
	if err != nil {
		return "", err
	}
	per := (k.HiddenDim + k.Threads - 1) / k.Threads
	var b strings.Builder
	fmt.Fprintf(&b, "// %s: %d-rank NVLink 6 (%s) multimem.ld_reduce.relaxed.sys.global.add + multimem.st.relaxed.sys.global + RMSNorm over %d cols.\n",
		k.Name, k.NumRanks, k.Target, k.HiddenDim)
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(%d) %s(\n    %s) {\n",
		k.Threads, k.Name, strings.Join(k.params(), ",\n    "))
	fmt.Fprintf(&b, "    constexpr int COLS = %d, THREADS = %d, PER = %d, NUM_RANKS = %d;\n",
		k.HiddenDim, k.Threads, per, k.NumRanks)
	fmt.Fprintf(&b, "    constexpr float EPS = %s;\n", floatLiteral(k.Eps))
	b.WriteString(`    (void)NUM_RANKS;
    const int row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    __shared__ float eg_red[32];

    const size_t rank_elems = (size_t)rows * COLS;
    const float* local_res = eg_nvlink_local_ptr(residual, rank_elems);
    const float* local_w = eg_nvlink_local_ptr(weight, (size_t)COLS);

    float h_reg[PER];
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int col = tid + j * THREADS;
        if (col < COLS) {
            const size_t idx = (size_t)row * COLS + col;
            const float ar = eg_rubin_multimem_ld_reduce_relaxed_sys_add_f32(sym_partials, idx);
            const float res = local_res[idx];
            const float h = ar + res;
            eg_rubin_multimem_st_relaxed_sys_f32(sum_out, idx, h);
            h_reg[j] = h;
            sq += h * h;
        } else {
            h_reg[j] = 0.0f;
        }
    }
    sq = eg_warp_sum(sq);
    if constexpr (THREADS > 32) {
        sq = eg_block_combine<0>(sq, eg_red);
    }
    const float inv_rms = rsqrtf(sq / (float)COLS + EPS);

#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int col = tid + j * THREADS;
        if (col < COLS) {
            const size_t idx = (size_t)row * COLS + col;
            const float w = local_w[col];
            const float y = h_reg[j] * inv_rms * w;
            eg_rubin_multimem_st_relaxed_sys_f32(norm_out, idx, y);
        }
    }
}
`)
	return b.String(), nil
}

// Launcher returns the host launcher function for RubinNVL144AllReduceResidualRMSNorm.
func (k RubinNVL144AllReduceResidualRMSNorm) Launcher() (string, error) {
	k, err := k.norm()
	if err != nil {
		return "", err
	}
	params := k.params()
	var b strings.Builder
	fmt.Fprintf(&b, "inline void %s_launch(%s, cudaStream_t stream) {\n", k.Name, strings.Join(params, ", "))
	fmt.Fprintf(&b, "    if (rows > 0) EG_LAUNCH(%s, dim3(rows), dim3(%d), 0, stream, %s);\n}\n",
		k.Name, k.Threads, strings.Join(paramNames(params), ", "))
	return b.String(), nil
}

// CUDAFile returns a complete standalone CUDA translation unit for target
// sm_107f including [Prelude], [CollectivePrelude], NVLink 6 multimem PTX
// helpers, the kernel definition, and its host launcher.
func (k RubinNVL144AllReduceResidualRMSNorm) CUDAFile() (string, error) {
	src, err := k.CUDA()
	if err != nil {
		return "", err
	}
	launcher, err := k.Launcher()
	if err != nil {
		return "", err
	}
	return Prelude + "\n" + CollectivePrelude + "\n" + rubinNVLink6MultimemPrelude + "\n" + src + "\n" + launcher, nil
}

// Source is an alias for [RubinNVL144AllReduceResidualRMSNorm.CUDAFile].
func (k RubinNVL144AllReduceResidualRMSNorm) Source() (string, error) {
	return k.CUDAFile()
}

// Reference computes the exact host reference for
// RubinNVL144AllReduceResidualRMSNorm across len(partials) ranks (e.g. 144
// ranks on Vera Rubin NVL144). Each partials[r] slice and residual have length
// rows * HiddenDim, and weight has length HiddenDim.
func (k RubinNVL144AllReduceResidualRMSNorm) Reference(partials [][]float32, residual, weight []float32) (sumOut, normOut []float32, err error) {
	if k.HiddenDim == 0 && k.Cols == 0 && len(weight) >= 2 && len(weight)%2 == 0 {
		k.HiddenDim = len(weight)
	}
	if k.NumRanks == 0 && len(partials) > 0 {
		k.NumRanks = len(partials)
	}
	k, err = k.norm()
	if err != nil {
		return nil, nil, err
	}
	if len(partials) != k.NumRanks {
		return nil, nil, fmt.Errorf("rubin nvl144 allreduce residual rmsnorm %s reference: partials len %d != NumRanks %d",
			k.Name, len(partials), k.NumRanks)
	}
	if len(weight) != k.HiddenDim {
		return nil, nil, fmt.Errorf("rubin nvl144 allreduce residual rmsnorm %s reference: weight len %d != HiddenDim %d",
			k.Name, len(weight), k.HiddenDim)
	}
	if len(residual) == 0 || len(residual)%k.HiddenDim != 0 {
		return nil, nil, fmt.Errorf("rubin nvl144 allreduce residual rmsnorm %s reference: residual len %d must be a positive multiple of %d",
			k.Name, len(residual), k.HiddenDim)
	}
	totalElems := len(residual)
	for r, p := range partials {
		if len(p) != totalElems {
			return nil, nil, fmt.Errorf("rubin nvl144 allreduce residual rmsnorm %s reference: partials[%d] len %d != %d",
				k.Name, r, len(p), totalElems)
		}
	}

	rows := totalElems / k.HiddenDim
	sumOut = make([]float32, totalElems)
	normOut = make([]float32, totalElems)

	for row := 0; row < rows; row++ {
		var sq float32
		rowOff := row * k.HiddenDim
		for col := 0; col < k.HiddenDim; col++ {
			idx := rowOff + col
			var ar float32
			for r := 0; r < k.NumRanks; r++ {
				ar += partials[r][idx]
			}
			h := ar + residual[idx]
			sumOut[idx] = h
			sq += h * h
		}
		meanSq := sq/float32(k.HiddenDim) + k.Eps
		invRMS := float32(1.0 / math.Sqrt(float64(meanSq)))
		for col := 0; col < k.HiddenDim; col++ {
			idx := rowOff + col
			normOut[idx] = sumOut[idx] * invRMS * weight[col]
		}
	}
	return sumOut, normOut, nil
}
