package ptxlib

import (
	"fmt"
	"strings"
)

// Snippet is a self-contained, zero-header CUDA C++ / inline PTX helper unit
// together with its sm_121a SASS opcode contract.
type Snippet struct {
	Name          string   // stable identifier, e.g. "fast_math"
	MinArch       int      // minimum __CUDA_ARCH__ (e.g. 800, 900, 1200)
	PreventsSmell string   // SASS anti-pattern eliminated by this snippet
	WantOpcodes   []string // sm_121a SASS opcodes expected when compiled
	ForbidOpcodes []string // sm_121a SASS opcodes forbidden when compiled
	Source        string   // zero-header CUDA C++ source
}

// FastMath returns inline PTX fast reciprocal, base-2 exponential, and
// BF16x2 sigmoid helpers that compile to MUFU.RCP / MUFU.EX2 with zero
// CALL.REL.NOINC IEEE-754 division slowpaths.
func FastMath() Snippet {
	return Snippet{
		Name:          "fast_math",
		MinArch:       800,
		PreventsSmell: "CALL.REL.NOINC software IEEE-754 division slowpath in sigmoid/SwiGLU",
		WantOpcodes:   []string{"MUFU.RCP", "MUFU.EX2"},
		ForbidOpcodes: []string{"CALL.REL.NOINC"},
		Source: `// ptxlib: fast_math (eliminates CALL.REL.NOINC IEEE division slowpath)
__device__ __forceinline__ float fast_rcp_ftz(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float fast_exp2_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float fast_sigmoid_f32(float x) {
    const float log2e = 1.4426950408889634074f;
    return fast_rcp_ftz(1.0f + fast_exp2_ftz(-x * log2e));
}

__device__ __forceinline__ unsigned int ptxlib_f32x2_to_bf16x2(float lo, float hi) {
    unsigned int out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

__device__ __forceinline__ unsigned int fast_sigmoid_bf16x2(float x0, float x1) {
    return ptxlib_f32x2_to_bf16x2(fast_sigmoid_f32(x0), fast_sigmoid_f32(x1));
}
`,
	}
}

// StMatrix returns warp-level shared-memory matrix store helpers
// (stmatrix.sync.aligned.m8n8.x4 and .trans) that compile to STSM.16.MT88.4
// on sm_90+/sm_121a, eliminating 64 scalar STS.U16 stores per tile.
func StMatrix() Snippet {
	return Snippet{
		Name:          "stmatrix",
		MinArch:       900,
		PreventsSmell: "64 scalar STS.U16 shared-memory stores per tile",
		WantOpcodes:   []string{"STSM.16.MT88.4"},
		ForbidOpcodes: []string{"CALL.REL.NOINC"},
		Source: `// ptxlib: stmatrix (eliminates scalar STS.U16 tile stores via STSM.16.MT88.4)
__device__ __forceinline__ void stmatrix_m8n8_x4(
    void* smem_ptr,
    unsigned int r0, unsigned int r1, unsigned int r2, unsigned int r3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    unsigned int addr = (unsigned int)__cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
        :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
        : "memory"
    );
#else
    unsigned int* dst = (unsigned int*)smem_ptr;
    dst[0] = r0; dst[1] = r1; dst[2] = r2; dst[3] = r3;
#endif
}

__device__ __forceinline__ void stmatrix_m8n8_x4_trans(
    void* smem_ptr,
    unsigned int r0, unsigned int r1, unsigned int r2, unsigned int r3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    unsigned int addr = (unsigned int)__cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "stmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
        :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
        : "memory"
    );
#else
    unsigned int* dst = (unsigned int*)smem_ptr;
    dst[0] = r0; dst[1] = r1; dst[2] = r2; dst[3] = r3;
#endif
}
`,
	}
}

// RedGlobalVec returns vectorized FP32 global L2 atomic reduction helpers
// (red.global.v2.f32.add and red.global.v4.f32.add) that compile to
// REDG.E.ADD.F32x2 / REDG.E.ADD.F32x4 on sm_90+/sm_121a.
func RedGlobalVec() Snippet {
	return Snippet{
		Name:          "red_global_vec",
		MinArch:       900,
		PreventsSmell: "16 scalar REDG.F32 global L2 atomics per thread",
		WantOpcodes:   []string{"REDG.E.ADD.F32x2", "REDG.E.ADD.F32x4"},
		ForbidOpcodes: []string{"CALL.REL.NOINC"},
		Source: `// ptxlib: red_global_vec (2x-4x fewer L2 atomics via REDG.E.ADD.F32x2 / F32x4)
__device__ __forceinline__ void red_global_v2_f32_add(float* addr, float v0, float v1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "red.global.v2.f32.add [%0], {%1, %2};\n"
        :: "l"(addr), "f"(v0), "f"(v1)
        : "memory"
    );
#else
    asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(addr), "f"(v0) : "memory");
    asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(addr + 1), "f"(v1) : "memory");
#endif
}

__device__ __forceinline__ void red_global_v4_f32_add(
    float* addr, float v0, float v1, float v2, float v3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "red.global.v4.f32.add [%0], {%1, %2, %3, %4};\n"
        :: "l"(addr), "f"(v0), "f"(v1), "f"(v2), "f"(v3)
        : "memory"
    );
#else
    asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(addr), "f"(v0) : "memory");
    asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(addr + 1), "f"(v1) : "memory");
    asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(addr + 2), "f"(v2) : "memory");
    asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(addr + 3), "f"(v3) : "memory");
#endif
}
`,
	}
}

// CPAsyncPipeline returns pipelined cp.async helpers and stage wait macros
// (cp_async_wait_group<N> and PTXLIB_CP_ASYNC_WAIT_GROUP(N)) that keep N
// groups in flight instead of draining the entire pipeline with wait_group 0.
func CPAsyncPipeline() Snippet {
	return Snippet{
		Name:          "cp_async_pipeline",
		MinArch:       800,
		PreventsSmell: "unconditional cp.async.wait_group 0 (DEPBAR.LE 0) pipeline drains",
		WantOpcodes:   []string{"LDGSTS", "DEPBAR.LE"},
		ForbidOpcodes: []string{"CALL.REL.NOINC"},
		Source: `// ptxlib: cp_async_pipeline (pipelined cp.async stage overlap without full drains)
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    unsigned int addr = (unsigned int)__cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(addr), "l"(gmem_ptr)
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_commit_group() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

#define PTXLIB_CP_ASYNC_WAIT_GROUP(N) \
    asm volatile("cp.async.wait_group " #N ";\n" ::: "memory")

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
`,
	}
}

// TMABulkCopy returns Blackwell sm_121a (__CUDA_ARCH__ >= 1200) 1D bulk TMA
// copy and shared-memory mbarrier building blocks compiling to UBLKCP.S.G.
func TMABulkCopy() Snippet {
	return Snippet{
		Name:          "tma_1d_bulk_copy",
		MinArch:       1200,
		PreventsSmell: "per-thread address ALU and multi-warp LDGSTS contention on large tile loads",
		WantOpcodes:   []string{"UBLKCP.S.G"},
		ForbidOpcodes: []string{"CALL.REL.NOINC"},
		Source: `// ptxlib: tma_1d_bulk_copy (sm_120+ / sm_121a single-warp 1D TMA bulk copy)
__device__ __forceinline__ void ptxlib_mbarrier_init(unsigned long long* mbar, unsigned int arrive_count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    unsigned int addr = (unsigned int)__cvta_generic_to_shared(mbar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(arrive_count) : "memory");
#endif
}

__device__ __forceinline__ void ptxlib_mbarrier_arrive_expect_tx(unsigned long long* mbar, unsigned int tx_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    unsigned int addr = (unsigned int)__cvta_generic_to_shared(mbar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(addr), "r"(tx_bytes) : "memory");
#endif
}

__device__ __forceinline__ void ptxlib_mbarrier_wait_parity(unsigned long long* mbar, unsigned int parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    unsigned int addr = (unsigned int)__cvta_generic_to_shared(mbar);
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "LAB_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra LAB_WAIT_%=;\n"
        "}\n"
        :: "r"(addr), "r"(parity)
        : "memory"
    );
#endif
}

__device__ __forceinline__ void tma_1d_bulk_copy(
    void* smem_dst, const void* gmem_src, unsigned int bytes, unsigned long long* mbar)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    unsigned int dst_addr = (unsigned int)__cvta_generic_to_shared(smem_dst);
    unsigned int mbar_addr = (unsigned int)__cvta_generic_to_shared(mbar);
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
        :: "r"(dst_addr), "l"(gmem_src), "r"(bytes), "r"(mbar_addr)
        : "memory"
    );
#endif
}
`,
	}
}

// MXFP8QMMA returns Blackwell sm_121a (__CUDA_ARCH__ >= 1200) FP8 E4M3
// hardware cast and MXFP8 per-32 UE8M0 block-scaled Tensor Core MMA helpers
// compiling to QMMA.SF.16832.
func MXFP8QMMA() Snippet {
	return Snippet{
		Name:          "mxfp8_qmma_sf_16832",
		MinArch:       1200,
		PreventsSmell: "BF16 HMMA.16816 throughput ceiling on bandwidth/compute-bound projections",
		WantOpcodes:   []string{"QMMA.SF.16832"},
		ForbidOpcodes: []string{"CALL.REL.NOINC"},
		Source: `// ptxlib: mxfp8_qmma_sf_16832 (sm_120+ / sm_121a per-32 UE8M0 block-scaled FP8 MMA)
__device__ __forceinline__ unsigned short cvt_f32x2_to_e4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    unsigned short out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
    return out;
#else
    return 0;
#endif
}

__device__ __forceinline__ void mxfp8_qmma_sf_16832(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3,
    unsigned int scale_a, unsigned int scale_b)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {0, 0}, %15, {0, 0};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(scale_a), "r"(scale_b)
    );
#else
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}
`,
	}
}

// AllSnippets returns all sm_121a helper snippets in canonical order.
func AllSnippets() []Snippet {
	return []Snippet{
		FastMath(),
		StMatrix(),
		RedGlobalVec(),
		CPAsyncPipeline(),
		TMABulkCopy(),
		MXFP8QMMA(),
	}
}

// Compose concatenates the given snippets into a single header-guarded CUDA C++
// prelude, deduplicating repeated snippets by Name while preserving first-seen
// order.
func Compose(snippets ...Snippet) string {
	var b strings.Builder
	b.WriteString("#ifndef PTXLIB_SM121_HELPERS_H\n")
	b.WriteString("#define PTXLIB_SM121_HELPERS_H\n\n")
	seen := make(map[string]bool, len(snippets))
	for _, s := range snippets {
		if s.Name == "" || seen[s.Name] {
			continue
		}
		seen[s.Name] = true
		b.WriteString(s.Source)
		if !strings.HasSuffix(s.Source, "\n") {
			b.WriteByte('\n')
		}
		b.WriteByte('\n')
	}
	b.WriteString("#endif // PTXLIB_SM121_HELPERS_H\n")
	return b.String()
}

// Prelude returns the complete header-guarded CUDA C++ prelude containing all
// snippets from [AllSnippets].
func Prelude() string {
	return Compose(AllSnippets()...)
}

// VerificationHarnessSource returns a zero-header CUDA C++ translation unit
// containing [Prelude] plus one minimal __global__ probe kernel per snippet so
// offline nvcc + ptxas -arch=<target> + nvdisasm can verify every emitted SASS
// opcode without touching a GPU.
func VerificationHarnessSource() string {
	return fmt.Sprintf(`%s
extern "C" {

__global__ void probe_fast_math(unsigned int* out, const float* in) {
    int i = threadIdx.x;
    out[i] = fast_sigmoid_bf16x2(in[2 * i], in[2 * i + 1]);
}

__global__ void probe_stmatrix(unsigned int* out, const unsigned int* in) {
    __shared__ unsigned int smem[512];
    int tid = threadIdx.x;
    stmatrix_m8n8_x4(smem + (tid & 31) * 4, in[0], in[1], in[2], in[3]);
    stmatrix_m8n8_x4_trans(smem + 256 + (tid & 31) * 4, in[0], in[1], in[2], in[3]);
    __syncthreads();
    out[tid] = smem[tid] ^ smem[256 + tid];
}

__global__ void probe_red_global_vec(float* out, const float* in) {
    int tid = threadIdx.x;
    red_global_v2_f32_add(out + tid * 2, in[0], in[1]);
    red_global_v4_f32_add(out + 64 + tid * 4, in[0], in[1], in[2], in[3]);
}

__global__ void probe_cp_async_pipeline(unsigned int* out, const unsigned int* in) {
    __shared__ __align__(16) unsigned int smem[2][128];
    int tid = threadIdx.x;
    cp_async_cg_16(&smem[0][tid * 4], in + tid * 4);
    cp_async_commit_group();
    cp_async_cg_16(&smem[1][tid * 4], in + 128 + tid * 4);
    cp_async_commit_group();
    cp_async_wait_group<1>();
    __syncthreads();
    unsigned int v = smem[0][tid * 4];
    PTXLIB_CP_ASYNC_WAIT_GROUP(0);
    __syncthreads();
    out[tid] = v + smem[1][tid * 4];
}

__global__ void probe_tma_1d_bulk_copy(unsigned int* out, const unsigned int* in) {
    __shared__ __align__(128) unsigned int smem[64];
    __shared__ __align__(8) unsigned long long mbar;
    if (threadIdx.x == 0) {
        ptxlib_mbarrier_init(&mbar, 1);
        ptxlib_mbarrier_arrive_expect_tx(&mbar, 256);
        tma_1d_bulk_copy(smem, in, 256, &mbar);
    }
    __syncthreads();
    ptxlib_mbarrier_wait_parity(&mbar, 0);
    out[threadIdx.x] = smem[threadIdx.x & 63];
}

__global__ void probe_mxfp8_qmma_sf_16832(
    float* out,
    const float* fin,
    unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    unsigned int sa, unsigned int sb)
{
    unsigned short lo = cvt_f32x2_to_e4m3x2(fin[0], fin[1]);
    unsigned short hi = cvt_f32x2_to_e4m3x2(fin[2], fin[3]);
    unsigned int a0 = ((unsigned int)hi << 16) | (unsigned int)lo;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    mxfp8_qmma_sf_16832(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3, sa, sb);
    int base = threadIdx.x * 4;
    out[base + 0] = d0;
    out[base + 1] = d1;
    out[base + 2] = d2;
    out[base + 3] = d3;
}

} // extern "C"
`, Prelude())
}
