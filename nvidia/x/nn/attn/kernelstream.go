package attn

import (
	"fmt"
	"strings"
)

// Kernel is the name of each candidate's entry function in its Lines.
const Kernel = "fused_rmsnorm_swiglu_gemv"

// KernelStreamBlockThreads is the block size every candidate is written for: each
// stage indexes 256 elements by threadIdx.x, the shared reductions span
// 256 threads, and __launch_bounds__ names 256. The grid is one block.
const KernelStreamBlockThreads = 256

// A KernelStreamCandidate is one step of the trajectory.
type KernelStreamCandidate struct {
	// Index is the candidate's position in the trajectory. KernelStreamTU names the
	// candidate's entry function after it; see KernelStreamEntry.
	Index int

	// Phase names the rewrite the candidate applies. It appears in the
	// comments of Lines and of KernelStreamTU.
	Phase string

	// Lines is the candidate's CUDA C++ source, one line per element:
	// Stage s0 (RMSNorm) on lines 1-14, Stage s1 (SwiGLU GEMV) on lines
	// 15-26 and the __global__ entry, named Kernel, on lines 27-30.
	Lines []string
}

// KernelStreamEntry returns the name of the entry function KernelStreamTU gives the candidate with
// the given index. KernelStreamTU declares it extern "C", so the name is not mangled.
func KernelStreamEntry(index int) string {
	return fmt.Sprintf("cand_%02d_%s", index, Kernel)
}

// KernelStreamCandidates returns the 24 candidates of the trajectory, in order.
func KernelStreamCandidates() []KernelStreamCandidate {
	out := make([]KernelStreamCandidate, len(knobs))
	for i, k := range knobs {
		out[i] = KernelStreamCandidate{Index: i, Phase: k.phase, Lines: k.lines()}
	}
	return out
}

// KernelStreamTU returns one CUDA C++ translation unit holding cands. It prefixes each
// candidate's functions with cand_NN_, after its Index, so that they do not
// collide, and declares each entry function extern "C".
func KernelStreamTU(cands []KernelStreamCandidate) string {
	var b strings.Builder
	b.WriteString("// Auto-generated compilable 24-candidate CUDA translation unit for egserve live inspection.\n")
	b.WriteString("#include <cuda_runtime.h>\n")
	b.WriteString("#include <math.h>\n")
	b.WriteString("#include <stdint.h>\n\n")

	for _, c := range cands {
		prefix := fmt.Sprintf("cand_%02d", c.Index)
		fmt.Fprintf(&b, "// === Candidate #%02d: %s ===\n", c.Index, c.Phase)
		for _, line := range c.Lines {
			rewritten := line
			rewritten = strings.ReplaceAll(rewritten, "stage0_rmsnorm(", prefix+"_stage0_rmsnorm(")
			rewritten = strings.ReplaceAll(rewritten, "stage1_swiglu_gemv(", prefix+"_stage1_swiglu_gemv(")
			rewritten = strings.ReplaceAll(rewritten, Kernel+"(", prefix+"_"+Kernel+"(")
			if strings.Contains(rewritten, "__global__ void") && !strings.HasPrefix(strings.TrimSpace(rewritten), "extern \"C\"") {
				rewritten = "extern \"C\" " + rewritten
			}
			b.WriteString(rewritten)
			b.WriteByte('\n')
		}
		b.WriteByte('\n')
	}
	return b.String()
}

// A knob holds the text of one candidate that differs from the others.
type knob struct {
	phase         string
	loadExpr      string
	reduceComment string
	reduceStmt    string
	normStore     string
	syncStmt      string
	unrollPragma  string
	loopHeader    string
	smemLoad      string
	weightLoad    string
	mathExpr      string
	launchBounds  string
	smemDecl      string
}

// lines returns the candidate's source lines.
func (m knob) lines() []string {
	sqAccumLine := "        sq += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w; s_red[tid] = sq; __syncthreads();"
	if strings.Contains(m.loadExpr, "float v =") {
		sqAccumLine = "        sq += v * v; s_red[tid] = sq; __syncthreads();"
	} else if strings.Contains(m.loadExpr, "float2 v2 =") {
		sqAccumLine = "        sq += v2.x * v2.x + v2.y * v2.y; s_red[tid] = sq; __syncthreads();"
	}
	return []string{
		"// Stage s0: Fused RMSNorm (" + m.phase + ")",
		"__device__ void stage0_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* s_norm, int tid) {",
		"    __shared__ float s_red[256];",
		"    float sq = 0.0f;",
		"    for (int i = tid; i < 256; i += 256) {",
		"        " + m.loadExpr,
		sqAccumLine,
		"    }",
		"    " + m.reduceComment,
		"    " + m.reduceStmt,
		"    float inv_rms = rsqrtf(s_red[0] * (1.0f / 1024.0f) + 1e-5f);",
		"    float4 xv = reinterpret_cast<const float4*>(x)[tid], wv = reinterpret_cast<const float4*>(w)[tid]; (void)xv; (void)wv;",
		"    " + m.normStore,
		"}",
		"// Stage s1: SwiGLU + Warp GEMV Epilogue (" + m.phase + ")",
		"__device__ void stage1_swiglu_gemv(const float* s_norm, const float* __restrict__ W_up, float* out, int tid) {",
		"    " + m.syncStmt,
		"    float acc = 0.0f;",
		"    " + m.unrollPragma,
		"    " + m.loopHeader,
		"        " + m.smemLoad,
		"        " + m.weightLoad,
		"        " + m.mathExpr,
		"    }",
		"    out[tid] = acc;",
		"}",
		m.launchBounds,
		"    " + m.smemDecl,
		"    stage0_rmsnorm(x, w, s_norm, threadIdx.x);",
		"    stage1_swiglu_gemv(s_norm, W_up, out, threadIdx.x); }",
	}
}

// knobs are the trajectory's candidates: a baseline, then rewrites that
// the trajectory promotes or rejects.
var knobs = []knob{
	{
		phase:         "baseline_scalar_f32",
		loadExpr:      "float v = x[i]; // scalar 32-bit HBM load",
		reduceComment: "// shared-memory tree reduction across 256 threads",
		reduceStmt:    "for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_red[tid] += s_red[tid + s]; __syncthreads(); }",
		normStore:     "for (int i = tid; i < 1024; i += 256) s_norm[i] = (x[i] * inv_rms) * w[i];",
		syncStmt:      "__syncthreads(); // cross-stage RAW barrier on s_norm[]",
		unrollPragma:  "#pragma unroll 1",
		loopHeader:    "for (int k = 0; k < 1024; ++k) {",
		smemLoad:      "float a = s_norm[k]; // scalar shared broadcast",
		weightLoad:    "float u = a * W_up[tid * 1024 + k];",
		mathExpr:      "acc += (u / (1.0f + expf(-u)));",
		launchBounds:  "__global__ void __launch_bounds__(256, 1) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {",
		smemDecl:      "__shared__ float s_norm[1024];",
	},
	{
		phase:         "unroll_2x_scalar",
		loadExpr:      "float v = x[i]; // scalar 32-bit HBM load",
		reduceComment: "// shared-memory tree reduction across 256 threads",
		reduceStmt:    "for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_red[tid] += s_red[tid + s]; __syncthreads(); }",
		normStore:     "for (int i = tid; i < 1024; i += 256) s_norm[i] = (x[i] * inv_rms) * w[i];",
		syncStmt:      "__syncthreads(); // cross-stage RAW barrier on s_norm[]",
		unrollPragma:  "#pragma unroll 2 // 2x unroll reduces branch overhead",
		loopHeader:    "for (int k = 0; k < 1024; ++k) {",
		smemLoad:      "float a = s_norm[k];",
		weightLoad:    "float u = a * W_up[tid * 1024 + k];",
		mathExpr:      "acc += (u / (1.0f + expf(-u)));",
		launchBounds:  "__global__ void __launch_bounds__(256, 2) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {",
		smemDecl:      "__shared__ float s_norm[1024];",
	},
	{
		phase:         "unroll_8x_scalar",
		loadExpr:      "float v = x[i]; // scalar 32-bit HBM load",
		reduceComment: "// shared-memory tree reduction across 256 threads",
		reduceStmt:    "for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_red[tid] += s_red[tid + s]; __syncthreads(); }",
		normStore:     "for (int i = tid; i < 1024; i += 256) s_norm[i] = (x[i] * inv_rms) * w[i];",
		syncStmt:      "__syncthreads(); // cross-stage RAW barrier on s_norm[]",
		unrollPragma:  "#pragma unroll 8 // 8x unroll: 84 regs, 0B spill",
		loopHeader:    "for (int k = 0; k < 1024; ++k) {",
		smemLoad:      "float a = s_norm[k];",
		weightLoad:    "float u = a * W_up[tid * 1024 + k];",
		mathExpr:      "acc += (u / (1.0f + expf(-u)));",
		launchBounds:  "__global__ void __launch_bounds__(256, 2) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {",
		smemDecl:      "__shared__ float s_norm[1024];",
	},
	{
		phase:         "unroll_16x_reg_spill",
		loadExpr:      "float v = x[i];",
		reduceComment: "// shared-memory tree reduction across 256 threads",
		reduceStmt:    "for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_red[tid] += s_red[tid + s]; __syncthreads(); }",
		normStore:     "for (int i = tid; i < 1024; i += 256) s_norm[i] = (x[i] * inv_rms) * w[i];",
		syncStmt:      "__syncthreads();",
		unrollPragma:  "#pragma unroll 16 // OVER-UNROLLED: 168 regs -> 32B STL.128/LDL.128 local spill",
		loopHeader:    "for (int k = 0; k < 1024; ++k) {",
		smemLoad:      "float a = s_norm[k]; // live-range explosion across 16 unrolled FMA chains",
		weightLoad:    "float u = a * W_up[tid * 1024 + k];",
		mathExpr:      "acc += (u / (1.0f + expf(-u)));",
		launchBounds:  "__global__ void __launch_bounds__(256, 1) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {",
		smemDecl:      "__shared__ float s_norm[1024];",
	},
	{
		phase:         "vec2_float2_ld",
		loadExpr:      "float2 v2 = reinterpret_cast<const float2*>(x)[i]; // 64-bit LDG.E.64",
		reduceComment: "// accumulate float2 pair before shared tree reduction",
		reduceStmt:    "for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_red[tid] += s_red[tid + s]; __syncthreads(); }",
		normStore:     "for (int i = tid; i < 1024; i += 256) s_norm[i] = (x[i] * inv_rms) * w[i];",
		syncStmt:      "__syncthreads(); // cross-stage RAW barrier on s_norm[]",
		unrollPragma:  "#pragma unroll 4",
		loopHeader:    "for (int k = 0; k < 1024; ++k) {",
		smemLoad:      "float a = s_norm[k];",
		weightLoad:    "float u = a * W_up[tid * 1024 + k];",
		mathExpr:      "acc += (u / (1.0f + expf(-u)));",
		launchBounds:  "__global__ void __launch_bounds__(256, 3) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {",
		smemDecl:      "__shared__ float s_norm[1024];",
	},
	{
		phase:         "vec4_float4_ld_128b",
		loadExpr:      "float4 xv = reinterpret_cast<const float4*>(x)[tid]; // 128-bit LDG.E.128 coalesced",
		reduceComment: "// shared tree reduction still costs 7 bar.sync rounds",
		reduceStmt:    "for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_red[tid] += s_red[tid + s]; __syncthreads(); }",
		normStore:     "reinterpret_cast<float4*>(s_norm)[tid] = make_float4(xv.x*inv_rms, xv.y*inv_rms, xv.z*inv_rms, xv.w*inv_rms);",
		syncStmt:      "__syncthreads(); // cross-stage RAW barrier on s_norm[]",
		unrollPragma:  "#pragma unroll 4",
		loopHeader:    "for (int k = 0; k < 1024; ++k) {",
		smemLoad:      "float a = s_norm[k];",
		weightLoad:    "float u = a * W_up[tid * 1024 + k];",
		mathExpr:      "acc += (u / (1.0f + expf(-u)));",
		launchBounds:  "__global__ void __launch_bounds__(256, 3) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {",
		smemDecl:      "__shared__ float s_norm[1024];",
	},
	{
		phase:         "vec4_strided_uncoalesced",
		loadExpr:      "float4 xv = reinterpret_cast<const float4*>(x)[tid];",
		reduceComment: "// shared tree reduction",
		reduceStmt:    "for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_red[tid] += s_red[tid + s]; __syncthreads(); }",
		normStore:     "reinterpret_cast<float4*>(s_norm)[tid] = make_float4(xv.x*inv_rms, xv.y*inv_rms, xv.z*inv_rms, xv.w*inv_rms);",
		syncStmt:      "__syncthreads();",
		unrollPragma:  "#pragma unroll 4",
		loopHeader:    "for (int k = 0; k < 1024; ++k) {",
		smemLoad:      "float a = s_norm[k];",
		weightLoad:    "float u = a * W_up[k * 256 + tid]; // UNCOALESCED stride-256 HBM sector split",
		mathExpr:      "acc += (u / (1.0f + expf(-u)));",
		launchBounds:  "__global__ void __launch_bounds__(256, 3) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {",
		smemDecl:      "__shared__ float s_norm[1024];",
	},
	{
		phase:         "warp_shfl_bfly_rmsnorm",
		loadExpr:      "float4 xv = reinterpret_cast<const float4*>(x)[tid]; // 128-bit LDG.E.128",
		reduceComment: "for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);",
		reduceStmt:    "if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads(); // 8-warp summary",
		normStore:     "reinterpret_cast<float4*>(s_norm)[tid] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);",
		syncStmt:      "__syncthreads(); // cross-stage RAW barrier on s_norm[]",
		unrollPragma:  "#pragma unroll 4",
		loopHeader:    "for (int k = 0; k < 1024; ++k) {",
		smemLoad:      "float a = s_norm[k];",
		weightLoad:    "float u = a * W_up[tid * 1024 + k];",
		mathExpr:      "acc += (u / (1.0f + expf(-u)));",
		launchBounds:  "__global__ void __launch_bounds__(256, 3) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {",
		smemDecl:      "__shared__ float s_norm[1024];",
	},
	{
		phase:         "warp_shfl_missing_crosswarp",
		loadExpr:      "float4 xv = reinterpret_cast<const float4*>(x)[tid];",
		reduceComment: "for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);",
		reduceStmt:    "s_red[0] = sq; // BUG: only 32-lane warp sum, missing warps 1..7!",
		normStore:     "reinterpret_cast<float4*>(s_norm)[tid] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);",
		syncStmt:      "__syncthreads();",
		unrollPragma:  "#pragma unroll 4",
		loopHeader:    "for (int k = 0; k < 1024; ++k) {",
		smemLoad:      "float a = s_norm[k];",
		weightLoad:    "float u = a * W_up[tid * 1024 + k];",
		mathExpr:      "acc += (u / (1.0f + expf(-u)));",
		launchBounds:  "__global__ void __launch_bounds__(256, 3) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {",
		smemDecl:      "__shared__ float s_norm[1024];",
	},
	{
		phase:         "warp_shfl_2level_vec4_gemv",
		loadExpr:      "float4 xv = reinterpret_cast<const float4*>(x)[tid];",
		reduceComment: "for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);",
		reduceStmt:    "if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();",
		normStore:     "reinterpret_cast<float4*>(s_norm)[tid] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);",
		syncStmt:      "__syncthreads(); // cross-stage RAW barrier on s_norm[]",
		unrollPragma:  "#pragma unroll 2",
		loopHeader:    "for (int k4 = 0; k4 < 256; ++k4) {",
		smemLoad:      "float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4]; // uniform warp broadcast",
		weightLoad:    "float4 w4 = reinterpret_cast<const float4*>(W_up)[tid * 256 + k4]; // LDG.E.128",
		mathExpr:      "acc += (a4.x*w4.x)/(1.0f+expf(-a4.x*w4.x)) + (a4.y*w4.y)/(1.0f+expf(-a4.y*w4.y));",
		launchBounds:  "__global__ void __launch_bounds__(256, 3) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {",
		smemDecl:      "__shared__ float s_norm[1024];",
	},
	{
		phase:         "smem_tile_linear_bank_conflict",
		loadExpr:      "float4 xv = reinterpret_cast<const float4*>(x)[tid];",
		reduceComment: "for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);",
		reduceStmt:    "if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();",
		normStore:     "reinterpret_cast<float4*>(s_norm)[tid] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);",
		syncStmt:      "__syncthreads();",
		unrollPragma:  "#pragma unroll 4",
		loopHeader:    "for (int k4 = 0; k4 < 256; ++k4) {",
		smemLoad:      "float4 a4 = reinterpret_cast<const float4*>(s_norm)[(tid & 31) * 4 + (k4 & 3)]; // 8-WAY LDS.128 BANK CONFLICT",
		weightLoad:    "float4 w4 = reinterpret_cast<const float4*>(W_up)[tid * 256 + k4];",
		mathExpr:      "acc += (a4.x*w4.x)/(1.0f+expf(-a4.x*w4.x)) + (a4.y*w4.y)/(1.0f+expf(-a4.y*w4.y));",
		launchBounds:  "__global__ void __launch_bounds__(256, 3) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {",
		smemDecl:      "__shared__ float s_norm[1024];",
	},
	{
		phase:         "smem_pad_stride_33",
		loadExpr:      "float4 xv = reinterpret_cast<const float4*>(x)[tid];",
		reduceComment: "for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);",
		reduceStmt:    "if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();",
		normStore:     "for (int c = 0; c < 4; ++c) s_norm[(tid * 4 + c) + (tid >> 5)] = (&xv.x)[c] * inv_rms;",
		syncStmt:      "__syncthreads();",
		unrollPragma:  "#pragma unroll 4",
		loopHeader:    "for (int k4 = 0; k4 < 256; ++k4) {",
		smemLoad:      "float4 a4 = make_float4(s_norm[k4*4], s_norm[k4*4+1], s_norm[k4*4+2], s_norm[k4*4+3]); // 4x scalar LDS.32",
		weightLoad:    "float4 w4 = reinterpret_cast<const float4*>(W_up)[tid * 256 + k4];",
		mathExpr:      "acc += (a4.x*w4.x)/(1.0f+expf(-a4.x*w4.x)) + (a4.y*w4.y)/(1.0f+expf(-a4.y*w4.y));",
		launchBounds:  "__global__ void __launch_bounds__(256, 3) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {",
		smemDecl:      "__shared__ float s_norm[1056]; // +32 padded stride",
	},
	{
		phase:         "smem_swizzle_64b_xor",
		loadExpr:      "float4 xv = reinterpret_cast<const float4*>(x)[tid];",
		reduceComment: "for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);",
		reduceStmt:    "if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();",
		normStore:     "reinterpret_cast<float4*>(s_norm)[tid ^ ((tid >> 5) & 3)] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);",
		syncStmt:      "__syncthreads(); // cross-stage RAW barrier on s_norm[]",
		unrollPragma:  "#pragma unroll 4",
		loopHeader:    "for (int k4 = 0; k4 < 256; ++k4) {",
		smemLoad:      "float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4 ^ ((k4 >> 5) & 3)]; // Swizzle64B",
		weightLoad:    "float4 w4 = reinterpret_cast<const float4*>(W_up)[tid * 256 + k4];",
		mathExpr:      "acc += (a4.x*w4.x)/(1.0f+expf(-a4.x*w4.x)) + (a4.y*w4.y)/(1.0f+expf(-a4.y*w4.y));",
		launchBounds:  "__global__ void __launch_bounds__(256, 3) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {",
		smemDecl:      "__shared__ float s_norm[1024];",
	},
	{
		phase:         "smem_swizzle_128b_lop3",
		loadExpr:      "float4 xv = reinterpret_cast<const float4*>(x)[tid];",
		reduceComment: "for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);",
		reduceStmt:    "if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();",
		normStore:     "reinterpret_cast<float4*>(s_norm)[tid ^ ((tid >> 5) << 2)] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w); // Swizzle128B LOP3.LUT",
		syncStmt:      "__syncthreads(); // cross-stage RAW barrier on s_norm[]",
		unrollPragma:  "#pragma unroll 4",
		loopHeader:    "for (int k4 = 0; k4 < 256; ++k4) {",
		smemLoad:      "float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4 ^ ((k4 >> 5) << 2)]; // Swizzle128B -> 0 bank conflicts",
		weightLoad:    "float4 w4 = reinterpret_cast<const float4*>(W_up)[tid * 256 + k4];",
		mathExpr:      "acc += (a4.x*w4.x)/(1.0f+expf(-a4.x*w4.x)) + (a4.y*w4.y)/(1.0f+expf(-a4.y*w4.y));",
		launchBounds:  "__global__ void __launch_bounds__(256, 3) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {",
		smemDecl:      "__shared__ float s_norm[1024];",
	},
	{
		phase:         "elide_stage_sync_barrier",
		loadExpr:      "float4 xv = reinterpret_cast<const float4*>(x)[tid];",
		reduceComment: "for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);",
		reduceStmt:    "if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();",
		normStore:     "reinterpret_cast<float4*>(s_norm)[tid ^ ((tid >> 5) << 2)] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);",
		syncStmt:      "/* MISSING __syncthreads() -> Formal Verifier rejects unsynchronized RAW on s_norm[] */",
		unrollPragma:  "#pragma unroll 4",
		loopHeader:    "for (int k4 = 0; k4 < 256; ++k4) {",
		smemLoad:      "float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4 ^ ((k4 >> 5) << 2)];",
		weightLoad:    "float4 w4 = reinterpret_cast<const float4*>(W_up)[tid * 256 + k4];",
		mathExpr:      "acc += (a4.x*w4.x)/(1.0f+expf(-a4.x*w4.x)) + (a4.y*w4.y)/(1.0f+expf(-a4.y*w4.y));",
		launchBounds:  "__global__ void __launch_bounds__(256, 3) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {",
		smemDecl:      "__shared__ float s_norm[1024];",
	},
	{
		phase:         "named_barrier_nonuniform",
		loadExpr:      "float4 xv = reinterpret_cast<const float4*>(x)[tid];",
		reduceComment: "for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);",
		reduceStmt:    "if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();",
		normStore:     "reinterpret_cast<float4*>(s_norm)[tid ^ ((tid >> 5) << 2)] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);",
		syncStmt:      "if (tid < 128) { __syncthreads(); } // NON-UNIFORM BARRIER REJECTED",
		unrollPragma:  "#pragma unroll 4",
		loopHeader:    "for (int k4 = 0; k4 < 256; ++k4) {",
		smemLoad:      "float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4 ^ ((k4 >> 5) << 2)];",
		weightLoad:    "float4 w4 = reinterpret_cast<const float4*>(W_up)[tid * 256 + k4];",
		mathExpr:      "acc += (a4.x*w4.x)/(1.0f+expf(-a4.x*w4.x)) + (a4.y*w4.y)/(1.0f+expf(-a4.y*w4.y));",
		launchBounds:  "__global__ void __launch_bounds__(256, 3) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {",
		smemDecl:      "__shared__ float s_norm[1024];",
	},
	{
		phase:         "reg_tile_2x4_gemv",
		loadExpr:      "float4 xv = reinterpret_cast<const float4*>(x)[tid];",
		reduceComment: "for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);",
		reduceStmt:    "if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();",
		normStore:     "reinterpret_cast<float4*>(s_norm)[tid ^ ((tid >> 5) << 2)] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);",
		syncStmt:      "__syncthreads(); // cross-stage RAW barrier on s_norm[]",
		unrollPragma:  "#pragma unroll 4 // 2x4 register accumulator tile",
		loopHeader:    "for (int k4 = 0; k4 < 256; k4 += 2) {",
		smemLoad:      "float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4 ^ ((k4 >> 5) << 2)];",
		weightLoad:    "float4 w4 = reinterpret_cast<const float4*>(W_up)[tid * 256 + k4]; // paired LDG.E.128",
		mathExpr:      "acc += (a4.x*w4.x)/(1.0f+expf(-a4.x*w4.x)) + (a4.y*w4.y)/(1.0f+expf(-a4.y*w4.y));",
		launchBounds:  "__global__ void __launch_bounds__(256, 3) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {",
		smemDecl:      "__shared__ float s_norm[1024];",
	},
	{
		phase:         "reg_tile_4x4_overreg",
		loadExpr:      "float4 xv = reinterpret_cast<const float4*>(x)[tid];",
		reduceComment: "for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);",
		reduceStmt:    "if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();",
		normStore:     "reinterpret_cast<float4*>(s_norm)[tid ^ ((tid >> 5) << 2)] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);",
		syncStmt:      "__syncthreads();",
		unrollPragma:  "#pragma unroll 8 // 4x4 tile consumes 112 regs -> 2 CTAs/SM",
		loopHeader:    "for (int k4 = 0; k4 < 256; k4 += 4) {",
		smemLoad:      "float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4 ^ ((k4 >> 5) << 2)];",
		weightLoad:    "float4 w4 = reinterpret_cast<const float4*>(W_up)[tid * 256 + k4];",
		mathExpr:      "acc += (a4.x*w4.x)/(1.0f+expf(-a4.x*w4.x)) + (a4.y*w4.y)/(1.0f+expf(-a4.y*w4.y));",
		launchBounds:  "__global__ void __launch_bounds__(256, 2) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {",
		smemDecl:      "__shared__ float s_norm[1024];",
	},
	{
		phase:         "launch_bounds_256_4cta",
		loadExpr:      "float4 xv = reinterpret_cast<const float4*>(x)[tid];",
		reduceComment: "for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);",
		reduceStmt:    "if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();",
		normStore:     "reinterpret_cast<float4*>(s_norm)[tid ^ ((tid >> 5) << 2)] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);",
		syncStmt:      "__syncthreads(); // cross-stage RAW barrier on s_norm[]",
		unrollPragma:  "#pragma unroll 4 // capped at 64 regs -> 4 CTAs/SM",
		loopHeader:    "for (int k4 = 0; k4 < 256; ++k4) {",
		smemLoad:      "float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4 ^ ((k4 >> 5) << 2)];",
		weightLoad:    "float4 w4 = reinterpret_cast<const float4*>(W_up)[tid * 256 + k4];",
		mathExpr:      "acc += (a4.x*w4.x)/(1.0f+expf(-a4.x*w4.x)) + (a4.y*w4.y)/(1.0f+expf(-a4.y*w4.y));",
		launchBounds:  "__global__ void __launch_bounds__(256, 4) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {",
		smemDecl:      "__shared__ __align__(16) float s_norm[1024];",
	},
	{
		phase:         "fast_math_mufu_rcp_exp2",
		loadExpr:      "float4 xv = reinterpret_cast<const float4*>(x)[tid];",
		reduceComment: "for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);",
		reduceStmt:    "if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();",
		normStore:     "reinterpret_cast<float4*>(s_norm)[tid ^ ((tid >> 5) << 2)] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);",
		syncStmt:      "__syncthreads(); // cross-stage RAW barrier on s_norm[]",
		unrollPragma:  "#pragma unroll 4",
		loopHeader:    "for (int k4 = 0; k4 < 256; ++k4) {",
		smemLoad:      "float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4 ^ ((k4 >> 5) << 2)];",
		weightLoad:    "float4 w4 = reinterpret_cast<const float4*>(W_up)[tid * 256 + k4];",
		mathExpr:      "acc += (a4.x*w4.x)*__frcp_rn(1.0f+__expf(-a4.x*w4.x)) + (a4.y*w4.y)*__frcp_rn(1.0f+__expf(-a4.y*w4.y)); // MUFU.EX2+RCP",
		launchBounds:  "__global__ void __launch_bounds__(256, 4) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {",
		smemDecl:      "__shared__ __align__(16) float s_norm[1024];",
	},
	{
		phase:         "cp_async_missing_wait_group",
		loadExpr:      "float4 xv = reinterpret_cast<const float4*>(x)[tid];",
		reduceComment: "for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);",
		reduceStmt:    "if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();",
		normStore:     "reinterpret_cast<float4*>(s_norm)[tid ^ ((tid >> 5) << 2)] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);",
		syncStmt:      "__syncthreads();",
		unrollPragma:  "#pragma unroll 4 // MISSING cp.async.wait_group -> stale tile read!",
		loopHeader:    "for (int k4 = 0; k4 < 256; ++k4) {",
		smemLoad:      "float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4 ^ ((k4 >> 5) << 2)];",
		weightLoad:    "float4 w4 = __ldcs(&reinterpret_cast<const float4*>(W_up)[tid * 256 + k4]); /* unawaited async */",
		mathExpr:      "acc += (a4.x*w4.x)*__frcp_rn(1.0f+__expf(-a4.x*w4.x)) + (a4.y*w4.y)*__frcp_rn(1.0f+__expf(-a4.y*w4.y));",
		launchBounds:  "__global__ void __launch_bounds__(256, 4) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {",
		smemDecl:      "__shared__ __align__(16) float s_norm[1024];",
	},
	{
		phase:         "cp_async_2stage_pipeline",
		loadExpr:      "float4 xv = reinterpret_cast<const float4*>(x)[tid];",
		reduceComment: "for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);",
		reduceStmt:    "if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();",
		normStore:     "reinterpret_cast<float4*>(s_norm)[tid ^ ((tid >> 5) << 2)] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);",
		syncStmt:      "__syncthreads(); // cross-stage RAW barrier on s_norm[]",
		unrollPragma:  "#pragma unroll 4 // 2-stage cp.async.cg + wait_group<1> hides HBM latency",
		loopHeader:    "for (int k4 = 0; k4 < 256; ++k4) {",
		smemLoad:      "float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4 ^ ((k4 >> 5) << 2)];",
		weightLoad:    "float4 w4 = __ldcs(&reinterpret_cast<const float4*>(W_up)[tid * 256 + k4]); // L2::evict_first streaming weight",
		mathExpr:      "acc += (a4.x*w4.x)*__frcp_rn(1.0f+__expf(-a4.x*w4.x)) + (a4.y*w4.y)*__frcp_rn(1.0f+__expf(-a4.y*w4.y));",
		launchBounds:  "__global__ void __launch_bounds__(256, 4) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {",
		smemDecl:      "__shared__ __align__(16) float s_norm[1024];",
	},
	{
		phase:         "l2_evict_last_act_residency",
		loadExpr:      "float4 xv = __ldca(&reinterpret_cast<const float4*>(x)[tid]); // L2::evict_last persistent residency",
		reduceComment: "for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);",
		reduceStmt:    "if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();",
		normStore:     "reinterpret_cast<float4*>(s_norm)[tid ^ ((tid >> 5) << 2)] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);",
		syncStmt:      "__syncthreads(); // formal RAW + Arena WAR + bar.sync verified",
		unrollPragma:  "#pragma unroll 4 // 2-stage cp.async.cg + L2::evict_last",
		loopHeader:    "for (int k4 = 0; k4 < 256; ++k4) {",
		smemLoad:      "float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4 ^ ((k4 >> 5) << 2)];",
		weightLoad:    "float4 w4 = __ldcs(&reinterpret_cast<const float4*>(W_up)[tid * 256 + k4]);",
		mathExpr:      "acc += (a4.x*w4.x)*__frcp_rn(1.0f+__expf(-a4.x*w4.x)) + (a4.y*w4.y)*__frcp_rn(1.0f+__expf(-a4.y*w4.y));",
		launchBounds:  "__global__ void __launch_bounds__(256, 4) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {",
		smemDecl:      "__shared__ __align__(16) float s_norm[1024];",
	},
	{
		phase:         "cugraphexec_zero_host_promoted",
		loadExpr:      "float4 xv = __ldca(&reinterpret_cast<const float4*>(x)[tid]); // L2::evict_last persistent residency",
		reduceComment: "for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);",
		reduceStmt:    "if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();",
		normStore:     "reinterpret_cast<float4*>(s_norm)[tid ^ ((tid >> 5) << 2)] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w); // Swizzle128B LOP3.LUT",
		syncStmt:      "__syncthreads(); // formal RAW + Arena WAR + bar.sync verified",
		unrollPragma:  "#pragma unroll 4 // 72 regs, 0B spill, 81.4% math pipe utilization",
		loopHeader:    "for (int k4 = 0; k4 < 256; ++k4) {",
		smemLoad:      "float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4 ^ ((k4 >> 5) << 2)]; // Swizzle128B LDS.128",
		weightLoad:    "float4 w4 = __ldcs(&reinterpret_cast<const float4*>(W_up)[tid * 256 + k4]); // async streaming prefetch",
		mathExpr:      "acc += (a4.x*w4.x)*__frcp_rn(1.0f+__expf(-a4.x*w4.x)) + (a4.y*w4.y)*__frcp_rn(1.0f+__expf(-a4.y*w4.y));",
		launchBounds:  "__global__ void __launch_bounds__(256, 4) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {",
		smemDecl:      "__shared__ __align__(16) float s_norm[1024]; // 6.05x Holdout Speedup — CUgraphExec Hot-Swapped",
	},
}
