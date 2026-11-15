package cudasample

import (
	"fmt"
	"math"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudakernel"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// ArgmaxBlockDim is the number of threads per block ArgmaxLogits is tuned
// for. Any multiple of 32 up to 1024 is correct.
const ArgmaxBlockDim = 256

// argmaxTile is the number of logits one ArgmaxLogits block reads per tile:
// two float4 loads for each of ArgmaxBlockDim threads.
const argmaxTile = ArgmaxBlockDim * 8

// ArgmaxBlocks returns the grid size for ArgmaxLogits over vocabSize logits:
// one block per tile of 2048 logits, and at least one block. Any grid size is
// correct; this one gives each thread two float4 loads.
func ArgmaxBlocks(vocabSize int) uint32 {
	return uint32(max(1, (vocabSize+argmaxTile-1)/argmaxTile))
}

// ArgmaxKernelTemplate is the CUDA C++ source of ArgmaxLogits, the greedy
// argmax over a float32 logit vector.
//
// Each block reduces tiles of 2048 logits, packs its best (value, index) into
// a 64-bit key whose unsigned order is the argmax order, and folds it into a
// module-scope key with atomicMax. The last block to finish, found by
// atomicInc on a module-scope counter, writes the token and resets the key;
// atomicInc wraps the counter back to zero. The scratch is zero at module
// load and after every launch, so the kernel is one graph node and needs no
// memset. Launches of one loaded module must not overlap in time.
const ArgmaxKernelTemplate = `
#define ARGMAX_TILE 2048

__device__ unsigned long long argmax_best;
__device__ unsigned int argmax_done;

// argmax_key orders (v, i) as the argmax does: larger v first, then lower i.
// -0 and +0 compare equal, so -0 is keyed as +0. The key of any value above
// -inf is nonzero, so zero means no candidate.
__device__ __forceinline__ unsigned long long argmax_key(float v, int i) {
    unsigned u = __float_as_uint(v == 0.0f ? 0.0f : v);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long)u << 32) | (0xffffffffu - (unsigned)i);
}

__device__ __forceinline__ void argmax_take(float v, int i, float* best, int* idx) {
    if (v > *best) {
        *best = v;
        *idx = i;
    }
}

// ArgmaxLogits writes to *out_token the index of the largest of
// logits[0:vocab_size], ignoring NaNs and breaking ties toward the lower
// index, or -1 if no logit exceeds -inf. Launch any grid of blocks whose size
// is a multiple of 32; cudasample.ArgmaxBlocks gives the tuned grid.
extern "C" __global__ void __launch_bounds__(1024) ArgmaxLogits(
    const float* __restrict__ logits,
    int* __restrict__ out_token,
    int vocab_size
) {
    __shared__ unsigned long long warp_key[32];
    __shared__ bool last;
    float best = -__int_as_float(0x7f800000);
    int idx = -1;
    int ntiles = (vocab_size + ARGMAX_TILE - 1) / ARGMAX_TILE;
    bool aligned = ((unsigned long long)logits & 15) == 0;
    // Each thread visits its indices in increasing order, so the strict >
    // in argmax_take keeps the lowest index among its equal maxima.
    for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
        int base = t * ARGMAX_TILE;
        for (int q = threadIdx.x; q < ARGMAX_TILE / 4; q += blockDim.x) {
            int j = base + 4 * q;
            if (j >= vocab_size) break;
            if (aligned && j + 3 < vocab_size) {
                float4 v = __ldg((const float4*)(logits + j));
                argmax_take(v.x, j, &best, &idx);
                argmax_take(v.y, j + 1, &best, &idx);
                argmax_take(v.z, j + 2, &best, &idx);
                argmax_take(v.w, j + 3, &best, &idx);
            } else {
                for (int e = 0; e < 4 && j + e < vocab_size; ++e)
                    argmax_take(__ldg(logits + j + e), j + e, &best, &idx);
            }
        }
    }
    unsigned long long key = idx < 0 ? 0ull : argmax_key(best, idx);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        unsigned long long other = __shfl_xor_sync(0xffffffffu, key, o);
        key = other > key ? other : key;
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    if (lane == 0) warp_key[warp] = key;
    __syncthreads();
    if (warp == 0) {
        key = lane < warps ? warp_key[lane] : 0ull;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            unsigned long long other = __shfl_xor_sync(0xffffffffu, key, o);
            key = other > key ? other : key;
        }
        if (lane == 0) {
            if (key != 0ull) atomicMax(&argmax_best, key);
            __threadfence();
            last = atomicInc(&argmax_done, gridDim.x - 1) == gridDim.x - 1;
        }
    }
    __syncthreads();
    if (!last || threadIdx.x != 0) return;
    __threadfence();
    unsigned long long k = atomicExch(&argmax_best, 0ull);
    *out_token = k == 0ull ? -1 : (int)(0xffffffffu - (unsigned)k);
}
`

// SampleArgmaxCPU returns the index of the maximum logit using the same rules
// as ArgmaxLogits. NaNs are ignored, ties favor the lowest index, and empty or
// all-NaN/all-negative-infinity input returns -1.
func SampleArgmaxCPU(logits []float32) int32 {
	maxIdx := -1
	maxVal := float32(math.Inf(-1))
	for i, v := range logits {
		if v > maxVal {
			maxVal = v
			maxIdx = i
		}
	}
	return int32(maxIdx)
}

// ArgmaxConfig selects the variant of ArgmaxLogits that [ArgmaxSource]
// generates. The zero value is the kernel in [ArgmaxKernelTemplate].
type ArgmaxConfig struct {
	// Fault adds an int* fault word after vocab_size, as described at
	// [cudakernel.Fault]. ArgmaxLogits sets [cudakernel.FaultNonFinite] in
	// it if any logit is NaN or ±Inf, and writes the same tokens as without
	// the word.
	Fault bool

	// FaultSite, if nonzero, refines Fault: the word is two ints, and the
	// kernel records the first fault in word[1] as FaultSite<<8|bit, as
	// described at [cudakernel.Fault] and decoded by
	// [cudakernel.FirstFault]. It needs Fault.
	FaultSite uint16

	// Rows, if nonzero, makes the kernel ArgmaxLogitsRows, which takes
	// up to Rows rows of vocab_size logits, row r at logits[r*vocab_size:],
	// and writes row r's token to out_token[r]. The grid's y dimension is
	// the number of rows; its x dimension is as for ArgmaxLogits, and
	// ArgmaxBlocks gives the tuned value. Each row has its own scratch in
	// the module, so the rows of a launch do not interact. A block whose
	// row is Rows or more writes nothing and, with Fault, sets
	// [cudakernel.FaultInvalidArgument]. Rows must be at most
	// [ArgmaxMaxRows].
	Rows int
}

// ArgmaxMaxRows is the largest [ArgmaxConfig] Rows: the maximum grid y
// dimension.
const ArgmaxMaxRows = 65535

// argmaxRowEdits turn ArgmaxKernelTemplate into ArgmaxLogitsRows, for
// ArgmaxConfig.Rows rows (the %d) with check (the %s) on a row out of range.
var argmaxRowEdits = []struct {
	old, new string
	n        int
}{
	{"__device__ unsigned long long argmax_best;\n__device__ unsigned int argmax_done;\n",
		"#define ARGMAX_ROWS %d\n__device__ unsigned long long argmax_best[ARGMAX_ROWS];\n__device__ unsigned int argmax_done[ARGMAX_ROWS];\n", 1},
	{"__launch_bounds__(1024) ArgmaxLogits(", "__launch_bounds__(1024) ArgmaxLogitsRows(", 1},
	{"    __shared__ unsigned long long warp_key[32];\n",
		"    const int row = blockIdx.y;\n    if (row >= ARGMAX_ROWS) {%s\n        return;\n    }\n    logits += (size_t)row * vocab_size;\n    out_token += row;\n    __shared__ unsigned long long warp_key[32];\n", 1},
	{"atomicMax(&argmax_best, key)", "atomicMax(&argmax_best[row], key)", 1},
	{"atomicInc(&argmax_done, gridDim.x - 1)", "atomicInc(&argmax_done[row], gridDim.x - 1)", 1},
	{"atomicExch(&argmax_best, 0ull)", "atomicExch(&argmax_best[row], 0ull)", 1},
}

// argmaxFaultEdits turn ArgmaxKernelTemplate into its Fault variant. Each
// old string appears in the template the given number of times.
var argmaxFaultEdits = []struct {
	old, new string
	n        int
}{
	{"__device__ __forceinline__ void argmax_take(float v, int i, float* best, int* idx) {\n",
		"__device__ __forceinline__ void argmax_take(float v, int i, float* best, int* idx, bool* bad) {\n    *bad |= !isfinite(v);\n", 1},
	{"&best, &idx);", "&best, &idx, &bad);", 5},
	{"    int vocab_size\n) {", "    int vocab_size,\n    int* __restrict__ fault\n) {", 1},
	{"    int idx = -1;\n", "    int idx = -1;\n    bool bad = false;\n", 1},
	{"    unsigned long long key = idx < 0", "    if (__any_sync(0xffffffffu, bad) && (threadIdx.x & 31) == 0)\n        cudakernel_fault(fault, CUDAKERNEL_FAULT_NON_FINITE);\n    unsigned long long key = idx < 0", 1},
}

// ArgmaxSource returns the CUDA C++ source of ArgmaxLogits, or of
// ArgmaxLogitsRows, for cfg.
func ArgmaxSource(cfg ArgmaxConfig) (string, error) {
	if cfg.Rows < 0 || cfg.Rows > ArgmaxMaxRows {
		return "", fmt.Errorf("cudasample: argmax rows %d outside 0..%d", cfg.Rows, ArgmaxMaxRows)
	}
	if cfg.FaultSite != 0 && !cfg.Fault {
		return "", fmt.Errorf("cudasample: argmax fault site %d without Fault", cfg.FaultSite)
	}
	src := ArgmaxKernelTemplate
	if cfg.Rows > 0 {
		check := ""
		if cfg.Fault {
			check = "\n        if (threadIdx.x == 0) cudakernel_fault(fault, CUDAKERNEL_FAULT_INVALID_ARGUMENT);"
		}
		for _, e := range argmaxRowEdits {
			n := e.new
			switch {
			case strings.Contains(n, "%d"):
				n = fmt.Sprintf(n, cfg.Rows)
			case strings.Contains(n, "%s"):
				n = fmt.Sprintf(n, check)
			}
			src = strings.Replace(src, e.old, n, e.n)
		}
	}
	if cfg.Fault {
		for _, e := range argmaxFaultEdits {
			src = strings.Replace(src, e.old, e.new, e.n)
		}
		if cfg.FaultSite != 0 {
			src = strings.ReplaceAll(src, "cudakernel_fault(fault, ", "cudakernel_fault_at(fault, ")
			src = strings.ReplaceAll(src, "CUDAKERNEL_FAULT_NON_FINITE);", "CUDAKERNEL_FAULT_NON_FINITE, ARGMAX_FAULT_SITE);")
			src = strings.ReplaceAll(src, "CUDAKERNEL_FAULT_INVALID_ARGUMENT);", "CUDAKERNEL_FAULT_INVALID_ARGUMENT, ARGMAX_FAULT_SITE);")
			src = fmt.Sprintf("\n#define ARGMAX_FAULT_SITE %d\n", cfg.FaultSite) + src
		}
		src = cudakernel.FaultSource + src
	}
	return src, nil
}

// Compile compiles the JIT argmax sampling module.
func Compile(major, minor int) (*nvrtcx.CompiledModule, error) {
	return CompileArgmax(ArgmaxConfig{}, major, minor)
}

// CompileArgmax compiles ArgmaxSource(cfg) for compute capability
// major.minor.
func CompileArgmax(cfg ArgmaxConfig, major, minor int) (*nvrtcx.CompiledModule, error) {
	opts := []nvrtcx.Option{
		nvrtcx.WithName("sample_argmax.cu"),
		nvrtcx.WithPhysicalArch(major, minor),
	}
	src, err := ArgmaxSource(cfg)
	if err != nil {
		return nil, err
	}
	mod, err := nvrtcx.Compile(src, opts...)
	if err != nil {
		return nil, fmt.Errorf("cudasample: compile: %w", err)
	}
	return mod, nil
}
