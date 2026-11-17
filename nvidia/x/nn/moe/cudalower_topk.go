package moe

import (
	"fmt"
	"strings"
)

// CUDALowerTopKOpts configures [CUDALowerTopKOpts.CUDA].
type CUDALowerTopKOpts struct {
	Name       string
	D, K       int
	X, Bias    CUDALowerDType
	Score, Key string
	ScoreCUDA  func(string) (string, error)
	KeyCUDA    func(string, string) (string, error)
	Normalize  bool
	Eps, Scale float32
	Params     []string
}

// CUDA returns the kernel source (without [Prelude]):
// __global__ void Name(int rows, x, [bias,] ids, weights).
func (k CUDALowerTopKOpts) CUDA() (string, error) {
	score, err := k.ScoreCUDA("xv[j]")
	if err != nil {
		return "", err
	}
	key, err := k.KeyCUDA("sc[j]", "bv[j]")
	if err != nil {
		return "", err
	}
	per := k.D / 32
	var b strings.Builder
	fmt.Fprintf(&b, "// %s: top-%d of %d per row by key %s of score %s.\n", k.Name, k.K, k.D, k.Key, k.Score)
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(256) %s(\n    %s) {\n", k.Name, strings.Join(k.Params, ",\n    "))
	fmt.Fprintf(&b, "    constexpr int D = %d, K = %d, PER = %d;\n", k.D, k.K, per)
	b.WriteString(`    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= rows) return;
    // Lane l holds columns l*PER .. l*PER+PER-1.
    float xv[PER], bv[PER], sc[PER], key[PER];
`)
	if per%2 == 0 {
		b.WriteString("    eg_load<PER>(x + (size_t)r * D + lane * PER, xv);\n")
	} else {
		fmt.Fprintf(&b, "    for (int j = 0; j < PER; ++j) xv[j] = %s;\n", clScalarLoad(k.X, "x[(size_t)r * D + lane * PER + j]"))
	}
	if k.Bias != 0 {
		if per%2 == 0 {
			b.WriteString("    eg_load<PER>(bias + lane * PER, bv);\n")
		} else {
			fmt.Fprintf(&b, "    for (int j = 0; j < PER; ++j) bv[j] = %s;\n", clScalarLoad(k.Bias, "bias[lane * PER + j]"))
		}
	} else {
		b.WriteString("#pragma unroll\n    for (int j = 0; j < PER; ++j) bv[j] = 0.0f;\n")
	}
	fmt.Fprintf(&b, "#pragma unroll\n    for (int j = 0; j < PER; ++j) {\n        sc[j] = %s;\n        key[j] = %s;\n    }\n", score, key)
	b.WriteString(`    int my_id = 0;
    float my_w = 0.0f, total = 0.0f;
    for (int s = 0; s < K; ++s) {
        // Lane-local best untaken key, ties to the lower column.
        float best = -__uint_as_float(0x7f800000u);
        int col = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < PER; ++j)
            if (key[j] > best) { best = key[j]; col = lane * PER + j; }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, m);
            const int oc = __shfl_xor_sync(0xffffffffu, col, m);
            if (ob > best || (ob == best && oc < col)) { best = ob; col = oc; }
        }
        const int owner = col / PER;
        float w = 0.0f;
#pragma unroll
        for (int j = 0; j < PER; ++j)
            if (lane == owner && lane * PER + j == col) { w = sc[j]; key[j] = -__uint_as_float(0x7f800000u); }
        w = __shfl_sync(0xffffffffu, w, owner & 31);
        // No key above -inf is left: the slot is empty.
        if (col == 0x7fffffff) { col = -1; w = 0.0f; }
        total += w;
        if (lane == s) { my_id = col; my_w = w; }
    }
`)
	if k.Normalize {
		fmt.Fprintf(&b, "    if (my_id >= 0) my_w = my_w / (total + %s) * %s;\n", clFloatLiteral(k.Eps), clFloatLiteral(k.Scale))
	}
	b.WriteString(`    if (lane < K) {
        ids[(size_t)r * K + lane] = my_id;
        weights[(size_t)r * K + lane] = my_w;
    }
}
`)
	return b.String(), nil
}
