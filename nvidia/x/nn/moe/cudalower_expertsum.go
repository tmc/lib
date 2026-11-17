package moe

import (
	"fmt"
	"strings"
)

// CUDALowerExpertSumOpts configures [CUDALowerExpertSumOpts.CUDA].
type CUDALowerExpertSumOpts struct {
	Name        string
	Width, K    int
	Y, Out, Acc CUDALowerDType
	Eps         float32
	PreNormed   bool
	Params      []string
}

// CUDA returns the kernel source (without [Prelude]):
//
//	__global__ void Name(int tokens, y, ss, slots, weights, out)
func (s CUDALowerExpertSumOpts) CUDA() (string, error) {
	var b strings.Builder
	fmt.Fprintf(&b, "// %s: post-expert norm and top-%d weighted sum over %d columns.\n", s.Name, s.K, s.Width)
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(256) %s(\n    %s) {\n", s.Name, strings.Join(s.Params, ",\n    "))
	fmt.Fprintf(&b, "    constexpr int W = %d, K = %d, G = W / 32;\n    constexpr float EPS = %s;\n", s.Width, s.K, clFloatLiteral(s.Eps))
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
	if s.Acc == clBF16 {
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
