package moe

import (
	"fmt"
	"strings"
)

// CUDALowerAlignOpts configures [CUDALowerAlignOpts.CUDA].
type CUDALowerAlignOpts struct {
	Name              string
	K, Experts, Local int
	Warps             int
	Params            []string
}

// CUDA returns the kernel source (without [Prelude]), launched as one
// block of 32·Warps threads:
//
//	__global__ void Name(int tokens, ids, local_start, offsets, rows, slots)
func (a CUDALowerAlignOpts) CUDA() (string, error) {
	var b strings.Builder
	fmt.Fprintf(&b, "// %s: sort top-%d routes by local expert (%d of %d).\n", a.Name, a.K, a.Local, a.Experts)
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(%d) %s(\n    %s) {\n", 32*a.Warps, a.Name, strings.Join(a.Params, ",\n    "))
	fmt.Fprintf(&b, "    constexpr int K = %d, E = %d, LOCAL = %d, WARPS = %d, THREADS = 32 * WARPS;\n", a.K, a.Experts, a.Local, a.Warps)
	b.WriteString(`    __shared__ int wc[WARPS][32];
    __shared__ int total[32], start[33];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, routes = tokens * K, ls = local_start[0];
    if (tid < 32) total[tid] = 0;
    auto expert = [&](int i) {
        if (ids[i] < 0) return -1;
        const int e = ((ids[i] - ls) % E + E) % E;
        return e < LOCAL ? e : -1;
    };
    // Pass 1: each route's rank within its expert, in route order.
    for (int base = 0; base < routes; base += THREADS) {
        const int i = base + tid, e = i < routes ? expert(i) : -1;
        unsigned mine = 0;
        int count = 0;
#pragma unroll 4
        for (int x = 0; x < LOCAL; ++x) {
            const unsigned m = __ballot_sync(0xffffffffu, e == x);
            if (lane == x) count = __popc(m);
            if (e == x) mine = m;
        }
        wc[warp][lane] = count;
        __syncthreads();
        if (tid < LOCAL) {
            int run = total[tid];
            for (int w = 0; w < WARPS; ++w) { const int c = wc[w][tid]; wc[w][tid] = run; run += c; }
            total[tid] = run;
        }
        __syncthreads();
        if (i < routes) slots[i] = e >= 0 ? wc[warp][e] + __popc(mine & ((1u << lane) - 1u)) : -1;
        __syncthreads();
    }
    if (tid == 0) {
        start[0] = 0;
        for (int e = 0; e < LOCAL; ++e) start[e + 1] = start[e] + total[e];
    }
    __syncthreads();
    if (tid <= LOCAL) offsets[tid] = start[tid];
    // Pass 2: absolute rows; each thread revisits the routes it ranked.
    for (int i = tid; i < routes; i += THREADS) {
        const int e = expert(i);
        if (e < 0) continue;
        const int j = start[e] + slots[i];
        slots[i] = j;
        rows[j] = i / K;
    }
}
`)
	return b.String(), nil
}
