package diag

import (
	"fmt"
	"math"
	"strings"
)

// EmitQualifyABFTCUDA returns CUDA C++ source for the ABFT checksum GEMM probe
// kernel and fault-ring writer using device tolerance tau.
func EmitQualifyABFTCUDA(tau float32) string {
	return strings.ReplaceAll(abftCUDASrc, "$TAU", fmt.Sprintf("__uint_as_float(%#xu)", math.Float32bits(tau)))
}

const abftCUDASrc = `
#include <cstdint>

__device__ void qs_report_fault(uint32_t* ring, uint32_t kind_flags_rank, uint32_t peer_layer,
                                uint32_t tile_m, uint32_t tile_n, uint32_t row_col, float diff, uint64_t elapsed) {
    uint32_t slot = atomicAdd(&ring[0], 1u);
    if (slot >= ring[1]) return;
    uint32_t* rec = ring + 8 + slot * 8;
    rec[0] = kind_flags_rank; rec[1] = peer_layer; rec[2] = tile_m; rec[3] = tile_n;
    rec[4] = row_col; rec[5] = __float_as_uint(diff);
    rec[6] = (uint32_t)elapsed; rec[7] = (uint32_t)(elapsed >> 32);
}

__global__ void qs_abft_gemm(const float* a, const float* b, float* d, uint32_t* ring,
                             int m, int n, int k, int inj_row, int inj_col, uint32_t xor_mask, uint32_t tile_m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    for (int j = 0; j < n; ++j) {
        float acc = 0.0f;
        for (int kk = 0; kk < k; ++kk) acc = __fadd_rn(acc, __fmul_rn(a[i * k + kk], b[kk * n + j]));
        if (i == inj_row && j == inj_col) acc = __uint_as_float(__float_as_uint(acc) ^ xor_mask);
        d[i * n + j] = acc;
    }
    float ref = 0.0f;
    for (int kk = 0; kk < k; ++kk) {
        float bs = 0.0f;
        for (int j = 0; j < n; ++j) bs = __fadd_rn(bs, b[kk * n + j]);
        ref = __fadd_rn(ref, __fmul_rn(a[i * k + kk], bs));
    }
    float sum = 0.0f, abs_sum = 0.0f;
    for (int j = 0; j < n; ++j) {
        sum = __fadd_rn(sum, d[i * n + j]);
        abs_sum = __fadd_rn(abs_sum, fabsf(d[i * n + j]));
    }
    uint32_t kind = 0;
    if (!isfinite(sum)) kind = 2;
    else if (fabsf(__fsub_rn(sum, ref)) > __fmul_rn(abs_sum, $TAU)) kind = 1;
    if (kind) qs_report_fault(ring, kind, 0u, tile_m, 0u, ((uint32_t)i & 0xffffu) | 0xffff0000u, __fsub_rn(sum, ref), 0ull);
}
`
