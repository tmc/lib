package moe

import (
	"fmt"
	"strings"
)

// EmitEPKernelsCUDA returns the peer table struct and the layout, dispatch,
// and combine CUDA C++ kernels with their inline launchers for an expert-parallel plan.
func EmitEPKernelsCUDA(n string, R, S, K, L, E, C, H int) string {
	r := strings.NewReplacer(
		"NAME", n,
		"$R", fmt.Sprint(R), "$S", fmt.Sprint(S), "$K", fmt.Sprint(K), "$L", fmt.Sprint(L),
		"$E", fmt.Sprint(E), "$C", fmt.Sprint(C), "$H", fmt.Sprint(H),
	)
	return r.Replace(`
// NAME_peer is one rank's buffers as every rank sees them: the peer table
// NVLink symmetric memory provides across GPUs.
struct NAME_peer {
    const int32_t* send_off;   // [R+1] route offsets by destination rank
    const int32_t* send_route; // [S*K] route index at each send position
    const int32_t* ids;        // [S*K] routed global expert ids
    const uint16_t* x;         // [S, H] the rank's token rows
    const float* y;            // [C, H] expert-stage output rows
};

// NAME_layout orders one rank's routes by destination rank, stably:
// send_off [R+1], send_pos [S*K] (route -> send position) and send_route
// [S*K] (send position -> route). One block.
__global__ void __launch_bounds__(256) NAME_layout(
    const int32_t* __restrict__ ids, int32_t* __restrict__ send_off,
    int32_t* __restrict__ send_pos, int32_t* __restrict__ send_route) {
    constexpr int R = $R, N = $S * $K, L = $L;
    __shared__ int start[R + 1];
    const int tid = threadIdx.x;
    for (int d = tid; d < R; d += blockDim.x) {
        int c = 0;
        for (int i = 0; i < N; ++i) c += ids[i] / L == d;
        start[d] = c;
    }
    __syncthreads();
    if (tid == 0) {
        int run = 0;
        for (int d = 0; d < R; ++d) { const int c = start[d]; start[d] = run; run += c; }
        start[R] = run;
    }
    __syncthreads();
    for (int d = tid; d <= R; d += blockDim.x) send_off[d] = start[d];
    for (int d = tid; d < R; d += blockDim.x) {
        int j = start[d];
        for (int i = 0; i < N; ++i) {
            if (ids[i] / L != d) continue;
            send_pos[i] = j;
            send_route[j++] = i;
        }
    }
}

inline void NAME_layout_launch(const int32_t* ids, int32_t* send_off, int32_t* send_pos, int32_t* send_route, cudaStream_t stream) {
    EG_LAUNCH(NAME_layout, dim3(1), dim3(256), 0, stream, ids, send_off, send_pos, send_route);
}

// NAME_dispatch is rank d's all-to-all receive: block s pulls source rank
// s's routes to d into rows base(s) .. base(s)+n of recv_x and recv_ids,
// base(s) the routes of ranks before s. Unused rows get an expert id no
// rank-d expert has; every recv_w is 1.
__global__ void __launch_bounds__(256) NAME_dispatch(
    const NAME_peer* __restrict__ peers, int d,
    uint16_t* __restrict__ recv_x, int32_t* __restrict__ recv_ids, float* __restrict__ recv_w) {
    constexpr int R = $R, K = $K, L = $L, E = $E, C = $C, H = $H;
    const int s = blockIdx.x, tid = threadIdx.x;
    int base = 0, total = 0;
    for (int q = 0; q < R; ++q) {
        const int c = peers[q].send_off[d + 1] - peers[q].send_off[d];
        if (q < s) base += c;
        total += c;
    }
    const NAME_peer src = peers[s];
    const int lo = src.send_off[d], n = src.send_off[d + 1] - lo;
    for (int j = 0; j < n; ++j) {
        const int i = src.send_route[lo + j];
        const eg_u32x4* from = reinterpret_cast<const eg_u32x4*>(src.x + (size_t)(i / K) * H);
        eg_u32x4* to = reinterpret_cast<eg_u32x4*>(recv_x + (size_t)(base + j) * H);
        for (int c = tid; c < H / 8; c += blockDim.x) to[c] = from[c];
        if (tid == 0) recv_ids[base + j] = src.ids[i];
    }
    if (s == 0) {
        for (int j = total + tid; j < C; j += blockDim.x) recv_ids[j] = (d * L + L) % E;
        for (int j = tid; j < C; j += blockDim.x) recv_w[j] = 1.0f;
    }
}

inline void NAME_dispatch_launch(const NAME_peer* peers, int d, uint16_t* recv_x, int32_t* recv_ids, float* recv_w, cudaStream_t stream) {
    EG_LAUNCH(NAME_dispatch, dim3($R), dim3(256), 0, stream, peers, d, recv_x, recv_ids, recv_w);
}

// NAME_combine is rank r's all-to-all return and weighted sum: block t
// pulls token t's K expert rows from the ranks that own the experts and
// accumulates them in increasing expert id with fmaf, as ExpertSum does,
// then adds the shared expert row (when shared is not null) and rounds to
// BF16.
__global__ void __launch_bounds__(256) NAME_combine(
    const NAME_peer* __restrict__ peers, int r,
    const int32_t* __restrict__ ids, const float* __restrict__ wts, const int32_t* __restrict__ send_pos,
    const float* __restrict__ shared, uint16_t* __restrict__ out) {
    constexpr int K = $K, L = $L, H = $H;
    const int t = blockIdx.x, tid = threadIdx.x;
    __shared__ const float* row[K];
    __shared__ int key[K];
    __shared__ float wt[K];
    if (tid < K) {
        const int i = t * K + tid, e = ids[i], d = e / L;
        int base = 0;
        for (int q = 0; q < r; ++q) base += peers[q].send_off[d + 1] - peers[q].send_off[d];
        row[tid] = peers[d].y + (size_t)(base + send_pos[i] - peers[r].send_off[d]) * H;
        key[tid] = e;
        wt[tid] = wts[i];
    }
    __syncthreads();
    if (tid == 0) {
        for (int i = 1; i < K; ++i) {
            const float* p = row[i];
            const int e = key[i];
            const float w = wt[i];
            int j = i;
            for (; j > 0 && key[j - 1] > e; --j) { row[j] = row[j - 1]; key[j] = key[j - 1]; wt[j] = wt[j - 1]; }
            row[j] = p; key[j] = e; wt[j] = w;
        }
    }
    __syncthreads();
    for (int c = tid; c < H; c += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc = fmaf(row[k][c], wt[k], acc);
        if (shared) acc += shared[(size_t)t * H + c];
        out[(size_t)t * H + c] = eg_f32_to_bf16(acc);
    }
}

inline void NAME_combine_launch(const NAME_peer* peers, int r, const int32_t* ids, const float* wts, const int32_t* send_pos, const float* shared, uint16_t* out, cudaStream_t stream) {
    EG_LAUNCH(NAME_combine, dim3($S), dim3(256), 0, stream, peers, r, ids, wts, send_pos, shared, out);
}
`)
}
