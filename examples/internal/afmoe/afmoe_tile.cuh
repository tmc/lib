// Register-tiled form of the AFMoE scalar dot products, shared by the
// prompt-batched kernels of afmoe_core.cu and afmoe_moe.cu.
//
// A scalar kernel computes a length-n dot product with a block of B threads.
// Thread l (lane l) adds __fmul_rn products for columns l, l+B, l+2B, ... in
// that order with __fadd_rn, starting from 0. The block then sums the B
// partials with the tree p[i] = p[i] + p[i+s] for s = B/2, ..., 1 and uses
// p[0].
//
// A tile kernel launches B threads too, and thread l is lane l for
// AFMOE_TILE_ROWS weight rows and AFMOE_TILE_TOKENS inputs at once: each of
// its accumulators is exactly the scalar kernel's lane-l partial chain for
// one (row, input). It then reduces every (row, input) with the same tree:
// levels s >= 32 through shared memory, levels 16..1 by warp shuffles. Each
// tree node adds its lower-index operand first, as the scalar tree does, so
// every output has the scalar kernel's bits. The tile reuses each loaded
// weight for AFMOE_TILE_TOKENS inputs and each loaded input for
// AFMOE_TILE_ROWS rows, and the shuffle levels need no barriers.
//
// The Go constants afmoeTileRows and afmoeTileTokens must match these.
#define AFMOE_TILE_ROWS 8
#define AFMOE_TILE_TOKENS 8

// AFMOE_TILE_SCRATCH is the float count of a block's reduction scratch
// (16 KiB). A block reduces AFMOE_TILE_SCRATCH/B outputs per pass.
#define AFMOE_TILE_SCRATCH 4096

__device__ __forceinline__ float afmoe_tile_widen(unsigned short x) {
    return __uint_as_float((unsigned int)x << 16);
}

// afmoe_tile_offsets sets off[i] to the element offset of row
// min(first+i, count-1) of a matrix with the given row stride. Rows past
// the end repeat the last row; their results are computed and discarded.
template <int N>
__device__ __forceinline__ void afmoe_tile_offsets(unsigned (&off)[N], int first, int count, int stride) {
#pragma unroll
    for (int i = 0; i < N; i++) off[i] = (unsigned)min(first + i, count - 1) * (unsigned)stride;
}

// afmoe_tile_dot sets acc[r][t] to lane threadIdx.x's partial chain of the
// B-thread dot product of weight row r and input t over n columns. Rows
// r < R/M are w0 + woff[r] and the rest w1 + woff[r]; input t is x + xoff[t].
// XFirst selects the operand order of the scalar kernel's __fmul_rn.
template <int B, int R, int T, int M, bool XFirst>
__device__ __forceinline__ void afmoe_tile_dot(
    const unsigned short* __restrict__ w0, const unsigned short* __restrict__ w1,
    const unsigned (&woff)[R], const float* __restrict__ x, const unsigned (&xoff)[T],
    int n, float (&acc)[R][T]
) {
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int t = 0; t < T; t++) acc[r][t] = 0.0f;
#pragma unroll 2
    for (int j = threadIdx.x; j < n; j += B) {
        float wv[R], xv[T];
#pragma unroll
        for (int r = 0; r < R; r++)
            wv[r] = afmoe_tile_widen(__ldg((r < R / M ? w0 : w1) + (woff[r] + (unsigned)j)));
#pragma unroll
        for (int t = 0; t < T; t++) xv[t] = __ldg(x + (xoff[t] + (unsigned)j));
#pragma unroll
        for (int r = 0; r < R; r++)
#pragma unroll
            for (int t = 0; t < T; t++)
                acc[r][t] = __fadd_rn(acc[r][t], XFirst ? __fmul_rn(xv[t], wv[r]) : __fmul_rn(wv[r], xv[t]));
    }
}

// afmoe_tile_node<B, S>::at(p, i) is node i of tree level S, the level with
// S nodes, over the B leaves p: node i of level S is node i plus node i+S of
// level 2S, and level B is p.
template <int B, int S>
struct afmoe_tile_node {
    static __device__ __forceinline__ float at(const float* p, int i) {
        return __fadd_rn(afmoe_tile_node<B, 2 * S>::at(p, i), afmoe_tile_node<B, 2 * S>::at(p, i + S));
    }
};

template <int B>
struct afmoe_tile_node<B, B> {
    static __device__ __forceinline__ float at(const float* p, int i) { return p[i]; }
};

// afmoe_tile_butterfly<P, M, S>::run computes tree levels S, S/2, ..., 1 in
// a warp. On entry u[0..M) hold, for M outputs, node lane%(2S) of level 2S.
// While M > 1, each level keeps the half of the outputs selected by lane bit
// S (the upper half when set) and receives the partner lane's operand for
// that half; with M = 1 the two partners hold the same output. On return
// u[0] holds the sum of output lane/(32/P) of the P the warp started with.
template <int P, int M, int S>
struct afmoe_tile_butterfly {
    static __device__ __forceinline__ void run(float (&u)[P], int lane) {
        bool hi = lane & S;
#pragma unroll
        for (int i = 0; i < M / 2; i++) {
            float keep = hi ? u[i + M / 2] : u[i];
            float send = hi ? u[i] : u[i + M / 2];
            float got = __shfl_xor_sync(0xffffffffu, send, S);
            u[i] = hi ? __fadd_rn(got, keep) : __fadd_rn(keep, got);
        }
        afmoe_tile_butterfly<P, M / 2, S / 2>::run(u, lane);
    }
};

template <int P, int S>
struct afmoe_tile_butterfly<P, 1, S> {
    static __device__ __forceinline__ void run(float (&u)[P], int lane) {
        bool hi = lane & S;
        float got = __shfl_xor_sync(0xffffffffu, u[0], S);
        u[0] = hi ? __fadd_rn(got, u[0]) : __fadd_rn(u[0], got);
        afmoe_tile_butterfly<P, 1, S / 2>::run(u, lane);
    }
};

template <int P>
struct afmoe_tile_butterfly<P, 1, 0> {
    static __device__ __forceinline__ void run(float (&)[P], int) {}
};

// afmoe_tile_reduce sets result[r*T + t] to the scalar kernel's tree sum of
// the B threads' acc[r][t]. scratch holds AFMOE_TILE_SCRATCH floats. Every
// thread of the block must call it; it returns after a barrier, so result is
// visible to the block, and it may be called again with the same storage.
template <int B, int R, int T>
__device__ __forceinline__ void afmoe_tile_reduce(const float (&acc)[R][T], float* scratch, float* result) {
    constexpr int N = R * T;
    constexpr int W = B / 32;
    constexpr int C = N < AFMOE_TILE_SCRATCH / B ? N : AFMOE_TILE_SCRATCH / B;
    constexpr int P = C / W;
    static_assert(B >= 32 && (B & (B - 1)) == 0, "B must be a power of two of at least 32");
    static_assert(N % C == 0 && C % W == 0, "outputs must split evenly over passes and warps");
    static_assert(P >= 1 && P <= 32 && (P & (P - 1)) == 0, "outputs per warp must be a power of two up to 32");
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int c = 0; c < N; c += C) {
        // The previous pass (or call) has finished reading scratch.
        __syncthreads();
#pragma unroll
        for (int o = 0; o < C; o++) scratch[o * B + threadIdx.x] = acc[(c + o) / T][(c + o) % T];
        __syncthreads();
        float u[P];
#pragma unroll
        for (int i = 0; i < P; i++) u[i] = afmoe_tile_node<B, 32>::at(scratch + (warp * P + i) * B, lane);
        afmoe_tile_butterfly<P, P, 16>::run(u, lane);
        if (lane % (32 / P) == 0) result[c + warp * P + lane / (32 / P)] = u[0];
    }
    __syncthreads();
}
