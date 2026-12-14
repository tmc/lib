package qwen3

// cudaKernelNames lists every NVRTC kernel entry point compiled by [CUDATrainer].
var cudaKernelNames = []string{
	"qwen3_embed_fwd",
	"qwen3_embed_bwd",
	"qwen3_rmsnorm_fwd",
	"qwen3_rmsnorm_bwd",
	"qwen3_rope_apply",
	"qwen3_attn_varlen_fwd",
	"qwen3_attn_varlen_bwd_d",
	"qwen3_attn_varlen_bwd_dq",
	"qwen3_attn_varlen_bwd_dkv",
	"qwen3_swiglu_fwd",
	"qwen3_swiglu_bwd",
	"qwen3_add_f32",
	"qwen3_add_inplace_f32",
	"qwen3_ce_chunk_fwd_bwd",
	"qwen3_sum_sq_f32",
	"qwen3_scale_f32",
	"qwen3_muon_nesterov_f32",
	"qwen3_transpose_f32",
	"qwen3_lincomb_f32",
	"qwen3_norm_preserving_step_f32",
	"qwen3_adamh_dir_f32",
	"qwen3_adam_step_f32",
	"qwen3_row_bits_f32",
	"qwen3_max_abs_diff_f32",
}

// cudaKernelSource contains the complete FP32 CUDA C++ kernel suite for Qwen3
// forward, backward, and MuonH/AdamH/Adam optimization. Compiled via NVRTC at
// trainer initialization with zero external header dependencies.
const cudaKernelSource = `
extern "C" {

__global__ void qwen3_embed_fwd(
    float* __restrict__ out,
    const float* __restrict__ table,
    const int* __restrict__ ids,
    int N, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * D;
    if (idx >= total) return;
    int tok = idx / D;
    int col = idx % D;
    int id = ids[tok];
    out[idx] = table[(size_t)id * D + col];
}

__global__ void qwen3_embed_bwd(
    float* __restrict__ dtable,
    const float* __restrict__ dx,
    const int* __restrict__ ids,
    int N, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * D;
    if (idx >= total) return;
    int tok = idx / D;
    int col = idx % D;
    int id = ids[tok];
    atomicAdd(&dtable[(size_t)id * D + col], dx[idx]);
}

__global__ void qwen3_rmsnorm_fwd(
    float* __restrict__ out,
    float* __restrict__ rstd,
    const float* __restrict__ x,
    const float* __restrict__ w,
    int rows, int cols, float eps)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + (size_t)r * cols;
    float* orow = out + (size_t)r * cols;

    __shared__ double smem[256];
    double ss = 0.0;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        double v = (double)xr[c];
        ss += v * v;
    }
    smem[threadIdx.x] = ss;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) smem[threadIdx.x] += smem[threadIdx.x + stride];
        __syncthreads();
    }
    float rs = (float)(1.0 / sqrt(smem[0] / (double)cols + (double)eps));
    if (threadIdx.x == 0) rstd[r] = rs;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        orow[c] = xr[c] * rs * w[c];
    }
}

__global__ void qwen3_rmsnorm_bwd(
    float* __restrict__ dx,
    float* __restrict__ dw,
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ rstd,
    int rows, int cols)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + (size_t)r * cols;
    const float* dyr = dy + (size_t)r * cols;
    float* dxr = dx + (size_t)r * cols;
    float rs = rstd[r];

    __shared__ double smem[256];
    double dot = 0.0;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        dot += (double)dyr[c] * (double)w[c] * (double)xr[c];
    }
    smem[threadIdx.x] = dot;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) smem[threadIdx.x] += smem[threadIdx.x + stride];
        __syncthreads();
    }
    double coeff = smem[0] * (double)rs * (double)rs / (double)cols;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        atomicAdd(&dw[c], (float)((double)dyr[c] * (double)xr[c] * (double)rs));
        dxr[c] = (float)((double)rs * ((double)dyr[c] * (double)w[c] - (double)xr[c] * coeff));
    }
}

__global__ void qwen3_rope_apply(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    int N, int T, int H, int hd, float sign)
{
    int half = hd >> 1;
    int total = N * H * half;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int j = idx % half;
    int rem = idx / half;
    int h = rem % H;
    int tok = rem / H;
    int pos = tok % T;

    size_t off = ((size_t)tok * H + h) * hd;
    float x0 = x[off + j];
    float x1 = x[off + half + j];
    float c = cos_tbl[pos * hd + j];
    float s = sign * sin_tbl[pos * hd + j];
    out[off + j] = x0 * c - x1 * s;
    out[off + half + j] = x1 * c + x0 * s;
}

// Per-document causal GQA attention forward using online softmax (handles any
// document length without O(L) shared memory). Grid: (N, H), Block: 64 threads.
__global__ void qwen3_attn_varlen_fwd(
    float* __restrict__ out,
    float* __restrict__ lse,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const int* __restrict__ doc_start,
    int N, int H, int KV, int hd, float scale)
{
    int tok = blockIdx.x;
    int h = blockIdx.y;
    if (tok >= N || h >= H) return;
    int tid = threadIdx.x;
    int kh = h / (H / KV);
    int s = doc_start[tok];

    const float* qi = q + ((size_t)tok * H + h) * hd;
    float* oi = out + ((size_t)tok * H + h) * hd;

    __shared__ float smem[64];
    float m = -1e30f;
    float l = 0.0f;

    // Support hd up to 256 via strided register accumulator (max 4 elems/thread for blockDim=64).
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float qreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int kidx = 0, d = tid; d < hd; d += blockDim.x, ++kidx) {
        qreg[kidx] = qi[d];
    }

    for (int j = s; j <= tok; ++j) {
        const float* kj = k + ((size_t)j * KV + kh) * hd;
        float partial = 0.0f;
        for (int kidx = 0, d = tid; d < hd; d += blockDim.x, ++kidx) {
            partial += qreg[kidx] * kj[d];
        }
        smem[tid] = partial;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) smem[tid] += smem[tid + stride];
            __syncthreads();
        }
        float score = smem[0] * scale;
        float m_new = score > m ? score : m;
        float alpha = expf(m - m_new);
        float p = expf(score - m_new);
        l = l * alpha + p;
        const float* vj = v + ((size_t)j * KV + kh) * hd;
        for (int kidx = 0, d = tid; d < hd; d += blockDim.x, ++kidx) {
            acc[kidx] = acc[kidx] * alpha + p * vj[d];
        }
        m = m_new;
        __syncthreads();
    }

    float inv_l = 1.0f / l;
    for (int kidx = 0, d = tid; d < hd; d += blockDim.x, ++kidx) {
        oi[d] = acc[kidx] * inv_l;
    }
    if (tid == 0) {
        lse[(size_t)tok * H + h] = m + logf(l);
    }
}

// Precompute D[tok, h] = sum_d dout[tok, h, d] * out[tok, h, d]. Grid: (N, H), Block: 64.
__global__ void qwen3_attn_varlen_bwd_d(
    float* __restrict__ D_buf,
    const float* __restrict__ dout,
    const float* __restrict__ out,
    int N, int H, int hd)
{
    int tok = blockIdx.x;
    int h = blockIdx.y;
    if (tok >= N || h >= H) return;
    int tid = threadIdx.x;
    const float* doi = dout + ((size_t)tok * H + h) * hd;
    const float* oi = out + ((size_t)tok * H + h) * hd;
    __shared__ float smem[64];
    float partial = 0.0f;
    for (int d = tid; d < hd; d += blockDim.x) {
        partial += doi[d] * oi[d];
    }
    smem[tid] = partial;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    if (tid == 0) D_buf[(size_t)tok * H + h] = smem[0];
}

// Attention backward dQ. Grid: (N, H), Block: 64.
__global__ void qwen3_attn_varlen_bwd_dq(
    float* __restrict__ dq,
    const float* __restrict__ dout,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ lse,
    const float* __restrict__ D_buf,
    const int* __restrict__ doc_start,
    int N, int H, int KV, int hd, float scale)
{
    int tok = blockIdx.x;
    int h = blockIdx.y;
    if (tok >= N || h >= H) return;
    int tid = threadIdx.x;
    int kh = h / (H / KV);
    int s = doc_start[tok];

    const float* qi = q + ((size_t)tok * H + h) * hd;
    const float* doi = dout + ((size_t)tok * H + h) * hd;
    float* dqi = dq + ((size_t)tok * H + h) * hd;
    float li = lse[(size_t)tok * H + h];
    float di = D_buf[(size_t)tok * H + h];

    __shared__ float smem_dot[64];
    __shared__ float smem_dp[64];
    float qreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float doreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dqacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int kidx = 0, d = tid; d < hd; d += blockDim.x, ++kidx) {
        qreg[kidx] = qi[d];
        doreg[kidx] = doi[d];
    }

    for (int j = s; j <= tok; ++j) {
        const float* kj = k + ((size_t)j * KV + kh) * hd;
        const float* vj = v + ((size_t)j * KV + kh) * hd;
        float pdot = 0.0f, pdp = 0.0f;
        for (int kidx = 0, d = tid; d < hd; d += blockDim.x, ++kidx) {
            pdot += qreg[kidx] * kj[d];
            pdp += doreg[kidx] * vj[d];
        }
        smem_dot[tid] = pdot;
        smem_dp[tid] = pdp;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                smem_dot[tid] += smem_dot[tid + stride];
                smem_dp[tid] += smem_dp[tid + stride];
            }
            __syncthreads();
        }
        float p = expf(smem_dot[0] * scale - li);
        float ds = p * (smem_dp[0] - di) * scale;
        for (int kidx = 0, d = tid; d < hd; d += blockDim.x, ++kidx) {
            dqacc[kidx] += ds * kj[d];
        }
        __syncthreads();
    }

    for (int kidx = 0, d = tid; d < hd; d += blockDim.x, ++kidx) {
        dqi[d] = dqacc[kidx];
    }
}

// Attention backward dK, dV (zero atomics). Grid: (N, KV), Block: 64.
__global__ void qwen3_attn_varlen_bwd_dkv(
    float* __restrict__ dk,
    float* __restrict__ dv,
    const float* __restrict__ dout,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ lse,
    const float* __restrict__ D_buf,
    const int* __restrict__ doc_end,
    int N, int H, int KV, int hd, float scale)
{
    int key_tok = blockIdx.x;
    int kh = blockIdx.y;
    if (key_tok >= N || kh >= KV) return;
    int tid = threadIdx.x;
    int group = H / KV;
    int e = doc_end[key_tok];

    const float* kj = k + ((size_t)key_tok * KV + kh) * hd;
    const float* vj = v + ((size_t)key_tok * KV + kh) * hd;
    float* dkj = dk + ((size_t)key_tok * KV + kh) * hd;
    float* dvj = dv + ((size_t)key_tok * KV + kh) * hd;

    __shared__ float smem_dot[64];
    __shared__ float smem_dp[64];
    float kreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float vreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dkacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dvacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int kidx = 0, d = tid; d < hd; d += blockDim.x, ++kidx) {
        kreg[kidx] = kj[d];
        vreg[kidx] = vj[d];
    }

    for (int g = 0; g < group; ++g) {
        int h = kh * group + g;
        for (int i = key_tok; i < e; ++i) {
            const float* qi = q + ((size_t)i * H + h) * hd;
            const float* doi = dout + ((size_t)i * H + h) * hd;
            float li = lse[(size_t)i * H + h];
            float di = D_buf[(size_t)i * H + h];
            float pdot = 0.0f, pdp = 0.0f;
            for (int kidx = 0, d = tid; d < hd; d += blockDim.x, ++kidx) {
                pdot += qi[d] * kreg[kidx];
                pdp += doi[d] * vreg[kidx];
            }
            smem_dot[tid] = pdot;
            smem_dp[tid] = pdp;
            __syncthreads();
            for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    smem_dot[tid] += smem_dot[tid + stride];
                    smem_dp[tid] += smem_dp[tid + stride];
                }
                __syncthreads();
            }
            float p = expf(smem_dot[0] * scale - li);
            float ds = p * (smem_dp[0] - di) * scale;
            for (int kidx = 0, d = tid; d < hd; d += blockDim.x, ++kidx) {
                dkacc[kidx] += ds * qi[d];
                dvacc[kidx] += p * doi[d];
            }
            __syncthreads();
        }
    }

    for (int kidx = 0, d = tid; d < hd; d += blockDim.x, ++kidx) {
        dkj[d] = dkacc[kidx];
        dvj[d] = dvacc[kidx];
    }
}

__global__ void qwen3_swiglu_fwd(
    float* __restrict__ act,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float sig = 1.0f / (1.0f + expf(-g));
    act[i] = g * sig * up[i];
}

__global__ void qwen3_swiglu_bwd(
    float* __restrict__ dgate,
    float* __restrict__ dup,
    const float* __restrict__ dact,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float sig = 1.0f / (1.0f + expf(-g));
    float silu = g * sig;
    float dsilu = sig * (1.0f + g * (1.0f - sig));
    float da = dact[i];
    dup[i] = da * silu;
    dgate[i] = da * up[i] * dsilu;
}

__global__ void qwen3_add_f32(
    float* __restrict__ out,
    const float* __restrict__ a,
    const float* __restrict__ b,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void qwen3_add_inplace_f32(
    float* __restrict__ a,
    const float* __restrict__ b,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

// Chunked cross-entropy forward + backward. Grid: (rows), Block: 256.
__global__ void qwen3_ce_chunk_fwd_bwd(
    float* __restrict__ dlogits,
    double* __restrict__ loss_sum,
    const float* __restrict__ logits,
    const int* __restrict__ tgt,
    const float* __restrict__ w_mask,
    int rows, int V, float inv_n)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* row = logits + (size_t)r * V;
    float* drow = dlogits + (size_t)r * V;

    __shared__ float smem[256];
    float mx = -1e30f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        float val = row[v];
        if (val > mx) mx = val;
    }
    smem[threadIdx.x] = mx;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride && smem[threadIdx.x + stride] > smem[threadIdx.x]) {
            smem[threadIdx.x] = smem[threadIdx.x + stride];
        }
        __syncthreads();
    }
    mx = smem[0];
    __syncthreads();

    float sum_exp = 0.0f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        sum_exp += expf(row[v] - mx);
    }
    smem[threadIdx.x] = sum_exp;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) smem[threadIdx.x] += smem[threadIdx.x + stride];
        __syncthreads();
    }
    float lse = mx + logf(smem[0]);
    int ti = tgt[r];
    float wi = w_mask[r];
    if (threadIdx.x == 0) {
        atomicAdd(loss_sum, (double)(lse - row[ti]) * (double)wi);
    }
    float scale = wi * inv_n;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        float p = expf(row[v] - lse);
        if (v == ti) p -= 1.0f;
        drow[v] = p * scale;
    }
}

__global__ void qwen3_sum_sq_f32(
    double* __restrict__ acc,
    const float* __restrict__ x,
    int n)
{
    __shared__ double smem[256];
    double s = 0.0;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        double v = (double)x[i];
        s += v * v;
    }
    smem[threadIdx.x] = s;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (threadIdx.x < st) smem[threadIdx.x] += smem[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(acc, smem[0]);
}

__global__ void qwen3_scale_f32(float* __restrict__ x, int n, float scale)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= scale;
}

__global__ void qwen3_muon_nesterov_f32(
    float* __restrict__ buf,
    float* __restrict__ upd,
    const float* __restrict__ g,
    int n, float momentum)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float b = momentum * buf[i] + g[i];
    buf[i] = b;
    upd[i] = g[i] + momentum * b;
}

__global__ void qwen3_transpose_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int rows, int cols)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx >= total) return;
    int r = idx / cols;
    int c = idx % cols;
    dst[(size_t)c * rows + r] = src[idx];
}

__global__ void qwen3_lincomb_f32(
    float* __restrict__ dst,
    const float* __restrict__ a, float alpha,
    const float* __restrict__ b, float beta,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = alpha * a[i] + beta * b[i];
}

__global__ void qwen3_norm_preserving_step_f32(
    float* __restrict__ newp,
    const float* __restrict__ p,
    const float* __restrict__ u,
    int n, float scale)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) newp[i] = p[i] - scale * u[i];
}

__global__ void qwen3_adamh_dir_f32(
    float* __restrict__ mu,
    float* __restrict__ nu,
    float* __restrict__ u,
    const float* __restrict__ g,
    int n, float b1, float b2, float bc1, float bc2, float eps)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i];
    float m = mu[i] + (1.0f - b1) * (gi - mu[i]);
    float v = b2 * nu[i] + (1.0f - b2) * gi * gi;
    mu[i] = m;
    nu[i] = v;
    u[i] = (m / bc1) / (sqrtf(v / bc2) + eps);
}

__global__ void qwen3_adam_step_f32(
    float* __restrict__ p,
    float* __restrict__ m,
    float* __restrict__ v,
    const float* __restrict__ g,
    int n, float lr, float b1, float b2, float bc1, float bc2, float eps)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i];
    float mi = b1 * m[i] + (1.0f - b1) * gi;
    float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    p[i] -= lr * (mi / bc1) / (sqrtf(vi / bc2) + eps);
}

// Per-row cross-entropy in bits: (lse - logits[r, targets[r]]) / ln(2).
// Grid: (rows), Block: 256.
__global__ void qwen3_row_bits_f32(
    double* __restrict__ bits_out,
    int* __restrict__ nonfinite_flag,
    const float* __restrict__ logits,
    const int* __restrict__ targets,
    int rows, int V)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* row = logits + (size_t)r * V;

    __shared__ float smem[256];
    float mx = -1e30f;
    int bad = 0;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        float val = row[v];
        if (isnan(val) || isinf(val)) bad = 1;
        if (val > mx) mx = val;
    }
    if (bad) atomicExch(nonfinite_flag, 1);
    smem[threadIdx.x] = mx;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride && smem[threadIdx.x + stride] > smem[threadIdx.x]) {
            smem[threadIdx.x] = smem[threadIdx.x + stride];
        }
        __syncthreads();
    }
    mx = smem[0];
    __syncthreads();

    float sum_exp = 0.0f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        sum_exp += expf(row[v] - mx);
    }
    smem[threadIdx.x] = sum_exp;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) smem[threadIdx.x] += smem[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        double lse = (double)mx + log((double)smem[0]);
        double tl = (double)row[targets[r]];
        bits_out[r] = (lse - tl) * 1.4426950408889634074;
    }
}

// Max absolute difference between two float32 buffers. Grid: (<=256), Block: 256.
// Writes uint32-encoded non-negative float into max_bits_out via atomicMax.
__global__ void qwen3_max_abs_diff_f32(
    unsigned int* __restrict__ max_bits_out,
    const float* __restrict__ a,
    const float* __restrict__ b,
    int n)
{
    __shared__ float smem[256];
    float mx = 0.0f;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        float d = fabsf(a[i] - b[i]);
        if (isnan(d)) d = 1e38f;
        if (d > mx) mx = d;
    }
    smem[threadIdx.x] = mx;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (threadIdx.x < st && smem[threadIdx.x + st] > smem[threadIdx.x]) {
            smem[threadIdx.x] = smem[threadIdx.x + st];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicMax(max_bits_out, __float_as_uint(smem[0]));
    }
}

} // extern "C"
`
