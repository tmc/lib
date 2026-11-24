static __device__ __forceinline__ float ds4_hc_post_reduce(float value, float *partial) {
  partial[threadIdx.x] = value;
  __syncthreads();
  #pragma unroll
  for (unsigned stride = 128; stride != 0; stride >>= 1) {
    if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
    __syncthreads();
  }
  return partial[0];
}

extern "C" __global__ __launch_bounds__(256) void ds4_hc_post_norm(
    const float *state, float *inv) {
  __shared__ float partial[256];
  state += (unsigned long long)blockIdx.x * 16384;
  float ss = 0.0f;
  for (unsigned i = threadIdx.x; i < 16384; i += 256)
    ss += state[i] * state[i];
  const float sum = ds4_hc_post_reduce(ss, partial);
  if (threadIdx.x == 0) inv[blockIdx.x] = rsqrtf(sum / 16384.0f + 1.0e-6f);
}

extern "C" __global__ __launch_bounds__(256) void ds4_hc_post_mix(
    const float *states, const unsigned short *hc_fn, const float *norms,
    float *mix, unsigned int half_input) {
  __shared__ float partial[256];
  const float *state = states + (unsigned long long)blockIdx.y * 16384;
  const float inv = norms[blockIdx.y];
  const unsigned int row = blockIdx.x;
  const unsigned long long off = (unsigned long long)row * 16384;
  float sum = 0.0f;
  for (unsigned int i = threadIdx.x; i < 16384; i += 256)
    sum += half_input
      ? ds4_half_to_float(hc_fn[off + i]) * ds4_half_round(state[i] * inv)
      : ds4_half_to_float(hc_fn[off + i]) * state[i] * inv;
  const float reduced = ds4_hc_post_reduce(sum, partial);
  if (threadIdx.x == 0) mix[blockIdx.y * 24 + row] = reduced;
}

extern "C" __global__ void ds4_hc_post_gate(
    const float *mix, const float *scale, const float *base, float *split) {
  if (threadIdx.x != 0) return;
  ds4_hc_split4(mix + blockIdx.x * 24, scale, base,
               split + blockIdx.x * 20, split + blockIdx.x * 20 + 4);
}

extern "C" __global__ void ds4_hc_post_residual(
    const float *state, const float *block, const float *split, float *out) {
  const unsigned int t = blockIdx.y;
  const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int dst = i / 4096, d = i % 4096;
  const float *post = split + t * 20;
  const float *comb = post + 4;
  state += (unsigned long long)t * 16384;
  float v = block[t * 4096 + d] * post[dst];
  for (unsigned int src = 0; src < 4; src++)
    v += comb[dst + src * 4] * state[src * 4096 + d];
  out[(unsigned long long)t * 16384 + i] = v;
}
