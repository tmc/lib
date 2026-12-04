// Tiled kernels used as write-cover fixtures. Each block owns a tile of
// output elements and walks it with an inner loop of blockDim.x steps.

// tile_copy: block b copies c[256b, min(256b+256, n)).
extern "C" __global__ void tile_copy(const float *a, float *c, int n) {
    int base = blockIdx.x * 256;
    int end = min(256, n - base);
#pragma unroll 1
    for (int j = threadIdx.x; j < end; j += blockDim.x)
        c[base + j] = a[base + j];
}

// tile_copy_no_tail: skips a partial last tile.
extern "C" __global__ void tile_copy_no_tail(const float *a, float *c, int n) {
    int base = blockIdx.x * 256;
    if (base + 256 > n)
        return;
#pragma unroll 1
    for (int j = threadIdx.x; j < 256; j += blockDim.x)
        c[base + j] = a[base + j];
}

// tile_copy_overlap: tiles of 256 start 192 apart, so neighbouring
// tiles both copy 64 elements; the duplicates write equal values.
extern "C" __global__ void tile_copy_overlap(const float *a, float *c, int n) {
    int base = blockIdx.x * 192;
    int end = min(256, n - base);
#pragma unroll 1
    for (int j = threadIdx.x; j < end; j += blockDim.x)
        c[base + j] = a[base + j];
}

// tile_copy_pad: tiles of 256 start 192 apart and the last 64 elements
// of each tile are padding written as zero, over the next tile's data.
extern "C" __global__ void tile_copy_pad(const float *a, float *c, int n) {
    int base = blockIdx.x * 192;
    int end = min(256, n - base);
#pragma unroll 1
    for (int j = threadIdx.x; j < end; j += blockDim.x) {
        float v = a[base + j];
        c[base + j] = j < 192 ? v : 0.0f;
    }
}
