// A CUDA Tile kernel, compiled to Tile IR and displayed only.
#include "cuda_tile.h"
extern "C" __tile_global__ void fill(int* out) {
	auto i = cuda::tiles::bid().x;
	out[i] = i + 7;
}
