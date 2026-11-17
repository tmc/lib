package quant

import (
	"fmt"
	"strings"
)

func CheckTileGeometry(rows, rowBytes, span, swizzle, tileRows int) error {
	switch swizzle {
	case 0:
	case 32, 64, 128:
		if span != swizzle {
			return fmt.Errorf("span %d must equal swizzle %d", span, swizzle)
		}
	default:
		return fmt.Errorf("unsupported swizzle %d", swizzle)
	}
	if span < 16 || span > 128 || span%16 != 0 {
		return fmt.Errorf("span %d is not a 16-byte multiple in 16..128", span)
	}
	if rowBytes <= 0 || rowBytes%span != 0 {
		return fmt.Errorf("row bytes %d is not a positive multiple of span %d", rowBytes, span)
	}
	if tileRows <= 0 || tileRows%8 != 0 || tileRows > 256 || rows <= 0 || rows%tileRows != 0 {
		return fmt.Errorf("tile rows %d must be a multiple of 8 up to 256 dividing rows %d", tileRows, rows)
	}
	return nil
}

// SwizzleRepackCUDA returns CUDA C++ for a kernel name(src, dst, rows,
// row_bytes) that performs [RepackSwizzled] on the device: each thread
// moves one 16-byte chunk from row-major src to its tile-major swizzled
// position in dst. row_bytes must be a multiple of span and rows of
// tileRows; both pointers must be 16-byte aligned. It is plain CUDA and
// runs on any sm_70 or later device.
func SwizzleRepackCUDA(name string, span, swizzle, tileRows int) (string, error) {
	if !isCIdent(name) {
		return "", fmt.Errorf("swizzle repack: bad kernel name %q", name)
	}
	if err := CheckTileGeometry(tileRows, span, span, swizzle, tileRows); err != nil {
		return "", fmt.Errorf("swizzle repack: %w", err)
	}
	mask := 0
	if swizzle != 0 {
		mask = swizzle/16 - 1
	}
	var sb strings.Builder
	fmt.Fprintf(&sb, `// %s: row-major to tile-major %d-byte-swizzled repack (span %d, %d rows per tile).
extern "C" __global__ void %s(const unsigned char* __restrict__ src, unsigned char* __restrict__ dst, int rows, int row_bytes) {
	const int span = %d, tile_rows = %d, mask = %d;
	const long long chunks = (long long)rows * row_bytes / 16;
	const int panels = row_bytes / span;
	for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < chunks; i += (long long)gridDim.x * blockDim.x) {
		const long long byte = i * 16;
		const int r = (int)(byte / row_bytes), cb = (int)(byte %% row_bytes);
		const int t = r / tile_rows, rr = r %% tile_rows, p = cb / span, c = cb %% span;
		int off = rr * span + c;
		off ^= ((off >> 7) & mask) << 4;
		const long long tile = (long long)t * panels + p;
		*(uint4*)(dst + tile * tile_rows * span + off) = *(const uint4*)(src + byte);
	}
}
`, name, swizzle, span, tileRows, name, span, tileRows, mask)
	return sb.String(), nil
}

func isCIdent(s string) bool {
	if s == "" {
		return false
	}
	for i, r := range s {
		if r != '_' && (r < 'a' || r > 'z') && (r < 'A' || r > 'Z') && (i == 0 || r < '0' || r > '9') {
			return false
		}
	}
	return true
}
