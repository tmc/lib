package mmaarith

import (
	"fmt"
	"math/bits"
)

// MXF8GEMMSchedule computes the bit-exact schedule-aware Blackwell tcgen05
// MXFP8 GEMM reference:
//
//	D[i, j] = sum_k (A[i, k] * SA[i, k/32]) * (B[j, k] * SB[j, k/32])
//
// where A is row-major [m, k] E4M3, B is row-major [n, k] E4M3 (NT layout:
// D = A * B^T), SA is row-major [m, k/32] UE8M0, and SB is row-major
// [n, k/32] UE8M0.
//
// Within each Split-K slice, [MXF8Dot] is applied in the exact K=32 hardware
// step order starting from accumulator +0.0 (0x00000000). When splitK <= 1,
// the single-slice accumulator bits are returned verbatim. When splitK > 1,
// K is partitioned into splitK contiguous slices of K=32 steps (matching
// deterministic last-CTA Split-K lowering with BK=32) and the partial FP32
// tiles are summed in fixed slice order 0..splitK-1 using IEEE 754 binary32
// round-to-nearest-even addition (starting from +0.0, matching the single-launch
// deterministic last-CTA reduction in TileIR).
//
// For kernels whose Split-K partition granularity BK is a larger multiple of 32
// (for example BK=128), use [MXF8GEMMScheduleBK].
//
// All arithmetic is pure integer; no host floating-point operations are used.
// The dimensions must be nonnegative, k must be a multiple of 32, and
// the slices must cover their declared shapes. Violating these requirements
// causes a panic.
func MXF8GEMMSchedule(a, b []byte, sa, sb []byte, m, n, k int, splitK int) []uint32 {
	return MXF8GEMMScheduleBK(a, b, sa, sb, m, n, k, 32, splitK)
}

// MXF8GEMMScheduleBK is [MXF8GEMMSchedule] with an explicit Split-K tile
// granularity bk (a positive multiple of 32). When splitK > 1, K is divided
// across slices using the exact ceiling-tile formula:
//
//	totalTiles    = ceil(k / bk)
//	tilesPerSplit = ceil(totalTiles / splitK)
//	kPerSplit     = min(k, tilesPerSplit * bk)
//	slice s       = [s*kPerSplit, min((s+1)*kPerSplit, k))
//
// Inside each slice, [MXF8Dot] is applied in exact K=32 step order, and the
// slice partials are reduced in order 0..splitK-1 with IEEE 754 FP32 RNE add.
// The same shape requirements apply, and bk must be a positive multiple
// of 32. An invalid shape or bk causes a panic.
func MXF8GEMMScheduleBK(a, b []byte, sa, sb []byte, m, n, k, bk, splitK int) []uint32 {
	if m < 0 || n < 0 || k < 0 {
		panic(fmt.Sprintf("mmaarith: negative MXF8 GEMM shape m=%d n=%d k=%d", m, n, k))
	}
	if shapeProductOverflows(m, k) || shapeProductOverflows(n, k) || shapeProductOverflows(m, n) {
		panic(fmt.Sprintf("mmaarith: MXF8 GEMM shape overflows int: m=%d n=%d k=%d", m, n, k))
	}
	if k%32 != 0 {
		panic(fmt.Sprintf("mmaarith: MXF8 GEMM k=%d must be a multiple of 32", k))
	}
	if bk <= 0 || bk%32 != 0 {
		panic(fmt.Sprintf("mmaarith: MXF8 GEMM bk=%d must be a positive multiple of 32", bk))
	}
	kBlocks := k / 32
	if len(a) < m*k {
		panic(fmt.Sprintf("mmaarith: len(a)=%d < m*k=%d", len(a), m*k))
	}
	if len(b) < n*k {
		panic(fmt.Sprintf("mmaarith: len(b)=%d < n*k=%d", len(b), n*k))
	}
	if len(sa) < m*kBlocks {
		panic(fmt.Sprintf("mmaarith: len(sa)=%d < m*(k/32)=%d", len(sa), m*kBlocks))
	}
	if len(sb) < n*kBlocks {
		panic(fmt.Sprintf("mmaarith: len(sb)=%d < n*(k/32)=%d", len(sb), n*kBlocks))
	}

	out := make([]uint32, m*n)
	if m == 0 || n == 0 || k == 0 {
		return out
	}

	if splitK <= 1 {
		for i := 0; i < m; i++ {
			aRow := a[i*k : (i+1)*k]
			saRow := sa[i*kBlocks : (i+1)*kBlocks]
			for j := 0; j < n; j++ {
				bRow := b[j*k : (j+1)*k]
				sbRow := sb[j*kBlocks : (j+1)*kBlocks]
				var acc uint32
				for kb := 0; kb < kBlocks; kb++ {
					var aStep, bStep [32]byte
					copy(aStep[:], aRow[kb*32:kb*32+32])
					copy(bStep[:], bRow[kb*32:kb*32+32])
					acc = MXF8Dot(&aStep, &bStep, saRow[kb], sbRow[kb], acc)
				}
				out[i*n+j] = acc
			}
		}
		return out
	}

	kPerSplit := splitWidth(k, bk, splitK)

	for i := 0; i < m; i++ {
		aRow := a[i*k : (i+1)*k]
		saRow := sa[i*kBlocks : (i+1)*kBlocks]
		for j := 0; j < n; j++ {
			bRow := b[j*k : (j+1)*k]
			sbRow := sb[j*kBlocks : (j+1)*kBlocks]
			var redAcc uint32 // +0.0f (0x00000000)
			for kLo := 0; kLo < k; {
				kHi := kLo + min(kPerSplit, k-kLo)
				var partial uint32
				for kk := kLo; kk < kHi; kk += 32 {
					kb := kk / 32
					var aStep, bStep [32]byte
					copy(aStep[:], aRow[kk:kk+32])
					copy(bStep[:], bRow[kk:kk+32])
					partial = MXF8Dot(&aStep, &bStep, saRow[kb], sbRow[kb], partial)
				}
				redAcc = addF32RNE(redAcc, partial)
				kLo = kHi
			}
			out[i*n+j] = redAcc
		}
	}
	return out
}

// BF16GEMMSchedule computes the bit-exact schedule-aware Blackwell tcgen05
// kind::f16 BF16 GEMM reference:
//
//	D[i, j] = sum_k A[i, k] * B[j, k]
//
// where A is row-major [m, k] BF16 and B is row-major [n, k] BF16 (NT layout:
// D = A * B^T). Within each Split-K slice, [BF16Dot] is applied in exact K=16
// step order starting from accumulator +0.0 (0x00000000). When splitK <= 1,
// the single-slice accumulator bits are returned verbatim. When splitK > 1,
// K is partitioned into splitK contiguous slices of K=16 steps and reduced in
// fixed slice order 0..splitK-1 using IEEE 754 binary32 RNE addition.
//
// For kernels whose Split-K partition granularity BK is a larger multiple of 16
// (for example BK=64 or BK=128), use [BF16GEMMScheduleBK].
//
// All arithmetic is pure integer; no host floating-point operations are used.
// The dimensions must be nonnegative, k must be a multiple of 16, and
// the slices must cover their declared shapes. Violating these requirements
// causes a panic.
func BF16GEMMSchedule(a, b []uint16, m, n, k int, splitK int) []uint32 {
	return BF16GEMMScheduleBK(a, b, m, n, k, 16, splitK)
}

// BF16GEMMScheduleBK is [BF16GEMMSchedule] with an explicit Split-K tile
// granularity bk (a positive multiple of 16).
// The same shape requirements apply, and bk must be a positive multiple
// of 16. An invalid shape or bk causes a panic.
func BF16GEMMScheduleBK(a, b []uint16, m, n, k, bk, splitK int) []uint32 {
	if m < 0 || n < 0 || k < 0 {
		panic(fmt.Sprintf("mmaarith: negative BF16 GEMM shape m=%d n=%d k=%d", m, n, k))
	}
	if shapeProductOverflows(m, k) || shapeProductOverflows(n, k) || shapeProductOverflows(m, n) {
		panic(fmt.Sprintf("mmaarith: BF16 GEMM shape overflows int: m=%d n=%d k=%d", m, n, k))
	}
	if k%16 != 0 {
		panic(fmt.Sprintf("mmaarith: BF16 GEMM k=%d must be a multiple of 16", k))
	}
	if bk <= 0 || bk%16 != 0 {
		panic(fmt.Sprintf("mmaarith: BF16 GEMM bk=%d must be a positive multiple of 16", bk))
	}
	if len(a) < m*k {
		panic(fmt.Sprintf("mmaarith: len(a)=%d < m*k=%d", len(a), m*k))
	}
	if len(b) < n*k {
		panic(fmt.Sprintf("mmaarith: len(b)=%d < n*k=%d", len(b), n*k))
	}

	out := make([]uint32, m*n)
	if m == 0 || n == 0 || k == 0 {
		return out
	}

	if splitK <= 1 {
		for i := 0; i < m; i++ {
			aRow := a[i*k : (i+1)*k]
			for j := 0; j < n; j++ {
				bRow := b[j*k : (j+1)*k]
				var acc uint32
				for kk := 0; kk < k; kk += 16 {
					var aStep, bStep [16]uint16
					copy(aStep[:], aRow[kk:kk+16])
					copy(bStep[:], bRow[kk:kk+16])
					acc = BF16Dot(&aStep, &bStep, acc)
				}
				out[i*n+j] = acc
			}
		}
		return out
	}

	kPerSplit := splitWidth(k, bk, splitK)

	for i := 0; i < m; i++ {
		aRow := a[i*k : (i+1)*k]
		for j := 0; j < n; j++ {
			bRow := b[j*k : (j+1)*k]
			var redAcc uint32 // +0.0f (0x00000000)
			for kLo := 0; kLo < k; {
				kHi := kLo + min(kPerSplit, k-kLo)
				var partial uint32
				for kk := kLo; kk < kHi; kk += 16 {
					var aStep, bStep [16]uint16
					copy(aStep[:], aRow[kk:kk+16])
					copy(bStep[:], bRow[kk:kk+16])
					partial = BF16Dot(&aStep, &bStep, partial)
				}
				redAcc = addF32RNE(redAcc, partial)
				kLo = kHi
			}
			out[i*n+j] = redAcc
		}
	}
	return out
}

func shapeProductOverflows(a, b int) bool {
	const maxInt = int(^uint(0) >> 1)
	return b > 0 && a > maxInt/b
}

// splitWidth returns the width of each nonempty Split-K slice.
// Callers have already checked that k, bk and splitK are positive.
func splitWidth(k, bk, splitK int) int {
	tiles := 1 + (k-1)/bk
	perSplit := 1 + (tiles-1)/splitK
	if perSplit > k/bk {
		return k
	}
	return perSplit * bk
}

// addF32RNE performs exact IEEE 754 binary32 round-to-nearest-even addition
// using pure integer arithmetic, matching GPU add.rn.f32 (with canonical NaN
// 0x7fffffff for all NaN results and subnormals preserved).
func addF32RNE(a, b uint32) uint32 {
	sa := a >> 31
	ea := (a >> 23) & 0xff
	fa := a & f32FracMask

	sb := b >> 31
	eb := (b >> 23) & 0xff
	fb := b & f32FracMask

	if (ea == 0xff && fa != 0) || (eb == 0xff && fb != 0) {
		return CanonicalNaN
	}
	if ea == 0xff && eb == 0xff {
		if sa != sb {
			return CanonicalNaN
		}
		return a
	}
	if ea == 0xff {
		return a
	}
	if eb == 0xff {
		return b
	}

	aZero := (a & 0x7fffffff) == 0
	bZero := (b & 0x7fffffff) == 0
	if aZero && bZero {
		return (sa & sb) << 31
	}
	if aZero {
		return b
	}
	if bZero {
		return a
	}

	var ma, mb uint64
	var expA, expB int
	if ea == 0 {
		ma = uint64(fa)
		expA = -126
	} else {
		ma = uint64((1 << 23) | fa)
		expA = int(ea) - f32ExpBias
	}
	if eb == 0 {
		mb = uint64(fb)
		expB = -126
	} else {
		mb = uint64((1 << 23) | fb)
		expB = int(eb) - f32ExpBias
	}

	// Ensure |a| >= |b| so resSign = sa and ma >= shifted mb.
	if expA < expB || (expA == expB && ma < mb) {
		sa, sb = sb, sa
		expA, expB = expB, expA
		ma, mb = mb, ma
	}

	// Shift left by 3 bits (Guard, Round, Sticky).
	ma <<= 3
	mb <<= 3
	diff := expA - expB
	if diff >= 27 {
		mb = 1 // b is nonzero, so sticky bit is 1
	} else if diff > 0 {
		lost := mb & ((uint64(1) << uint(diff)) - 1)
		mb >>= uint(diff)
		if lost != 0 {
			mb |= 1
		}
	}

	resSign := sa
	var sum uint64
	if sa == sb {
		sum = ma + mb
	} else {
		sum = ma - mb
		if sum == 0 {
			return f32PosZero
		}
	}

	resExp := expA
	if sum >= (1 << 27) {
		sticky := sum & 1
		sum = (sum >> 1) | sticky
		resExp++
	} else if sum < (1<<26) && resExp > -126 {
		shift := 27 - bits.Len64(sum)
		if resExp-shift < -126 {
			shift = resExp + 126
		}
		sum <<= uint(shift)
		resExp -= shift
	}

	if resExp == -126 && sum < (1<<26) {
		frac := sum >> 3
		rem := sum & 7
		if rem > 4 || (rem == 4 && (frac&1) != 0) {
			frac++
		}
		if frac == (1 << 23) {
			return (resSign << 31) | (1 << 23)
		}
		return (resSign << 31) | uint32(frac)
	}

	mant := sum >> 3
	rem := sum & 7
	if rem > 4 || (rem == 4 && (mant&1) != 0) {
		mant++
		if mant == (1 << 24) {
			mant >>= 1
			resExp++
		}
	}
	if resExp > 127 {
		return (resSign << 31) | f32PosInf
	}
	return (resSign << 31) | (uint32(resExp+f32ExpBias) << 23) | uint32(mant&f32FracMask)
}
