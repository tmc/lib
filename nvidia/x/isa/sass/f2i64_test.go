package sass_test

import (
	"math"
	"testing"
)

// f2i64 returns the 64-bit integer F2I.U64.TRUNC writes for the float32
// with the given bits, or F2I.S64.TRUNC if signed: the value rounded
// toward zero and clamped to the destination's range, and 1<<63 for a NaN
// of either sign, whichever the destination. The PTX ISA documents both
// rules for cvt.rzi from .f32 to .u64 and .s64; TestF2I64Native measures
// them on a device.
//
// The comparisons are explicit because Go leaves an out-of-range
// conversion to the implementation, and arm64 happens to saturate.
func f2i64(bits uint32, signed bool) uint64 {
	f := math.Float32frombits(bits)
	switch {
	case f != f:
		return 1 << 63
	case signed && f >= 1<<63:
		return math.MaxInt64
	case signed && f <= -(1<<63):
		return 1 << 63
	case signed:
		return uint64(int64(f))
	case f >= 1<<64:
		return math.MaxUint64
	case f <= 0:
		return 0
	}
	return uint64(f)
}

// f2i64Cases are inputs to F2I.U64.TRUNC and F2I.S64.TRUNC with the pair
// each wrote on a GB10 (sm_121a), which TestF2I64Native checks again.
var f2i64Cases = []struct {
	name string
	bits uint32
	u, s uint64
}{
	{"zero", 0x00000000, 0, 0},
	{"negative zero", 0x80000000, 0, 0},
	{"smallest subnormal", 0x00000001, 0, 0},
	{"negative subnormal", 0x80000001, 0, 0},
	{"0.5", 0x3f000000, 0, 0},
	{"-0.5", 0xbf000000, 0, 0},
	{"below 1", 0x3f7fffff, 0, 0},
	{"1", 0x3f800000, 1, 1},
	{"1.75", 0x3fe00000, 1, 1},
	{"-1", 0xbf800000, 0, 0xffffffffffffffff},
	{"-1.75", 0xbfe00000, 0, 0xffffffffffffffff},
	{"-2.5", 0xc0200000, 0, 0xfffffffffffffffe},
	{"16777215", 0x4b7fffff, 16777215, 16777215},
	{"below 2^32", 0x4f7fffff, 0xffffff00, 0xffffff00},
	{"2^32", 0x4f800000, 1 << 32, 1 << 32},
	{"-2^32", 0xcf800000, 0, 0xffffffff00000000},
	{"below 2^63", 0x5effffff, 0x7fffff8000000000, 0x7fffff8000000000},
	{"2^63", 0x5f000000, 1 << 63, 0x7fffffffffffffff},
	{"above 2^63", 0x5f000001, 0x8000010000000000, 0x7fffffffffffffff},
	{"above -2^63", 0xdeffffff, 0, 0x8000008000000000},
	{"-2^63", 0xdf000000, 0, 1 << 63},
	{"below -2^63", 0xdf000001, 0, 1 << 63},
	{"below 2^64", 0x5f7fffff, 0xffffff0000000000, 0x7fffffffffffffff},
	{"2^64", 0x5f800000, 0xffffffffffffffff, 0x7fffffffffffffff},
	{"-2^64", 0xdf800000, 0, 1 << 63},
	{"largest finite", 0x7f7fffff, 0xffffffffffffffff, 0x7fffffffffffffff},
	{"negative largest finite", 0xff7fffff, 0, 1 << 63},
	{"infinity", 0x7f800000, 0xffffffffffffffff, 0x7fffffffffffffff},
	{"negative infinity", 0xff800000, 0, 1 << 63},
	{"quiet NaN", 0x7fc00000, 1 << 63, 1 << 63},
	{"negative quiet NaN", 0xffc00000, 1 << 63, 1 << 63},
	{"signalling NaN", 0x7fa00000, 1 << 63, 1 << 63},
	{"NaN with every payload bit", 0x7fffffff, 1 << 63, 1 << 63},
	{"NaN with the lowest payload bit", 0xff800001, 1 << 63, 1 << 63},
}

func TestF2I64(t *testing.T) {
	for _, tt := range f2i64Cases {
		t.Run(tt.name, func(t *testing.T) {
			if got := f2i64(tt.bits, false); got != tt.u {
				t.Errorf("unsigned: f2i64(%#08x) = %#x, want %#x", tt.bits, got, tt.u)
			}
			if got := f2i64(tt.bits, true); got != tt.s {
				t.Errorf("signed: f2i64(%#08x) = %#x, want %#x", tt.bits, got, tt.s)
			}
		})
	}
}
