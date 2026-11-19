package tcgen05

import (
	"encoding/binary"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// The want words below are computed by hand from PTX ISA 9.4 section
// 9.7.18.4.2, Tables 51 (tf32, f16, f8f6f4, i8, ti16), 52 (mxf8f6f4), and
// 53 (mxf4, mxf4nvf4).
func TestInstDescEncode(t *testing.T) {
	tests := []struct {
		name string
		desc InstDesc
		want uint32
	}{
		{
			// dtype F32 1<<4 = 0x10, atype TF32 2<<7 = 0x100, btype 2<<10 = 0x800,
			// N>>3 = 16 <<17 = 0x200000, M>>4 = 8 <<24 = 0x08000000.
			name: "tf32_m128_n128",
			desc: InstDesc{Kind: KindTF32, DType: ElemF32, AType: ElemTF32, BType: ElemTF32, M: 128, N: 128, K: 8},
			want: 0x08200910,
		},
		{
			// tf32_m128_n128 | sparse 1<<2 = 0x4 | selector 2.
			name: "tf32_sparse_selector2",
			desc: InstDesc{Kind: KindTF32, Sparse: true, SparsitySelector: 2, DType: ElemF32, AType: ElemTF32, BType: ElemTF32, M: 128, N: 128, K: 16},
			want: 0x08200916,
		},
		{
			// dtype F32 0x10, atype BF16 1<<7 = 0x80, btype BF16 1<<10 = 0x400,
			// N>>3 = 32 <<17 = 0x400000, M>>4 = 8 <<24 = 0x08000000.
			name: "f16_bf16_m128_n256",
			desc: InstDesc{Kind: KindF16, DType: ElemF32, AType: ElemBF16, BType: ElemBF16, M: 128, N: 256, K: 16},
			want: 0x08400490,
		},
		{
			// dtype F16 0, atype/btype F16 0, negate A 1<<13 = 0x2000,
			// transpose B 1<<16 = 0x10000, N>>3 = 8 <<17 = 0x100000,
			// M>>4 = 4 <<24 = 0x04000000, max shift 32 → 3<<30 = 0xc0000000.
			name: "f16_negA_transB_shift32",
			desc: InstDesc{Kind: KindF16, DType: ElemF16, AType: ElemF16, BType: ElemF16, NegateA: true, TransposeB: true, M: 64, N: 64, K: 16, MaxShift: 32},
			want: 0xc4112000,
		},
		{
			// dtype F32 0x10, atype E4M3 0, btype E2M1 5<<10 = 0x1400,
			// N 0x200000, M 0x08000000, K=64 dense 1<<29 = 0x20000000.
			name: "f8f6f4_e4m3_e2m1_k64",
			desc: InstDesc{Kind: KindF8F6F4, DType: ElemF32, AType: ElemE4M3, BType: ElemE2M1, M: 128, N: 128, K: 64},
			want: 0x28201410,
		},
		{
			// saturate 1<<3 = 0x8, dtype S32 2<<4 = 0x20, atype S8 1<<7 = 0x80,
			// btype S8 1<<10 = 0x400, N>>3 = 8 <<17 = 0x100000, M 0x08000000.
			name: "i8_s8_saturate",
			desc: InstDesc{Kind: KindI8, Saturate: true, DType: ElemS32, AType: ElemS8, BType: ElemS8, M: 128, N: 64},
			want: 0x081004a8,
		},
		{
			// dtype S32 0x20, atype S1Z4M11 3<<7 = 0x180, btype 3<<10 = 0xc00,
			// N 0x200000, M 0x08000000.
			name: "ti16_m128_n128",
			desc: InstDesc{Kind: KindTI16, DType: ElemS32, AType: ElemS1Z4M11, BType: ElemS1Z4M11, M: 128, N: 128},
			want: 0x08200da0,
		},
		{
			// atype/btype E4M3 0, N 0x200000, scale UE8M0 1<<23 = 0x800000,
			// M>>7 = 1 <<27 = 0x08000000, K=32 dense → bit 31 clear.
			name: "mxf8f6f4_e4m3_ue8m0",
			desc: InstDesc{Kind: KindMXF8F6F4, AType: ElemE4M3, BType: ElemE4M3, M: 128, N: 128, K: 32, ScaleType: ScaleUE8M0},
			want: 0x08a00000,
		},
		{
			// sparse 0x4, atype E5M2 1<<7 = 0x80, btype E2M3 3<<10 = 0xc00,
			// N 0x200000, scale 0x800000, A SF 128 lane 1<<26 = 0x04000000,
			// M 0x08000000, sparse K=128 → bit 31 = 0x80000000.
			name: "mxf8f6f4_sparse_k128_128lane",
			desc: InstDesc{Kind: KindMXF8F6F4, Sparse: true, AType: ElemE5M2, BType: ElemE2M3, M: 128, N: 128, K: 128, ScaleType: ScaleUE8M0, ScaleA128Lane: true},
			want: 0x8ca00c84,
		},
		{
			// atype E2M1 1<<7 = 0x80, btype E2M1 1<<10 = 0x400, N 0x200000,
			// scale UE4M3 0, M>>7 = 1 <<27 = 0x08000000, K=64 → code 0.
			name: "mxf4nvf4_ue4m3_k64",
			desc: InstDesc{Kind: KindMXF4NVF4, AType: ElemE2M1, BType: ElemE2M1, M: 128, N: 128, K: 64, ScaleType: ScaleUE4M3},
			want: 0x08200480,
		},
		{
			// K=96 → code 1: bit 3 (upper) clear, bit 31 (lower) set.
			name: "mxf4nvf4_ue4m3_k96",
			desc: InstDesc{Kind: KindMXF4NVF4, AType: ElemE2M1, BType: ElemE2M1, M: 128, N: 128, K: 96, ScaleType: ScaleUE4M3},
			want: 0x88200480,
		},
		{
			// K=128 → code 2: bit 3 (upper) set, bit 31 (lower) clear.
			name: "mxf4nvf4_ue4m3_k128",
			desc: InstDesc{Kind: KindMXF4NVF4, AType: ElemE2M1, BType: ElemE2M1, M: 128, N: 128, K: 128, ScaleType: ScaleUE4M3},
			want: 0x08200488,
		},
		{
			// sparse 0x4, atype 0x80, btype 0x400, sparsity version v1 1<<12 = 0x1000,
			// N 0x200000, scale UE4M3 0, M 0x08000000, sparse K=128 → code 0.
			name: "mxf4nvf4_sparse_v1",
			desc: InstDesc{Kind: KindMXF4NVF4, Sparse: true, SparsityVersion: 1, AType: ElemE2M1, BType: ElemE2M1, M: 128, N: 128, K: 128, ScaleType: ScaleUE4M3},
			want: 0x08201484,
		},
		{
			// B SF ID 2<<4 = 0x20, atype 0x80, btype 0x400, N>>3 = 32 <<17 = 0x400000,
			// scale UE8M0 1<<23 = 0x800000, M>>7 = 2 <<27 = 0x10000000,
			// A SF ID 2<<29 = 0x40000000.
			name: "mxf4_m256_n256_sfid2",
			desc: InstDesc{Kind: KindMXF4, AType: ElemE2M1, BType: ElemE2M1, M: 256, N: 256, K: 64, ScaleType: ScaleUE8M0, ScaleAID: 2, ScaleBID: 2},
			want: 0x50c004a0,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := tt.desc.Encode()
			if err != nil {
				t.Fatalf("Encode() error: %v", err)
			}
			if got != tt.want {
				t.Fatalf("Encode() = 0x%08x, want 0x%08x", got, tt.want)
			}
			dec, err := DecodeInstDesc(tt.desc.Kind, got)
			if err != nil {
				t.Fatalf("DecodeInstDesc(%v, 0x%08x) error: %v", tt.desc.Kind, got, err)
			}
			if dec != tt.desc {
				t.Fatalf("DecodeInstDesc(%v, 0x%08x) = %+v, want %+v", tt.desc.Kind, got, dec, tt.desc)
			}
		})
	}
}

func TestInstDescEncodeRejects(t *testing.T) {
	tf32 := InstDesc{Kind: KindTF32, DType: ElemF32, AType: ElemTF32, BType: ElemTF32, M: 128, N: 128, K: 8}
	nvf4 := InstDesc{Kind: KindMXF4NVF4, AType: ElemE2M1, BType: ElemE2M1, M: 128, N: 128, K: 64, ScaleType: ScaleUE4M3}
	i8 := InstDesc{Kind: KindI8, DType: ElemS32, AType: ElemS8, BType: ElemS8, M: 128, N: 128}
	tests := []struct {
		name string
		edit func(d *InstDesc)
		base InstDesc
		want string
	}{
		{"no kind", func(d *InstDesc) { d.Kind = 0 }, tf32, "invalid kind"},
		{"f16 atype e4m3", func(d *InstDesc) { d.Kind, d.K, d.AType = KindF16, 16, ElemE4M3 }, tf32, "atype e4m3"},
		{"tf32 dtype f16", func(d *InstDesc) { d.DType = ElemF16 }, tf32, "dtype f16"},
		{"tf32 M 8", func(d *InstDesc) { d.M = 8 }, tf32, "M 8"},
		{"tf32 M 512", func(d *InstDesc) { d.M = 512 }, tf32, "M 512"},
		{"N 4", func(d *InstDesc) { d.N = 4 }, tf32, "N 4"},
		{"N 512", func(d *InstDesc) { d.N = 512 }, tf32, "N 512"},
		{"tf32 dense K 16", func(d *InstDesc) { d.K = 16 }, tf32, "K 16"},
		{"f8f6f4 sparse K 128", func(d *InstDesc) {
			d.Kind, d.AType, d.BType, d.Sparse, d.K = KindF8F6F4, ElemE4M3, ElemE4M3, true, 128
		}, tf32, "K 128"},
		{"dense selector", func(d *InstDesc) { d.SparsitySelector = 1 }, tf32, "dense"},
		{"tf32 sparsity version", func(d *InstDesc) { d.Sparse, d.K, d.SparsityVersion = true, 16, 1 }, tf32, "sparsity version"},
		{"tf32 saturate", func(d *InstDesc) { d.Saturate = true }, tf32, "saturate"},
		{"tf32 max shift 4", func(d *InstDesc) { d.MaxShift = 4 }, tf32, "max shift"},
		{"tf32 scale type", func(d *InstDesc) { d.ScaleType = ScaleUE8M0 }, tf32, "scale"},
		{"i8 K", func(d *InstDesc) { d.K = 32 }, i8, "no K field"},
		{"i8 negate", func(d *InstDesc) { d.NegateB = true }, i8, "negate"},
		{"ti16 transpose", func(d *InstDesc) {
			d.Kind, d.AType, d.BType, d.TransposeA = KindTI16, ElemS1Z4M11, ElemS1Z4M11, true
		}, i8, "transpose"},
		{"mxf4nvf4 M 64", func(d *InstDesc) { d.M = 64 }, nvf4, "M 64"},
		{"mxf4nvf4 dtype", func(d *InstDesc) { d.DType = ElemF32 }, nvf4, "dtype"},
		{"mxf4nvf4 atype e4m3", func(d *InstDesc) { d.AType = ElemE4M3 }, nvf4, "atype e4m3"},
		{"mxf4nvf4 transpose A", func(d *InstDesc) { d.TransposeA = true }, nvf4, "transpose A"},
		{"mxf4nvf4 no scale type", func(d *InstDesc) { d.ScaleType = 0 }, nvf4, "scale type"},
		{"mxf4nvf4 scale id 1", func(d *InstDesc) { d.ScaleAID = 1 }, nvf4, "0 or 2"},
		{"mxf4nvf4 sparse K 256", func(d *InstDesc) { d.Sparse, d.K = true, 256 }, nvf4, "K 256"},
		{"mxf4 ue4m3", func(d *InstDesc) { d.Kind = KindMXF4 }, nvf4, "scale type ue4m3"},
		{"mxf8f6f4 sparsity version", func(d *InstDesc) {
			d.Kind, d.AType, d.BType, d.K, d.ScaleType, d.Sparse, d.SparsityVersion = KindMXF8F6F4, ElemE4M3, ElemE4M3, 64, ScaleUE8M0, true, 1
		}, nvf4, "sparsity version"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			d := tt.base
			tt.edit(&d)
			w, err := d.Encode()
			if err == nil {
				t.Fatalf("Encode(%+v) = 0x%08x, want error", d, w)
			}
			if !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("Encode(%+v) error %q, want it to mention %q", d, err, tt.want)
			}
			if d.Validate() == nil {
				t.Fatalf("Validate(%+v) = nil, want error", d)
			}
		})
	}
}

func TestDecodeInstDescRejects(t *testing.T) {
	tests := []struct {
		name string
		kind Kind
		w    uint32
	}{
		{"tf32 reserved bit 6", KindTF32, 0x08200910 | 1<<6},
		{"tf32 reserved bit 23", KindTF32, 0x08200910 | 1<<23},
		{"f16 dtype code 3", KindF16, 0x08400490 | 3<<4},
		{"tf32 atype f16", KindTF32, 0x08200810},
		{"mxf8f6f4 reserved bit 24", KindMXF8F6F4, 0x08a00000 | 1<<24},
		{"mxf4nvf4 scale code 3", KindMXF4NVF4, 0x08200480 | 3<<23},
		{"mxf4nvf4 K code 3", KindMXF4NVF4, 0x08200480 | 1<<3 | 1<<31},
		{"invalid kind", 0, 0x08200910},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if d, err := DecodeInstDesc(tt.kind, tt.w); err == nil {
				t.Fatalf("DecodeInstDesc(%v, 0x%08x) = %+v, want error", tt.kind, tt.w, d)
			}
		})
	}
}

func TestInstDescValidateForTarget(t *testing.T) {
	f8k64 := InstDesc{Kind: KindF8F6F4, DType: ElemF32, AType: ElemE4M3, BType: ElemE4M3, M: 128, N: 128, K: 64}
	nvf4 := InstDesc{Kind: KindMXF4NVF4, AType: ElemE2M1, BType: ElemE2M1, M: 128, N: 128, K: 64, ScaleType: ScaleUE4M3}
	sparseV0 := nvf4
	sparseV0.Sparse, sparseV0.K = true, 128
	sparseV1 := sparseV0
	sparseV1.SparsityVersion = 1
	ue5m3 := nvf4
	ue5m3.ScaleType = ScaleUE5M3
	k128 := nvf4
	k128.K = 128
	lane128 := InstDesc{Kind: KindMXF8F6F4, AType: ElemE4M3, BType: ElemE4M3, M: 128, N: 128, K: 32, ScaleType: ScaleUE8M0, ScaleA128Lane: true}
	tf32Sparse := InstDesc{Kind: KindTF32, Sparse: true, DType: ElemF32, AType: ElemTF32, BType: ElemTF32, M: 128, N: 128, K: 16}

	tests := []struct {
		name   string
		desc   InstDesc
		target string
		ok     bool
	}{
		{"nvf4 dense sm_100a", nvf4, "sm_100a", true},
		{"f8f6f4 K64 sm_100a", f8k64, "sm_100a", false},
		{"f8f6f4 K64 sm_107a", f8k64, "sm_107a", true},
		{"mxf4nvf4 K128 sm_103a", k128, "sm_103a", false},
		{"mxf4nvf4 K128 sm_107f", k128, "sm_107f", true},
		{"mxf8f6f4 128 lane sm_103a", lane128, "sm_103a", false},
		{"mxf8f6f4 128 lane sm_107a", lane128, "sm_107a", true},
		{"ue5m3 sm_103a", ue5m3, "sm_103a", false},
		{"ue5m3 sm_107a", ue5m3, "sm_107a", true},
		{"sparse v0 sm_100a", sparseV0, "sm_100a", true},
		{"sparse v0 sm_110a", sparseV0, "sm_110a", true},
		{"sparse v0 sm_107a", sparseV0, "sm_107a", false},
		{"sparse v1 sm_107a", sparseV1, "sm_107a", true},
		{"sparse v1 sm_103a", sparseV1, "sm_103a", false},
		{"tf32 sparse sm_107a", tf32Sparse, "sm_107a", true},
		{"unknown target", nvf4, "sm_90a", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.desc.ValidateForTarget(tt.target)
			if (err == nil) != tt.ok {
				t.Fatalf("ValidateForTarget(%s) = %v, want ok=%v", tt.target, err, tt.ok)
			}
		})
	}
}

// sharedDescKnownAnswer holds hand-computed PTX ISA 9.4 section 9.7.18.4.1
// known-answer vectors (computed directly from the PTX bit table, not from Encode).
var sharedDescKnownAnswers = []struct {
	name string
	desc SharedDesc
	want uint64
}{
	{
		// All fields zero except fixed 0b001 at bits 46..48 (1<<46 = 0x0000400000000000).
		name: "zero_none",
		desc: SharedDesc{Swizzle: SwizzleNone},
		want: 0x0000400000000000,
	},
	{
		// BaseAddr 0x0400 >> 4 = 0x40 (bits 0..13),
		// LBO 0x80 >> 4 = 0x08 << 16 = 0x00080000,
		// SBO 0x400 >> 4 = 0x40 << 32 = 0x0000004000000000,
		// fixed 0b001 at 46..48 = 0x0000400000000000,
		// Swizzle128B = 2 (0b010) << 61 = 0x4000000000000000.
		name: "swizzle_128b",
		desc: SharedDesc{
			BaseAddr:          0x0400,
			LeadingByteOffset: 128,
			StrideByteOffset:  1024,
			Swizzle:           Swizzle128B,
		},
		want: 0x4000404000080040,
	},
	{
		// BaseAddr 0x1000 >> 4 = 0x100,
		// LBO 0x100 >> 4 = 0x10 << 16 = 0x00100000,
		// SBO 0x800 >> 4 = 0x80 << 32 = 0x0000008000000000,
		// fixed 0b001 at 46..48 = 0x0000400000000000,
		// BaseOffset 5 (0b101) << 49 = 0x000a000000000000,
		// Swizzle128B32B = 1 (0b001) << 61 = 0x2000000000000000.
		name: "swizzle_128b_32b_atom_base_offset",
		desc: SharedDesc{
			BaseAddr:          0x1000,
			LeadingByteOffset: 256,
			StrideByteOffset:  2048,
			BaseOffset:        5,
			Swizzle:           Swizzle128B32B,
		},
		want: 0x200a408000100100,
	},
	{
		// LBO 0x40010 >> 4 = 0x4001 << 16 = 0x40010000 (uses bit 30 in absolute mode),
		// SBO 0x200 >> 4 = 0x20 << 32 = 0x0000002000000000,
		// fixed 0b001 at 46..48 = 0x0000400000000000,
		// BaseOffset 7 (0b111) << 49 = 0x000e000000000000,
		// LBOMode 1 << 52 = 0x0010000000000000,
		// LUTB 1 << 53 = 0x0020000000000000,
		// Swizzle64B = 4 (0b100) << 61 = 0x8000000000000000.
		name: "swizzle_64b_abs_lbo_lutb",
		desc: SharedDesc{
			BaseAddr:          0,
			LeadingByteOffset: 0x40010,
			StrideByteOffset:  0x200,
			BaseOffset:        7,
			LBOMode:           true,
			LUTB:              true,
			Swizzle:           Swizzle64B,
		},
		want: 0x803e402040010000,
	},
	{
		// Max 14-bit address/LBO/SBO (0x3fff0 >> 4 = 0x3fff each),
		// fixed 0b001 at 46..48 -> 0x4000 | 0x3fff = 0x7fff in bits 32..47,
		// Swizzle32B = 6 (0b110) << 61 = 0xc000000000000000.
		name: "swizzle_32b_max_14bit",
		desc: SharedDesc{
			BaseAddr:          0x3fff0,
			LeadingByteOffset: 0x3fff0,
			StrideByteOffset:  0x3fff0,
			Swizzle:           Swizzle32B,
		},
		want: 0xc0007fff3fff3fff,
	},
}

// encodeSharedDescWGMMAMutant preserves the buggy wgmma-layout encoder
// (PTX 9.7.17.5.1: 2-bit swizzle at bits 62..63, no version bits at 46..48)
// as a test-only mutant that must fail both the known-answer vectors and the
// hostemu umma.h cross-check.
func encodeSharedDescWGMMAMutant(d SharedDesc) uint64 {
	var swCode uint64
	switch d.Swizzle {
	case Swizzle128B:
		swCode = 1
	case Swizzle64B:
		swCode = 2
	case Swizzle32B:
		swCode = 3
	default:
		swCode = 0
	}
	base := uint64((d.BaseAddr & 0x3ffff) >> 4)
	lbo := uint64((d.LeadingByteOffset & 0x3ffff) >> 4)
	sbo := uint64((d.StrideByteOffset & 0x3ffff) >> 4)
	return base | (lbo << 16) | (sbo << 32) | (swCode << 62)
}

func TestSharedDescKnownAnswerVectors(t *testing.T) {
	for _, tc := range sharedDescKnownAnswers {
		t.Run(tc.name, func(t *testing.T) {
			enc, err := tc.desc.Encode()
			if err != nil {
				t.Fatalf("Encode() error = %v", err)
			}
			if enc != tc.want {
				t.Fatalf("Encode() = 0x%016x, want 0x%016x", enc, tc.want)
			}
			got, err := DecodeSharedDesc(tc.want)
			if err != nil {
				t.Fatalf("DecodeSharedDesc(0x%016x) error = %v", tc.want, err)
			}
			if got != tc.desc {
				t.Fatalf("DecodeSharedDesc(0x%016x) = %+v, want %+v", tc.want, got, tc.desc)
			}
		})
	}
}

func TestSharedDescWGMMAMutantFailsKnownAnswer(t *testing.T) {
	for _, tc := range sharedDescKnownAnswers {
		t.Run(tc.name, func(t *testing.T) {
			mut := encodeSharedDescWGMMAMutant(tc.desc)
			if mut == tc.want {
				t.Fatalf("wgmma mutant unexpectedly matched known-answer vector 0x%016x", tc.want)
			}
			if _, err := DecodeSharedDesc(mut); err == nil {
				t.Fatalf("DecodeSharedDesc accepted wgmma mutant word 0x%016x", mut)
			}
		})
	}
}

func TestSharedDescRoundTrip(t *testing.T) {
	tests := []struct {
		name string
		desc SharedDesc
	}{
		{
			name: "no_swizzle",
			desc: SharedDesc{
				BaseAddr:          0x0100,
				LeadingByteOffset: 128,
				StrideByteOffset:  1024,
				Swizzle:           SwizzleNone,
			},
		},
		{
			name: "swizzle_32b",
			desc: SharedDesc{
				BaseAddr:          0x0400,
				LeadingByteOffset: 32,
				StrideByteOffset:  256,
				BaseOffset:        2,
				Swizzle:           Swizzle32B,
			},
		},
		{
			name: "swizzle_64b",
			desc: SharedDesc{
				BaseAddr:          0x2000,
				LeadingByteOffset: 64,
				StrideByteOffset:  512,
				BaseOffset:        4,
				LUTB:              true,
				Swizzle:           Swizzle64B,
			},
		},
		{
			name: "swizzle_128b",
			desc: SharedDesc{
				BaseAddr:          0x8000,
				LeadingByteOffset: 128,
				StrideByteOffset:  2048,
				Swizzle:           Swizzle128B,
			},
		},
		{
			name: "swizzle_128b_32b_atom_abs_lbo",
			desc: SharedDesc{
				BaseAddr:          0x1200,
				LeadingByteOffset: 0x7fff0,
				StrideByteOffset:  4096,
				BaseOffset:        7,
				LBOMode:           true,
				LUTB:              true,
				Swizzle:           Swizzle128B32B,
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			enc, err := tc.desc.Encode()
			if err != nil {
				t.Fatalf("Encode() error = %v", err)
			}
			got, err := DecodeSharedDesc(enc)
			if err != nil {
				t.Fatalf("DecodeSharedDesc(0x%016x) error = %v", enc, err)
			}
			if got != tc.desc {
				t.Fatalf("DecodeSharedDesc(Encode()) = %+v, want %+v (encoded 0x%016x)", got, tc.desc, enc)
			}
		})
	}
}

func TestSharedDescDecodeRejectsInvalid(t *testing.T) {
	validBase := uint64(1) << 46 // fixed 0b001 at bits 46..48

	// Invalid 3-bit swizzle modes (3, 5, 7).
	for _, swCode := range []uint64{3, 5, 7} {
		t.Run(fmt.Sprintf("invalid_swizzle_%d", swCode), func(t *testing.T) {
			w := validBase | (swCode << 61)
			if _, err := DecodeSharedDesc(w); err == nil {
				t.Fatalf("DecodeSharedDesc(0x%016x) succeeded for invalid swizzle mode %d", w, swCode)
			}
		})
	}

	// Missing or wrong version bits at 46..48 (anything != 0b001).
	for ver := uint64(0); ver < 8; ver++ {
		if ver == 1 {
			continue
		}
		t.Run(fmt.Sprintf("bad_version_%03b", ver), func(t *testing.T) {
			w := ver << 46
			if _, err := DecodeSharedDesc(w); err == nil {
				t.Fatalf("DecodeSharedDesc(0x%016x) succeeded for version 0b%03b", w, ver)
			}
		})
	}

	// Nonzero fixed zero bits (14, 15, 30 when LBOMode=false, 31, 54..60).
	for _, bit := range []uint{14, 15, 30, 31, 54, 55, 56, 57, 58, 59, 60} {
		t.Run(fmt.Sprintf("fixed_zero_bit_%d", bit), func(t *testing.T) {
			w := validBase | (uint64(1) << bit)
			if _, err := DecodeSharedDesc(w); err == nil {
				t.Fatalf("DecodeSharedDesc(0x%016x) succeeded with fixed-zero bit %d set", w, bit)
			}
		})
	}

	// Bit 30 IS valid when LBOMode (bit 52) is set.
	t.Run("bit_30_valid_with_lbo_mode", func(t *testing.T) {
		w := validBase | (uint64(1) << 30) | (uint64(1) << 52)
		got, err := DecodeSharedDesc(w)
		if err != nil {
			t.Fatalf("DecodeSharedDesc(0x%016x) error = %v", w, err)
		}
		if !got.LBOMode || got.LeadingByteOffset != 0x40000 {
			t.Fatalf("got %+v, want LBOMode=true LeadingByteOffset=0x40000", got)
		}
	})
}

func TestSharedDescEncodeRejectsInvalid(t *testing.T) {
	tests := []struct {
		name string
		desc SharedDesc
	}{
		{"unaligned_base", SharedDesc{BaseAddr: 8}},
		{"overflow_base", SharedDesc{BaseAddr: 0x40000}},
		{"unaligned_lbo", SharedDesc{LeadingByteOffset: 4}},
		{"overflow_lbo_relative", SharedDesc{LeadingByteOffset: 0x40000}},
		{"overflow_lbo_absolute", SharedDesc{LeadingByteOffset: 0x80000, LBOMode: true}},
		{"unaligned_sbo", SharedDesc{StrideByteOffset: 12}},
		{"overflow_sbo", SharedDesc{StrideByteOffset: 0x40000}},
		{"overflow_base_offset", SharedDesc{BaseOffset: 8}},
		{"invalid_swizzle", SharedDesc{Swizzle: Swizzle(99)}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if w, err := tc.desc.Encode(); err == nil {
				t.Fatalf("Encode(%+v) = 0x%016x, nil; want error", tc.desc, w)
			}
		})
	}
}

// TestSharedDescHostEmuUMMA cross-checks Go SharedDesc.Encode against
// nvidia/x/nn/hostemu/umma.h's eg_umma_decode_sdesc, and verifies that the
// old wgmma-layout mutant is rejected by umma.h.
func TestSharedDescHostEmuUMMA(t *testing.T) {
	if _, err := hostemu.Compiler(); err != nil {
		t.Skip(err)
	}

	const probeSrc = `
#include "umma.h"

__global__ void sdesc_probe(uint64_t desc, int kbytes, uint32_t* out) {
    if (threadIdx.x == 0) {
        eg_umma_operand o = eg_umma_decode_sdesc(desc, kbytes, "sdesc_probe");
        out[0] = o.start;
        out[1] = o.lbo;
        out[2] = o.sbo;
        out[3] = o.swizzle128 ? 1u : 0u;
    }
}
`
	cases := []struct {
		name    string
		desc    SharedDesc
		wantSw  uint32
	}{
		{
			name: "swizzle_none",
			desc: SharedDesc{
				BaseAddr:          0x0100,
				LeadingByteOffset: 128,
				StrideByteOffset:  512,
				Swizzle:           SwizzleNone,
			},
			wantSw: 0,
		},
		{
			name: "swizzle_128b",
			desc: SharedDesc{
				BaseAddr:          0x0400,
				LeadingByteOffset: 128,
				StrideByteOffset:  1024,
				Swizzle:           Swizzle128B,
			},
			wantSw: 1,
		},
	}

	for _, tc := range cases {
		t.Run("accept_"+tc.name, func(t *testing.T) {
			word, err := tc.desc.Encode()
			if err != nil {
				t.Fatalf("Encode() error = %v", err)
			}
			res, err := hostemu.Run(t.Context(), t.TempDir(), hostemu.Program{
				Source: probeSrc,
				Launch: fmt.Sprintf("eg_emu_launch(dim3(1), dim3(1), 4096, sdesc_probe, %#xull, 32, out)", word),
				Buffers: []hostemu.Buffer{
					{Name: "out", CType: "uint32_t", Data: hostemu.Poison(16)},
				},
			})
			if errors.Is(err, hostemu.ErrNoCompiler) {
				t.Skip(err)
			}
			if err != nil {
				t.Fatalf("umma.h rejected valid Go SharedDesc 0x%016x: %v", word, err)
			}
			out := res["out"]
			gotStart := binary.LittleEndian.Uint32(out[0:4])
			gotLBO := binary.LittleEndian.Uint32(out[4:8])
			gotSBO := binary.LittleEndian.Uint32(out[8:12])
			gotSw := binary.LittleEndian.Uint32(out[12:16])
			if gotStart != tc.desc.BaseAddr || gotLBO != tc.desc.LeadingByteOffset || gotSBO != tc.desc.StrideByteOffset || gotSw != tc.wantSw {
				t.Fatalf("umma.h decoded (%#x, %d, %d, sw128=%d), want (%#x, %d, %d, sw128=%d)",
					gotStart, gotLBO, gotSBO, gotSw,
					tc.desc.BaseAddr, tc.desc.LeadingByteOffset, tc.desc.StrideByteOffset, tc.wantSw)
			}
		})

		t.Run("mutant_rejected_"+tc.name, func(t *testing.T) {
			mutWord := encodeSharedDescWGMMAMutant(tc.desc)
			_, err := hostemu.Run(t.Context(), t.TempDir(), hostemu.Program{
				Source: probeSrc,
				Launch: fmt.Sprintf("eg_emu_launch(dim3(1), dim3(1), 4096, sdesc_probe, %#xull, 32, out)", mutWord),
				Buffers: []hostemu.Buffer{
					{Name: "out", CType: "uint32_t", Data: hostemu.Poison(16)},
				},
			})
			if errors.Is(err, hostemu.ErrNoCompiler) {
				t.Skip(err)
			}
			if err == nil {
				t.Fatalf("umma.h unexpectedly accepted wgmma mutant 0x%016x", mutWord)
			}
			if !strings.Contains(err.Error(), "shared descriptor version 0, want 1") {
				t.Fatalf("umma.h rejected wgmma mutant 0x%016x with unexpected error: %v", mutWord, err)
			}
		})
	}
}

func TestTMEMAddrRoundTrip(t *testing.T) {
	for _, addr := range []TMEMAddr{
		{Row: 0, Col: 0},
		{Row: 32, Col: 64},
		{Row: 96, Col: 128},
		{Row: 127, Col: 511},
	} {
		enc := addr.Encode()
		if want := (uint32(addr.Row) << 16) | uint32(addr.Col); enc != want {
			t.Fatalf("TMEMAddr%+v.Encode() = 0x%08x, want 0x%08x", addr, enc, want)
		}
		got := DecodeTMEMAddr(enc)
		if got != addr {
			t.Fatalf("DecodeTMEMAddr(0x%08x) = %+v, want %+v", enc, got, addr)
		}
	}
}
