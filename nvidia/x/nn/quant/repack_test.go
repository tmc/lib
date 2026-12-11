// SPDX-License-Identifier: Apache-2.0

package quant

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"math"
	"strings"
	"testing"
)

func TestBoxDescriptorAlignment(t *testing.T) {
	tests := []struct {
		name    string
		desc    BoxDescriptor
		arch    string
		wantErr string
	}{
		{
			name: "valid sm_121a 2d box",
			desc: BoxDescriptor{
				Rank:           2,
				DataType:       TypeFloat16,
				GlobalAddress:  0x1000,
				GlobalDims:     [3]uint64{64, 64, 1},
				GlobalStrides:  [3]int64{128, 0, 0},
				BoxDims:        [3]uint32{64, 32, 1}, // 64 * 2 bytes = 128 bytes
				ElementStrides: [3]uint32{1, 1, 1},
				Swizzle:        SwizzleNone,
			},
			arch:    ArchSM121a,
			wantErr: "",
		},
		{
			name: "unaligned global address",
			desc: BoxDescriptor{
				Rank:           2,
				DataType:       TypeFloat16,
				GlobalAddress:  0x1008, // Not 16-byte aligned (offset 8)
				GlobalDims:     [3]uint64{64, 64, 1},
				GlobalStrides:  [3]int64{128, 0, 0},
				BoxDims:        [3]uint32{64, 32, 1},
				ElementStrides: [3]uint32{1, 1, 1},
			},
			arch:    ArchSM121a,
			wantErr: "not 16-byte aligned",
		},
		{
			name: "host box width is not a hardware limit",
			desc: BoxDescriptor{
				Rank:           2,
				DataType:       TypeFloat32,
				GlobalAddress:  0x2000,
				GlobalDims:     [3]uint64{64, 64, 1},
				GlobalStrides:  [3]int64{256, 0, 0},
				BoxDims:        [3]uint32{64, 32, 1}, // 256 host bytes, no hardware claim
				ElementStrides: [3]uint32{1, 1, 1},
			},
			arch:    ArchSM121a,
			wantErr: "",
		},
		{
			name: "box width 256 bytes permitted on sm_100a unswizzled",
			desc: BoxDescriptor{
				Rank:           2,
				DataType:       TypeFloat32,
				GlobalAddress:  0x2000,
				GlobalDims:     [3]uint64{64, 64, 1},
				GlobalStrides:  [3]int64{256, 0, 0},
				BoxDims:        [3]uint32{64, 32, 1}, // 256 bytes
				ElementStrides: [3]uint32{1, 1, 1},
				Swizzle:        SwizzleNone,
			},
			arch:    ArchSM100a,
			wantErr: "",
		},
		{
			name: "known host swizzle metadata on sm_121a",
			desc: BoxDescriptor{
				Rank:           2,
				DataType:       TypeFloat16,
				GlobalAddress:  0x1000,
				GlobalDims:     [3]uint64{64, 64, 1},
				GlobalStrides:  [3]int64{128, 0, 0},
				BoxDims:        [3]uint32{64, 32, 1},
				ElementStrides: [3]uint32{1, 1, 1},
				Swizzle:        Swizzle128BAtom32B,
			},
			arch:    ArchSM121a,
			wantErr: "",
		},
		{
			name: "known host swizzle metadata on sm_100a",
			desc: BoxDescriptor{
				Rank:           2,
				DataType:       TypeFloat16,
				GlobalAddress:  0x1000,
				GlobalDims:     [3]uint64{64, 64, 1},
				GlobalStrides:  [3]int64{128, 0, 0},
				BoxDims:        [3]uint32{64, 32, 1},
				ElementStrides: [3]uint32{1, 1, 1},
				Swizzle:        Swizzle128BAtom32B,
			},
			arch:    ArchSM100a,
			wantErr: "",
		},
		{
			name: "unaligned row stride",
			desc: BoxDescriptor{
				Rank:           2,
				DataType:       TypeFloat16,
				GlobalAddress:  0x1000,
				GlobalDims:     [3]uint64{64, 64, 1},
				GlobalStrides:  [3]int64{130, 0, 0}, // 130 not divisible by 16
				BoxDims:        [3]uint32{64, 32, 1},
				ElementStrides: [3]uint32{1, 1, 1},
			},
			arch:    ArchSM121a,
			wantErr: "row stride 130 must be multiple of 16 bytes",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.desc.Validate(tt.arch)
			if tt.wantErr == "" {
				if err != nil {
					t.Fatalf("unexpected error: %v", err)
				}
			} else {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("got error %v, want substring %q", err, tt.wantErr)
				}
			}
		})
	}
}

func TestLayoutTransformerMultiSM(t *testing.T) {
	for _, arch := range []string{"sm_90", "sm_90a", "sm_100a", "sm_103a", "sm_120a", "sm_120f", "sm_121a"} {
		lt, err := NewLayoutTransformer(arch, TypeFloat16)
		if err != nil {
			t.Fatalf("NewLayoutTransformer(%q) unexpected err: %v", arch, err)
		}
		if lt.arch != arch {
			t.Fatalf("NewLayoutTransformer(%q).arch = %q", arch, lt.arch)
		}
	}
	for _, arch := range []string{"", "sm_75", "sm_80", "sm_89", "compute_100a", "12.1"} {
		if _, err := NewLayoutTransformer(arch, TypeFloat16); err == nil {
			t.Fatalf("NewLayoutTransformer(%q) = nil, want error", arch)
		}
	}
	for _, arch := range []string{"sm_120a", "sm_121a"} {
		if _, err := NewLayoutTransformer(arch, TypeFloat16, WithSwizzle(Swizzle128BAtom32B)); err == nil {
			t.Fatalf("NewLayoutTransformer(%q, Swizzle128BAtom32B) = nil, want error", arch)
		}
	}
	for _, arch := range []string{"sm_90a", "sm_100a"} {
		if _, err := NewLayoutTransformer(arch, TypeFloat16, WithSwizzle(Swizzle128BAtom32B)); err != nil {
			t.Fatalf("NewLayoutTransformer(%q, Swizzle128BAtom32B) unexpected err: %v", arch, err)
		}
	}
}

func TestBoxStrideCalculations(t *testing.T) {
	// 2D Transformer test
	t.Run("Transform2D Padding and Strides", func(t *testing.T) {
		lt, err := NewLayoutTransformer(ArchSM121a, TypeFP8_E4M3, WithAlignment(16))
		if err != nil {
			t.Fatalf("NewLayoutTransformer failed: %v", err)
		}

		rows, cols := 32, 100 // 100 bytes raw row -> padded to 112 bytes (multiple of 16)
		raw := make([]byte, rows*cols)
		for i := range raw {
			raw[i] = byte(i & 0xFF)
		}

		p, err := lt.Transform2D(raw, rows, cols)
		if err != nil {
			t.Fatalf("Transform2D failed: %v", err)
		}

		if p.BoxDesc.GlobalStrides[0] != 112 {
			t.Errorf("expected padded row stride 112, got %d", p.BoxDesc.GlobalStrides[0])
		}
		if len(p.Payload) != rows*112 {
			t.Errorf("expected payload length %d, got %d", rows*112, len(p.Payload))
		}

		// Verify row contents preserved
		for r := 0; r < rows; r++ {
			gotRow := p.Payload[r*112 : r*112+cols]
			wantRow := raw[r*cols : (r+1)*cols]
			if !bytes.Equal(gotRow, wantRow) {
				t.Fatalf("row %d content mismatch", r)
			}
		}

		// Verify BoxSizeBytes calculation
		boxBytes := p.BoxDesc.BoxSizeBytes()
		if boxBytes != int(p.BoxDesc.BoxDims[0])*int(p.BoxDesc.BoxDims[1]) {
			t.Errorf("unexpected box size bytes: %d", boxBytes)
		}
	})

	// 3D Transformer test
	t.Run("Transform3D Strides", func(t *testing.T) {
		lt, err := NewLayoutTransformer(ArchSM121a, TypeFloat16, WithAlignment(16))
		if err != nil {
			t.Fatalf("NewLayoutTransformer failed: %v", err)
		}

		depth, rows, cols := 4, 16, 20 // 20 halfs = 40 bytes -> padded to 48 bytes
		raw := make([]byte, depth*rows*cols*2)
		for i := range raw {
			raw[i] = byte(i & 0xFF)
		}

		p, err := lt.Transform3D(raw, depth, rows, cols)
		if err != nil {
			t.Fatalf("Transform3D failed: %v", err)
		}

		if p.BoxDesc.GlobalStrides[0] != 48 {
			t.Errorf("expected row stride 48, got %d", p.BoxDesc.GlobalStrides[0])
		}
		expectedPlaneStride := int64(rows * 48)
		if p.BoxDesc.GlobalStrides[1] != expectedPlaneStride {
			t.Errorf("expected plane stride %d, got %d", expectedPlaneStride, p.BoxDesc.GlobalStrides[1])
		}
		if p.BoxDesc.Rank != 3 {
			t.Errorf("expected rank 3, got %d", p.BoxDesc.Rank)
		}
	})
}

func TestRepackQ8_0(t *testing.T) {
	rows, cols := 4, 64 // 64 elements = 2 blocks of 32
	numBlocks := rows * (cols / 32)
	rawBlocks := make([]byte, numBlocks*34)

	for b := 0; b < numBlocks; b++ {
		offset := b * 34
		scale := uint16(0x3C00 + b) // ~1.0
		rawBlocks[offset] = byte(scale)
		rawBlocks[offset+1] = byte(scale >> 8)
		for i := 0; i < 32; i++ {
			rawBlocks[offset+2+i] = byte(int8(i - 16))
		}
	}

	prepacked, err := RepackQ8_0(rawBlocks, rows, cols)
	if err != nil {
		t.Fatalf("RepackQ8_0 failed: %v", err)
	}

	// Stride check: 2 blocks of 32B = 64 bytes -> aligned to 64 bytes
	if prepacked.BoxDesc.GlobalStrides[0] != 64 {
		t.Errorf("expected stride 64, got %d", prepacked.BoxDesc.GlobalStrides[0])
	}
	if len(prepacked.Payload) != rows*64 {
		t.Errorf("expected payload length %d, got %d", rows*64, len(prepacked.Payload))
	}
	if len(prepacked.Scales) != numBlocks*2 {
		t.Errorf("expected scales length %d, got %d", numBlocks*2, len(prepacked.Scales))
	}

	// Test round-trip unpack
	unpacked, err := UnpackQ8_0(prepacked)
	if err != nil {
		t.Fatalf("UnpackQ8_0 failed: %v", err)
	}
	if !bytes.Equal(unpacked, rawBlocks) {
		t.Fatalf("Q8_0 round-trip unpacked bytes do not match original raw blocks")
	}
}

func TestRepackIQ2_XXS(t *testing.T) {
	rows, cols := 2, 512 // 512 elements = 2 super-blocks of 256
	numBlocks := rows * (cols / 256)
	rawBlocks := make([]byte, numBlocks*66)

	for b := 0; b < numBlocks; b++ {
		offset := b * 66
		d := uint16(0x3800 + b*10)
		rawBlocks[offset] = byte(d)
		rawBlocks[offset+1] = byte(d >> 8)
		for i := 0; i < 64; i++ {
			rawBlocks[offset+2+i] = byte((b*7 + i*3) & 0xFF)
		}
	}

	prepacked, err := RepackIQ2_XXS(rawBlocks, rows, cols)
	if err != nil {
		t.Fatalf("RepackIQ2_XXS failed: %v", err)
	}

	// 2 super-blocks = 128 bytes of qs per row -> exactly 128 bytes stride
	if prepacked.BoxDesc.GlobalStrides[0] != 128 {
		t.Errorf("expected row stride 128, got %d", prepacked.BoxDesc.GlobalStrides[0])
	}
	if len(prepacked.Payload) != rows*128 {
		t.Errorf("expected payload %d, got %d", rows*128, len(prepacked.Payload))
	}

	unpacked, err := UnpackIQ2_XXS(prepacked)
	if err != nil {
		t.Fatalf("UnpackIQ2_XXS failed: %v", err)
	}
	if !bytes.Equal(unpacked, rawBlocks) {
		t.Fatalf("IQ2_XXS round-trip unpacked bytes do not match original raw blocks")
	}
}

func TestRepackMXFP4(t *testing.T) {
	rows, cols := 4, 64 // 64 elements = 2 groups of 32
	src := make([]float32, rows*cols)

	// Populate with known values
	for i := range src {
		src[i] = float32((i % 13) - 6)
	}

	prepacked, err := PackMXFP4(src, rows, cols, 32)
	if err != nil {
		t.Fatalf("PackMXFP4 failed: %v", err)
	}

	// 2 groups of 16B = 32 bytes row -> multiple of 16
	if prepacked.BoxDesc.GlobalStrides[0] != 32 {
		t.Errorf("expected stride 32, got %d", prepacked.BoxDesc.GlobalStrides[0])
	}

	dst := make([]float32, rows*cols)
	if err := DequantizeMXFP4(prepacked, 32, dst); err != nil {
		t.Fatalf("DequantizeMXFP4 failed: %v", err)
	}

	// Verify reasonable numerical accuracy for 4-bit float
	for i := range src {
		diff := math.Abs(float64(src[i] - dst[i]))
		if diff > 1.5 {
			t.Errorf("MXFP4 dequantize index %d: original %f, reconstructed %f, diff %f", i, src[i], dst[i], diff)
		}
	}
}

func TestFP8ConversionsAndRepack(t *testing.T) {
	// Test float conversion round-trip for representative numbers
	vals := []float32{0.0, -0.0, 0.5, -0.5, 1.0, -1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0}
	for _, v := range vals {
		e4 := Float32ToE4M3(v)
		rec4 := E4M3ToFloat32(e4)
		if math.Abs(float64(v-rec4)) > 0.1*math.Abs(float64(v))+0.01 {
			t.Errorf("E4M3 conversion mismatch: orig %f, reconstructed %f", v, rec4)
		}

		e5 := Float32ToE5M2(v)
		rec5 := E5M2ToFloat32(e5)
		if math.Abs(float64(v-rec5)) > 0.1*math.Abs(float64(v))+0.01 {
			t.Errorf("E5M2 conversion mismatch: orig %f, reconstructed %f", v, rec5)
		}
	}

	// Repack test
	rows, cols := 8, 128
	src := make([]float32, rows*cols)
	for i := range src {
		src[i] = float32(i % 16)
	}

	pE4, err := QuantizeFP8(src, rows, cols, TypeFP8_E4M3)
	if err != nil {
		t.Fatalf("QuantizeFP8 E4M3 failed: %v", err)
	}
	if pE4.BoxDesc.GlobalStrides[0] != 128 {
		t.Errorf("expected stride 128, got %d", pE4.BoxDesc.GlobalStrides[0])
	}

	dst := make([]float32, rows*cols)
	if err := DequantizeFP8(pE4, dst); err != nil {
		t.Fatalf("DequantizeFP8 failed: %v", err)
	}
	for i := range src {
		if math.Abs(float64(src[i]-dst[i])) > 0.5 {
			t.Fatalf("FP8 reconstructed index %d too large diff: %f vs %f", i, src[i], dst[i])
		}
	}
}

func TestSparsity2to4(t *testing.T) {
	rows, cols := 2, 8
	// Row 0: group 0 has values at indices 0, 2; group 1 at indices 1, 3
	dense := []float32{
		10.0, 0.0, 20.0, 0.0, // top 2 are idx 0 and 2
		0.0, 30.0, 0.0, 40.0, // top 2 are idx 1 and 3
		5.0, 6.0, 0.0, 0.0, // top 2 are idx 0 and 1
		0.0, 0.0, 7.0, 8.0, // top 2 are idx 2 and 3
	}

	sparse, meta, err := Compress2to4(dense, rows, cols)
	if err != nil {
		t.Fatalf("Compress2to4 failed: %v", err)
	}

	if len(sparse) != rows*(cols/2) {
		t.Fatalf("expected sparse length %d, got %d", rows*(cols/2), len(sparse))
	}
	if len(meta) != rows {
		t.Fatalf("expected metadata length %d, got %d", rows, len(meta))
	}

	// Verify group 0 metadata:
	// indices 0 and 2 -> nibble is (0 | (2 << 2)) = 0x8
	// indices 1 and 3 -> nibble is (1 | (3 << 2)) = 0xD
	// Byte 0: 0x8 | (0xD << 4) = 0xD8
	if meta[0] != 0xD8 {
		t.Errorf("expected meta[0] = 0xD8, got 0x%02X", meta[0])
	}

	// Row 1 metadata:
	// indices 0 and 1 -> nibble is (0 | (1 << 2)) = 0x4
	// indices 2 and 3 -> nibble is (2 | (3 << 2)) = 0xE
	// Byte 1: 0x4 | (0xE << 4) = 0xE4
	if meta[1] != 0xE4 {
		t.Errorf("expected meta[1] = 0xE4, got 0x%02X", meta[1])
	}

	// Test decompress
	reconstructed, err := Decompress2to4(sparse, meta, rows, cols)
	if err != nil {
		t.Fatalf("Decompress2to4 failed: %v", err)
	}
	for i := range dense {
		if dense[i] != reconstructed[i] {
			t.Errorf("sparsity mismatch at %d: want %f, got %f", i, dense[i], reconstructed[i])
		}
	}

	// Test byte-level sparsity
	denseBytes := make([]byte, len(dense))
	for i := range dense {
		denseBytes[i] = byte(dense[i])
	}
	spBytes, metaBytes, err := Compress2to4Bytes(denseBytes, rows, cols)
	if err != nil {
		t.Fatalf("Compress2to4Bytes failed: %v", err)
	}
	recBytes, err := Decompress2to4Bytes(spBytes, metaBytes, rows, cols)
	if err != nil {
		t.Fatalf("Decompress2to4Bytes failed: %v", err)
	}
	if !bytes.Equal(denseBytes, recBytes) {
		t.Errorf("Compress2to4Bytes round-trip mismatch")
	}
}

func TestScaleFactorSwizzling(t *testing.T) {
	rows, cols := 16, 128
	scales := make([]byte, rows*cols)
	for i := range scales {
		scales[i] = byte(i & 0xFF)
	}

	modes := []SwizzleMode{Swizzle32B, Swizzle64B, Swizzle128B, Swizzle128BAtom32B}
	for _, mode := range modes {
		t.Run(mode.String(), func(t *testing.T) {
			swizzled, err := SwizzleScales(scales, rows, cols, mode)
			if err != nil {
				t.Fatalf("SwizzleScales failed: %v", err)
			}

			unswizzled, err := UnswizzleScales(swizzled, rows, cols, mode)
			if err != nil {
				t.Fatalf("UnswizzleScales failed: %v", err)
			}

			if !bytes.Equal(scales, unswizzled) {
				t.Fatalf("swizzle %s did not restore original scale bytes", mode)
			}
		})
	}
}

func TestBinarySerializationAndZeroCopy(t *testing.T) {
	p := &PrepackedTensor{
		Arch: ArchSM121a,
		Type: TypeQ8_0,
		BoxDesc: BoxDescriptor{
			Rank:           2,
			DataType:       TypeQ8_0,
			GlobalAddress:  0x4000,
			GlobalDims:     [3]uint64{128, 64, 1},
			GlobalStrides:  [3]int64{128, 0, 0},
			BoxDims:        [3]uint32{128, 32, 1},
			ElementStrides: [3]uint32{1, 1, 1},
		},
		Payload:  make([]byte, 64*128),
		Scales:   make([]byte, 64*4*2),
		Metadata: make([]byte, 64*16),
	}
	for i := range p.Payload {
		p.Payload[i] = byte(i & 0xFF)
	}
	for i := range p.Scales {
		p.Scales[i] = byte((i * 3) & 0xFF)
	}
	for i := range p.Metadata {
		p.Metadata[i] = byte((i * 7) & 0xFF)
	}

	// Test Marshal/Unmarshal
	data, err := p.MarshalBinary()
	if err != nil {
		t.Fatalf("MarshalBinary failed: %v", err)
	}

	readTensor, err := Read(bytes.NewReader(data))
	if err != nil {
		t.Fatalf("Read failed: %v", err)
	}

	if readTensor.Arch != p.Arch || readTensor.Type != p.Type {
		t.Errorf("metadata mismatch: arch=%s, type=%s", readTensor.Arch, readTensor.Type)
	}
	if !bytes.Equal(readTensor.Payload, p.Payload) {
		t.Errorf("payload content mismatch")
	}
	if !bytes.Equal(readTensor.Scales, p.Scales) {
		t.Errorf("scales content mismatch")
	}
	if !bytes.Equal(readTensor.Metadata, p.Metadata) {
		t.Errorf("metadata content mismatch")
	}

	// Test ParseZeroCopy
	zc, err := ParseZeroCopy(data)
	if err != nil {
		t.Fatalf("ParseZeroCopy failed: %v", err)
	}
	if !zc.ZeroCopy() {
		t.Errorf("expected ZeroCopy() to be true")
	}
	if !bytes.Equal(zc.Payload, p.Payload) {
		t.Errorf("zero copy payload mismatch")
	}

	// Verify it slices the exact underlying slice
	origByte := zc.Payload[0]
	zc.Payload[0] ^= 0xFF
	if data[128] != zc.Payload[0] {
		t.Errorf("expected modification in zero-copy slice to mutate backing data")
	}
	zc.Payload[0] = origByte
}

func TestEncodeTensorMap(t *testing.T) {
	desc := BoxDescriptor{
		Rank:           2,
		DataType:       TypeFloat16,
		GlobalAddress:  0x8000,
		GlobalDims:     [3]uint64{256, 128, 1},
		GlobalStrides:  [3]int64{512, 0, 0},
		BoxDims:        [3]uint32{64, 32, 1},
		ElementStrides: [3]uint32{1, 1, 1},
		Swizzle:        Swizzle128B,
		Interleave:     InterleaveNone,
	}

	if _, err := desc.EncodeTensorMap(); err == nil {
		t.Fatal("EncodeTensorMap unexpectedly accepted a hand-packed descriptor")
	}
}

func TestQuantRejectsInvalidShapes(t *testing.T) {
	big := math.MaxInt/16 + 1
	f32 := make([]float32, 64)
	raw := make([]byte, 66)
	tests := []struct {
		name string
		pack func() (*PrepackedTensor, error)
		want string // substring of the error
	}{
		{"MXFP4/negative-rows", func() (*PrepackedTensor, error) { return PackMXFP4(f32, -1, 32, 32) }, "rows must be positive, got -1"},
		{"MXFP4/negative-cols", func() (*PrepackedTensor, error) { return PackMXFP4(f32, 1, -32, 32) }, "cols must be a positive multiple of groupSize 32, got -32"},
		{"MXFP4/zero-rows", func() (*PrepackedTensor, error) { return PackMXFP4(f32, 0, 32, 32) }, "rows must be positive, got 0"},
		{"MXFP4/zero-cols", func() (*PrepackedTensor, error) { return PackMXFP4(f32, 1, 0, 32) }, "cols must be a positive multiple of groupSize 32, got 0"},
		{"MXFP4/overflow", func() (*PrepackedTensor, error) { return PackMXFP4(f32, big, 32, 32) }, "element count overflows"},
		{"MXFP4/overflow-wraps-small", func() (*PrepackedTensor, error) { return PackMXFP4(f32, 1<<59, 32, 32) }, "element count overflows"},
		// rows*cols overflows while rows*16 payload bytes still fit.
		{"MXFP4/overflow-source-only", func() (*PrepackedTensor, error) { return PackMXFP4(f32, 3<<57, 32, 32) }, "element count overflows"},
		{"MXFP4/short-source", func() (*PrepackedTensor, error) { return PackMXFP4(f32, 3, 32, 32) }, "source buffer too short (got 64, want 96)"},
		{"IQ2_XXS/negative-rows", func() (*PrepackedTensor, error) { return RepackIQ2_XXS(raw, -1, 256) }, "rows must be positive, got -1"},
		{"IQ2_XXS/negative-cols", func() (*PrepackedTensor, error) { return RepackIQ2_XXS(raw, 1, -256) }, "cols must be a positive multiple of 256, got -256"},
		{"IQ2_XXS/zero-rows", func() (*PrepackedTensor, error) { return RepackIQ2_XXS(raw, 0, 256) }, "rows must be positive, got 0"},
		{"IQ2_XXS/zero-cols", func() (*PrepackedTensor, error) { return RepackIQ2_XXS(raw, 1, 0) }, "cols must be a positive multiple of 256, got 0"},
		{"IQ2_XXS/overflow", func() (*PrepackedTensor, error) { return RepackIQ2_XXS(raw, big, 256) }, "source extent overflows"},
		{"IQ2_XXS/overflow-wraps-small", func() (*PrepackedTensor, error) { return RepackIQ2_XXS(raw, 1<<62, 1024) }, "block count overflows"},
		// blocks*66 overflows while rows*64 payload bytes still fit.
		{"IQ2_XXS/overflow-source-only", func() (*PrepackedTensor, error) { return RepackIQ2_XXS(raw, 1<<57-1, 256) }, "source extent overflows"},
		{"FP8/negative-rows", func() (*PrepackedTensor, error) { return QuantizeFP8(f32, -1, 16, TypeFP8_E4M3) }, "rows must be positive, got -1"},
		{"FP8/negative-cols", func() (*PrepackedTensor, error) { return QuantizeFP8(f32, 1, -16, TypeFP8_E5M2) }, "cols must be positive, got -16"},
		{"FP8/zero-rows", func() (*PrepackedTensor, error) { return QuantizeFP8(f32, 0, 16, TypeFP8_E4M3) }, "rows must be positive, got 0"},
		{"FP8/zero-cols", func() (*PrepackedTensor, error) { return QuantizeFP8(f32, 1, 0, TypeFP8_E5M2) }, "cols must be positive, got 0"},
		{"FP8/overflow", func() (*PrepackedTensor, error) { return QuantizeFP8(f32, big, 16, TypeFP8_E4M3) }, "element count overflows"},
		{"FP8/overflow-wraps-small", func() (*PrepackedTensor, error) { return QuantizeFP8(f32, 1<<60, 16, TypeFP8_E4M3) }, "element count overflows"},
		{"FP8/max-cols", func() (*PrepackedTensor, error) { return QuantizeFP8(f32, 1, math.MaxInt, TypeFP8_E4M3) }, "source buffer too short"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			defer func() {
				if r := recover(); r != nil {
					t.Fatalf("panic: %v", r)
				}
			}()
			p, err := tt.pack()
			if err == nil {
				t.Fatalf("got tensor with %d payload bytes, want error containing %q", len(p.Payload), tt.want)
			}
			if !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("error = %q, want it to contain %q", err, tt.want)
			}
		})
	}
}

func TestQuantOutputsUnchanged(t *testing.T) {
	src := make([]float32, 3*96)
	for i := range src {
		src[i] = float32(i%23-11) * 0.37
	}
	raw := make([]byte, 3*2*66)
	for i := range raw {
		raw[i] = byte(i*31 + 7)
	}
	digest := func(p *PrepackedTensor) string {
		b, err := p.MarshalBinary()
		if err != nil {
			t.Fatal(err)
		}
		return fmt.Sprintf("%x", sha256.Sum256(b))
	}
	tests := []struct {
		name string
		pack func() (*PrepackedTensor, error)
		want string
	}{
		{"MXFP4", func() (*PrepackedTensor, error) { return PackMXFP4(src, 3, 96, 32) }, "a9cb91c8e2d843f7d0f55572d3bc623c81ca97cd8079b74fdf9a48df8c05d990"},
		{"IQ2_XXS", func() (*PrepackedTensor, error) { return RepackIQ2_XXS(raw, 3, 512) }, "aca3500def33a5ec5bd889616db3c2066243820b68eb4de22edb303bbbe1a19e"},
		{"FP8_E4M3", func() (*PrepackedTensor, error) { return QuantizeFP8(src, 3, 96, TypeFP8_E4M3) }, "79e908d65cbc3c76696949969bdfadffa864ecefbc42855e393f2ec6c7f311c1"},
		{"FP8_E5M2", func() (*PrepackedTensor, error) { return QuantizeFP8(src, 4, 72, TypeFP8_E5M2) }, "ca28aadbb37a962846f56deae1aa11ddaad13eef565cdc7c22ed83643a9e00f6"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p, err := tt.pack()
			if err != nil {
				t.Fatal(err)
			}
			if got := digest(p); got != tt.want {
				t.Errorf("digest = %s, want %s", got, tt.want)
			}
		})
	}
}

// TestPackMXFP4Rounding checks that PackMXFP4 rounds elements as
// cvt.rn.satfinite.e2m1x2.f32 does: to nearest, ties to even, a value
// rounding to zero keeping its sign, and NaN of either sign encoding as +6.
// The group holds 6 so that its scale is exactly 1 and element 1 reaches the
// rounding unscaled. A finite overflow or an infinity sets the group scale
// instead, so neither reaches the rounding unscaled and neither has a row.
func TestPackMXFP4Rounding(t *testing.T) {
	tests := []struct {
		name string
		in   float32
		want uint8
	}{
		{"tie 0.25 to 0", 0.25, 0x0},
		{"tie 0.75 to 1", 0.75, 0x2},
		{"tie 1.25 to 1", 1.25, 0x2},
		{"tie 1.75 to 2", 1.75, 0x4},
		{"tie 2.5 to 2", 2.5, 0x4},
		{"tie 3.5 to 4", 3.5, 0x6},
		{"tie 5 to 4", 5, 0x6},
		{"tie -0.25 to -0", -0.25, 0x8},
		{"tie -0.75 to -1", -0.75, 0xa},
		{"tie -1.25 to -1", -1.25, 0xa},
		{"tie -1.75 to -2", -1.75, 0xc},
		{"tie -2.5 to -2", -2.5, 0xc},
		{"tie -3.5 to -4", -3.5, 0xe},
		{"tie -5 to -4", -5, 0xe},
		{"+0", 0, 0x0},
		{"-0", float32(math.Copysign(0, -1)), 0x8},
		{"-0.1 to -0", -0.1, 0x8},
		{"6", 6, 0x7},
		{"-6", -6, 0xf},
		{"NaN", float32(math.NaN()), 0x7},
		{"-NaN", math.Float32frombits(0xffc00000), 0x7},
	}
	for _, tt := range tests {
		src := make([]float32, 32)
		src[0], src[1] = 6, tt.in
		p, err := PackMXFP4(src, 1, 32, 32)
		if err != nil {
			t.Fatalf("PackMXFP4(%v): %v", tt.in, err)
		}
		if got := p.Payload[0] >> 4; got != tt.want {
			t.Errorf("%s: code(%v) = %#x (%v), want %#x (%v)", tt.name, tt.in, got, e2m1Table[got], tt.want, e2m1Table[tt.want])
		}
	}
}

// TestQuantizeFP8Rounding checks that Float32ToE4M3, Float32ToE5M2, and
// QuantizeFP8 round to nearest even, saturate finite overflows and infinities
// to ±448 (E4M3 0x7e/0xfe) and ±57344 (E5M2 0x7b/0xfb), and map ±NaN to 0x7f,
// matching cvt.rn.satfinite.e4m3x2.f32 and cvt.rn.satfinite.e5m2x2.f32.
func TestQuantizeFP8Rounding(t *testing.T) {
	posInf := float32(math.Inf(1))
	negInf := float32(math.Inf(-1))
	posNaN := float32(math.NaN())
	negNaN := math.Float32frombits(0xffc00001)

	e4Tests := []struct {
		name string
		in   float32
		want byte
	}{
		{"+0", 0, 0x00},
		{"-0", float32(math.Copysign(0, -1)), 0x80},
		{"subnormal tie down 2^-10", float32(math.Ldexp(1, -10)), 0x00},
		{"subnormal tie up 3*2^-10", float32(math.Ldexp(3, -10)), 0x02},
		{"non-tie 0.37 rounds up to 0.375", 0.37, 0x2c}, // truncating gave 0x2b
		{"tie down 1.0625 to 1.0", 1.0625, 0x38},
		{"tie up 1.1875 to 1.25", 1.1875, 0x3a},
		{"max finite 448", 448, 0x7e},
		{"overflow 500 to 448", 500, 0x7e},
		{"-overflow -500 to -448", -500, 0xfe},
		{"+Inf to +448", posInf, 0x7e},
		{"-Inf to -448", negInf, 0xfe},
		{"+NaN to 0x7f", posNaN, 0x7f},
		{"-NaN to 0x7f", negNaN, 0x7f},
	}
	srcE4 := make([]float32, len(e4Tests))
	for i, tt := range e4Tests {
		srcE4[i] = tt.in
		if got := Float32ToE4M3(tt.in); got != tt.want {
			t.Errorf("E4M3 %s: Float32ToE4M3(%v) = %#02x, want %#02x", tt.name, tt.in, got, tt.want)
		}
	}
	pE4, err := QuantizeFP8(srcE4, 1, len(srcE4), TypeFP8_E4M3)
	if err != nil {
		t.Fatalf("QuantizeFP8 E4M3: %v", err)
	}
	for i, tt := range e4Tests {
		if got := pE4.Payload[i]; got != tt.want {
			t.Errorf("E4M3 %s: QuantizeFP8 payload[%d] = %#02x, want %#02x", tt.name, i, got, tt.want)
		}
	}

	e5Tests := []struct {
		name string
		in   float32
		want byte
	}{
		{"+0", 0, 0x00},
		{"-0", float32(math.Copysign(0, -1)), 0x80},
		{"subnormal tie down 2^-17", float32(math.Ldexp(1, -17)), 0x00},
		{"subnormal tie up 3*2^-17", float32(math.Ldexp(3, -17)), 0x02},
		{"non-tie 0.37 rounds up to 0.375", 0.37, 0x36}, // truncating gave 0x35
		{"tie down 1.125 to 1.0", 1.125, 0x3c},
		{"tie up 1.375 to 1.5", 1.375, 0x3e},
		{"max finite 57344", 57344, 0x7b},
		{"tie 61440 saturates to 57344", 61440, 0x7b}, // IEEE E5M2 gave 0x7c
		{"overflow 65536 saturates to 57344", 65536, 0x7b},
		{"-tie -61440 saturates to -57344", -61440, 0xfb},
		{"+Inf saturates to +57344", posInf, 0x7b}, // IEEE E5M2 gave 0x7c
		{"-Inf saturates to -57344", negInf, 0xfb}, // IEEE E5M2 gave 0xfc
		{"+NaN to 0x7f", posNaN, 0x7f},
		{"-NaN to 0x7f", negNaN, 0x7f},
	}
	srcE5 := make([]float32, len(e5Tests))
	for i, tt := range e5Tests {
		srcE5[i] = tt.in
		if got := Float32ToE5M2(tt.in); got != tt.want {
			t.Errorf("E5M2 %s: Float32ToE5M2(%v) = %#02x, want %#02x", tt.name, tt.in, got, tt.want)
		}
	}
	pE5, err := QuantizeFP8(srcE5, 1, len(srcE5), TypeFP8_E5M2)
	if err != nil {
		t.Fatalf("QuantizeFP8 E5M2: %v", err)
	}
	for i, tt := range e5Tests {
		if got := pE5.Payload[i]; got != tt.want {
			t.Errorf("E5M2 %s: QuantizeFP8 payload[%d] = %#02x, want %#02x", tt.name, i, got, tt.want)
		}
	}
}
