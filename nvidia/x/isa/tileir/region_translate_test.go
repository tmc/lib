package tileir

import (
	"bytes"
	"encoding/hex"
	"errors"
	"strings"
	"testing"
)

// translatedRegions are region modules that cuda-tile-translate
// --mlir-to-cudatilebc (github.com/NVIDIA/cuda-tile v13.5.0, 25732e3308)
// wrote from cuda-tile's own tests, as hex. The sources are:
//
//	for: test/Dialect/CudaTile/ops.mlir:95-104 and 121-126, in one entry
//	reduce: test/Dialect/CudaTile/ops.mlir:1216-1243, as entries whose
//	        operand is a constant (entries take only rank-0 tiles)
//	for_op: test/Bytecode/operationsTest.mlir:40-49
var translatedRegions = []struct {
	name, hex string
}{
	{
		"for 13.5",
		"7f54696c654952000d050000824808cb01000002000b0006003a100200100201" +
			"2900000300010101010102011100002900010300010101010102011100002901" +
			"02010400010100010102020201110001025c0000cbcbcbcb842208cbcbcbcbcb" +
			"02cbcbcbcbcbcbcb000000000000000005000000000000000400000000040100" +
			"0000851704cbcbcb03cbcbcb000000000300000004000000100000030d010081" +
			"0f04cbcb01cbcbcb000000006f70735f666f7200",
	},
	{
		"reduce 13.4",
		"7f54696c654952000d040000825008cb02000002002010020058010300010201" +
			"0001000101020303020203000001026d0001035c000001000200201004015801" +
			"02010102010001000101020303020203000001026d0001035c0000cbcbcbcbcb" +
			"842208cbcbcbcbcb02cbcbcbcbcbcbcb00000000000000000500000000000000" +
			"040000c03f0400002040853d04cbcbcb05cbcbcb000000000300000004000000" +
			"0f00000012000000100000070d010108000000000000000d01000d0102080000" +
			"0000000000400000000000000081340402cbcbcb000000001000000072656475" +
			"63655f6f7065726174696f6e7265647563655f6f7065726174696f6e5f32645f" +
			"64696d3100",
	},
	{
		"reduce 13.5",
		"7f54696c654952000d050000825808cb02000002000b00060020100200580103" +
			"000102010001000101020303020203000001026d0001035c0000010002000b00" +
			"060020100401580102010102010001000101020303020203000001026d000103" +
			"5c0000cbcbcbcbcb842208cbcbcbcbcb02cbcbcbcbcbcbcb0000000000000000" +
			"0500000000000000040000c03f0400002040853d04cbcbcb05cbcbcb00000000" +
			"03000000040000000f00000012000000100000070d010108000000000000000d" +
			"01000d01020800000000000000400000000000000081340402cbcbcb00000000" +
			"100000007265647563655f6f7065726174696f6e7265647563655f6f70657261" +
			"74696f6e5f32645f64696d3100",
	},
	{
		"for_op 13.4",
		"7f54696c654952000d040000823008cb01000202002410010010010110010229" +
			"01010004010203000101020101020301000504110001065c0000cbcbcbcbcbcb" +
			"842f08cbcbcbcbcb03cbcbcbcbcbcbcb00000000000000000500000000000000" +
			"0a00000000000000040000000004050000000401000000851804cbcb03cbcbcb" +
			"000000000100000004000000030d000010010100810e04cb01cbcbcb00000000" +
			"666f725f6f7000",
	},
	{
		"for_op 13.5",
		"7f54696c654952000d050000823008cb01000202000b00060024100100100101" +
			"1001022901010004010203000101020101020301000504110001065c0000cbcb" +
			"842f08cbcbcbcbcb03cbcbcbcbcbcbcb00000000000000000500000000000000" +
			"0a00000000000000040000000004050000000401000000851804cbcb03cbcbcb" +
			"000000000100000004000000030d000010010100810e04cb01cbcbcb00000000" +
			"666f725f6f7000",
	},
}

// TestTranslatedRegionReencode decodes bytecode that cuda-tile's own writer
// produced for modules with for and reduce regions, and requires a full AST
// that our encoder turns back into the same bytes at the same version.
func TestTranslatedRegionReencode(t *testing.T) {
	for _, tt := range translatedRegions {
		t.Run(tt.name, func(t *testing.T) {
			want := mustHex(t, tt.hex)
			m, v, err := decodeFullAST(want)
			if err != nil {
				t.Fatal(err)
			}
			regions := 0
			for _, op := range m.AllOperations() {
				regions += len(op.Regions)
			}
			if regions == 0 {
				t.Fatal("decoded module has no regions")
			}
			got, err := m.EncodeBytecodeVersion(v)
			if err != nil {
				t.Fatalf("EncodeBytecodeVersion(%s): %v", v, err)
			}
			if !bytes.Equal(got, want) {
				i := 0
				for i < len(got) && i < len(want) && got[i] == want[i] {
					i++
				}
				t.Fatalf("re-encoding is %d bytes, cuda-tile wrote %d; first difference at offset %d", len(got), len(want), i)
			}
		})
	}
}

// TestTranslatedRegionMutants changes each byte of the cuda-tile files in
// turn. Every change must be refused by the decoder or decode to a
// different AST, except in the 0xcb bytes cuda-tile writes as section
// alignment padding, which its own reader also ignores.
func TestTranslatedRegionMutants(t *testing.T) {
	for _, tt := range translatedRegions {
		t.Run(tt.name, func(t *testing.T) {
			data := mustHex(t, tt.hex)
			m, _, err := decodeFullAST(data)
			if err != nil {
				t.Fatal(err)
			}
			want := m.String()
			var refused, changed int
			for i := range data {
				for _, delta := range []byte{1, 0x80} {
					b := bytes.Clone(data)
					b[i] ^= delta
					mm, _, err := decodeFullAST(b)
					switch {
					case err != nil:
						refused++
					case mm.String() != want:
						changed++
					case data[i] != 0xcb:
						t.Errorf("byte %d (%#02x) ^ %#02x decodes to the same AST", i, data[i], delta)
					}
				}
			}
			if refused == 0 || changed == 0 {
				t.Errorf("%d refused, %d changed: the census did not exercise both outcomes", refused, changed)
			}
		})
	}
}

// decodeFullAST decodes bytecode and requires an AST for every function.
func decodeFullAST(data []byte) (*Module, BytecodeVersion, error) {
	bm, err := DecodeBytecodeBytes(data)
	if err != nil {
		return nil, BytecodeVersion{}, err
	}
	if bm.ASTDecodeError != nil {
		return nil, bm.Version, bm.ASTDecodeError
	}
	for _, fn := range bm.Functions {
		if fn.BodyDecodeError != nil {
			return nil, bm.Version, fn.BodyDecodeError
		}
	}
	return bm.ToModule(), bm.Version, nil
}

func mustHex(t *testing.T, s string) []byte {
	t.Helper()
	b, err := hex.DecodeString(s)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// TestTranslatedIfUnsupported records a known gap: cuda_tile.if (opcode
// 0x32) nested in a for, as in test/Dialect/CudaTile/ops.mlir:107-118, is
// refused with ErrUnsupportedASTEncoding rather than decoded wrongly.
func TestTranslatedIfUnsupported(t *testing.T) {
	data := mustHex(t, translatedForIf)
	_, _, err := decodeFullAST(data)
	if !errors.Is(err, ErrUnsupportedASTEncoding) || !strings.Contains(err.Error(), "0x32") {
		t.Fatalf("decode: %v, want ErrUnsupportedASTEncoding for opcode 0x32", err)
	}
}

// translatedForIf is cuda-tile-translate's 13.5 bytecode for ops.mlir:95-126,
// all four loops, including the one with a nested if.
const translatedForIf = "" +
	"7f54696c654952000d050000826808cb01000002000b0006005c100200100401" +
	"1004022900000301020201010104011100002900010301020201010104011100" +
	"0029010400040102020101010204040232000002010001110001030011000103" +
	"290104010401020201010102040401110001045c0000cbcb842c08cbcbcbcbcb" +
	"03cbcbcbcbcbcbcb000000000000000002000000000000000700000000000000" +
	"010104000000000401000000852304cb05cbcbcb000000000300000004000000" +
	"0700000008000000100000000d0100030d0300810f04cbcb01cbcbcb00000000" +
	"6f70735f666f7200"
