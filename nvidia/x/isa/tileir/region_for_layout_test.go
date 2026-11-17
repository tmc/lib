package tileir

import (
	"bytes"
	"strings"
	"testing"
)

// TestForBytecodeLayout pins cuda_tile.for to cuda-tile v13.5.0's writer,
// written out by hand. unsignedCmp arrived in 13.2 on a 13.1 operation, so
// the generated writer emits the flags varint only for targets at 13.2 or
// later (tools/cuda-tile-tblgen/BytecodeGen.cpp:449-472); every version the
// AST encoder writes is later. The block takes the induction variable
// first, and the for result is numbered after the block is rolled back
// (lib/Bytecode/Writer/BytecodeWriter.cpp:1139-1142, 1708-1733).
func TestForBytecodeLayout(t *testing.T) {
	for _, unsigned := range []bool{false, true} {
		text := regionTexts["for"]
		flag := byte(0)
		if unsigned {
			text = strings.Replace(text, "%2, %arg0 :", "%2, %arg0, {unsignedCmp} :", 1)
			flag = 1
		}
		m, err := ParseString(text)
		if err != nil {
			t.Fatal(err)
		}
		bm, err := m.ToBytecode()
		if err != nil {
			t.Fatalf("unsigned=%v: %v", unsigned, err)
		}
		index := func(want Type) byte {
			for i, typ := range bm.Types {
				if typeEqual(typ, want) {
					return byte(i)
				}
			}
			t.Fatalf("type %s not in pool", want)
			return 0
		}
		s, i := index(NewTile(nil, Float32)), index(NewTile(nil, Int32))
		want := []byte{
			0x29, 1, s, // for, one result of type tile<f32>
			flag,          // flags: bit 0 is unsignedCmp
			4, 1, 2, 3, 0, // four operands: lb, ub, step, %arg0
			1,       // one region
			1,       // one block
			2, i, s, // two arguments, values 4 (iv) and 5
			2,                   // two operations
			0x02, s, 0, 0, 5, 5, // addf %5, %5: type, flags, nearest_even, operands
			0x11, 0, 1, 6, // continue: no results, one operand, value 6
			0x5c, 0, 1, 4, // return the for result, value 4
		}
		body := bm.Functions[0].BodyBytes
		if !bytes.HasSuffix(body, want) {
			t.Fatalf("unsigned=%v: body = %x\nwant suffix %x", unsigned, body, want)
		}
	}
}
