package tilebuild_test

import (
	"bytes"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// TestGridDependencyBody checks the bytes of the two grid dependency
// operations against the frames the vendor's encoder writes: the opcode
// (0x78 for the wait, 0x77 for the launch of dependents), the result
// type, a count of operands, 0 or 1, and the operand.
func TestGridDependencyBody(t *testing.T) {
	m := atomicModule(tileir.Float32, func(b *tilebuild.Builder, p, x, tok string) string {
		tok = b.GridDependencyWait(tok)
		return b.GridDependencyLaunchDependents(tok)
	})
	for _, v := range []tileir.BytecodeVersion{v134, v135} {
		bm, err := m.ToBytecodeVersion(v)
		if err != nil {
			t.Fatalf("%s: %v\n%s", v, err, m)
		}
		// Value 7 is the token of the load, 8 and 9 those of the two
		// operations; type 4 is token.
		want := []byte{
			0x78, 4, 1, 7,
			0x77, 4, 1, 8,
			0x5c, 0, 0, // return
		}
		if body := bm.Functions[0].BodyBytes; !bytes.HasSuffix(body, want) {
			t.Errorf("%s: body % x does not end in the frames % x", v, body, want)
		}
		code, err := m.EncodeBytecodeVersion(v)
		if err != nil {
			t.Fatal(err)
		}
		dec, err := tileir.DecodeBytecodeBytes(code)
		if err != nil || dec.Functions[0].BodyDecodeError != nil {
			t.Fatalf("%s: decode: %v, %v", v, err, dec.Functions[0].BodyDecodeError)
		}
		ops := dec.Functions[0].Operations
		last := ops[len(ops)-3:]
		if last[0].OpCode != "cuda_tile.gdc_wait_tko" || last[1].OpCode != "cuda_tile.gdc_launch_dependents_tko" {
			t.Errorf("%s: decoded operations %s, %s", v, last[0].OpCode, last[1].OpCode)
		}
		for _, op := range last[:2] {
			if len(op.Operands) != 1 || len(op.Results) != 1 {
				t.Errorf("%s: decoded %s has %d operands and %d results", v, op.OpCode, len(op.Operands), len(op.Results))
			}
		}
		again, err := dec.ToModule().EncodeBytecodeVersion(v)
		if err != nil || !bytes.Equal(code, again) {
			t.Errorf("%s: decoded module does not encode to the same bytes: %v", v, err)
		}
	}
	if err := m.CheckOpTable(); err != nil {
		t.Errorf("CheckOpTable: %v", err)
	}
	if errs := m.VerifyShapes(); len(errs) != 0 {
		t.Errorf("VerifyShapes: %v", errs)
	}
	parsed, err := tileir.ParseString(m.String())
	if err != nil {
		t.Fatal(err)
	}
	a, errA := m.EncodeBytecode()
	p, errP := parsed.EncodeBytecode()
	if errA != nil || errP != nil || !bytes.Equal(a, p) {
		t.Errorf("printed module parses to a different encoding: %v, %v", errA, errP)
	}
}

// TestGridDependencyRefused checks that the encoder refuses the grid
// dependency operations where the vendor's verifier would or the token
// chain would break: before Tile IR 13.4, without the token of the
// memory chain, and with an operand that is not a token.
func TestGridDependencyRefused(t *testing.T) {
	module := func(emit func(b *tilebuild.Builder, p, x, tok string)) *tileir.Module {
		return atomicModule(tileir.Float32, func(b *tilebuild.Builder, p, x, tok string) string {
			emit(b, p, x, tok)
			return tok
		})
	}
	for _, tt := range []struct {
		name    string
		version tileir.BytecodeVersion
		emit    func(b *tilebuild.Builder, p, x, tok string)
		want    string
	}{
		{"13.3", tileir.BytecodeVersion{Major: 13, Minor: 3}, func(b *tilebuild.Builder, p, x, tok string) { b.GridDependencyWait(tok) }, "requires bytecode version"},
		{"no token", v134, func(b *tilebuild.Builder, p, x, tok string) {
			b.Emit([]string{"%w"}, "gdc_wait_tko", nil, "", tileir.Token)
		}, "broken memory predecessor token"},
		{"two operands", v134, func(b *tilebuild.Builder, p, x, tok string) {
			b.Emit([]string{"%w"}, "gdc_wait_tko", []string{tok, tok}, "", tileir.Token)
		}, "has 2 operands, want 0 to 1"},
		{"not a token", v134, func(b *tilebuild.Builder, p, x, tok string) {
			b.Emit([]string{"%w"}, "gdc_launch_dependents_tko", []string{x}, "", tileir.Token)
		}, "takes a token"},
		{"two results", v134, func(b *tilebuild.Builder, p, x, tok string) {
			b.Emit([]string{"%w", "%v"}, "gdc_wait_tko", []string{tok}, "", tileir.NewFunction(nil, []tileir.Type{tileir.Token, tileir.Token}))
		}, "has 2 results, want 1"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_, err := module(tt.emit).EncodeBytecodeVersion(tt.version)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("encode: %v, want an error with %q", err, tt.want)
			}
		})
	}
}
