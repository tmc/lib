package tileir

import (
	"slices"
	"strings"
	"testing"
)

// TestOperationStringPrintsEncodedFields checks that the text of an
// operation is what the encoder reads: Raw is printed only while it parses
// to the operation's fields.
func TestOperationStringPrintsEncodedFields(t *testing.T) {
	src := "cuda_tile.module @m {\n  cuda_tile.entry @k() {\n    %c = cuda_tile.constant {value = 1.0} : !cuda_tile.tile<4xf32>\n    %s = cuda_tile.addf %c, %c, {rounding_mode = nearest_even} : !cuda_tile.tile<4xf32>\n    cuda_tile.return\n  }\n}\n"
	m, err := ParseString(src)
	if err != nil {
		t.Fatal(err)
	}
	ops := m.Functions[0].Operations
	if got, want := ops[1].String(), "%s = cuda_tile.addf %c, %c, {rounding_mode = nearest_even} : !cuda_tile.tile<4xf32>"; got != want {
		t.Fatalf("unchanged op prints %q, want its source %q", got, want)
	}
	ops[1].OpCode = "cuda_tile.mulf"
	ops[1].Operands[1] = "%s0"
	got := ops[1].String()
	if want := "%s = cuda_tile.mulf %c, %s0, {rounding_mode = nearest_even} : !cuda_tile.tile<4xf32>"; got != want {
		t.Fatalf("edited op prints %q, want its fields %q", got, want)
	}
	if !strings.Contains(m.String(), got) {
		t.Fatalf("module text does not contain the edited op:\n%s", m)
	}
	// The field form parses back to the same fields.
	p := parseOperation(got, 0)
	if p.OpCode != ops[1].OpCode || !slices.Equal(p.Operands, ops[1].Operands) || p.Attributes != ops[1].Attributes || p.Type != ops[1].Type {
		t.Fatalf("field text %q parses to %+v", got, p)
	}
}
