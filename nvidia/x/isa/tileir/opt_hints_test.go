package tileir

import (
	"bytes"
	"errors"
	"strings"
	"testing"
)

func TestParseAndFormatOptHints(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want string
	}{
		{"empty_angle", "<>", "<>"},
		{"empty_braces", "<{}>", "<>"},
		{"load_hints", "<sm_103 = {latency = 4, allow_tma = true}>", "<sm_103 = {allow_tma = true, latency = 4}>"},
		{"entry_hints", "<sm_103 = {occupancy = 2, num_cta_in_cga = 2}>", "<sm_103 = {num_cta_in_cga = 2, occupancy = 2}>"},
		{"multi_arch", "<sm_120 = {latency = 2}, sm_100 = {allow_tma = false, latency = 4}>", "<sm_100 = {allow_tma = false, latency = 4}, sm_120 = {latency = 2}>"},
		{"typed_int", "<sm_103 = {latency = 4 : i32}>", "<sm_103 = {latency = 4}>"},
		{"empty_arch_dict", "<sm_103 = {}>", "<sm_103 = {}>"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			h, err := ParseOptHints(tt.in)
			if err != nil {
				t.Fatalf("ParseOptHints(%q): %v", tt.in, err)
			}
			if got := h.String(); got != tt.want {
				t.Fatalf("OptHints.String() = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestParseOptHintsErrors(t *testing.T) {
	bad := []string{
		"",
		"{}",
		"<sm_103>",
		"<sm_103 = 4>",
		"<sm_103 = {latency}>",
		"<sm_103 = {latency = foo}>",
		"<sm_103 = {latency = 4}, sm_103 = {latency = 2}>",
		"<sm_103 = {latency = 4, latency = 2}>",
	}
	for _, in := range bad {
		if _, err := ParseOptHints(in); !errors.Is(err, ErrUnsupportedASTEncoding) {
			t.Errorf("ParseOptHints(%q) err = %v, want ErrUnsupportedASTEncoding", in, err)
		}
	}
}

func TestOptHintsEmptyWireCompatibility(t *testing.T) {
	bm := &BytecodeModule{}
	got := encodeOptHintsSelfContained(nil, OptHints{}, bm)
	if !bytes.Equal(got, emptyOptHints) {
		t.Fatalf("empty self-contained OptHints = %x, want %x", got, emptyOptHints)
	}
}

func TestOptHintsEntryRoundTripVersions(t *testing.T) {
	const src = `cuda_tile.module @hints_entry {
  cuda_tile.entry @k(%p: !cuda_tile.tile<!cuda_tile.ptr<f32>>) optimization_hints = <sm_103 = {num_cta_in_cga = 2, occupancy = 2}> {
    %tok = cuda_tile.make_token : !cuda_tile.token
    %tv = cuda_tile.make_tensor_view %p : !cuda_tile.tensor_view<4xf32, strides=[1]>
    %pv = cuda_tile.make_partition_view %tv : !cuda_tile.partition_view<tile=(4), tensor_view<4xf32, strides=[1]>>
    %c0 = cuda_tile.constant {value = dense<"0x00000000">} : !cuda_tile.tile<i32>
    %val, %tok1 = cuda_tile.load_view_tko %pv, %c0, %tok, {memory_ordering_semantics = weak, optimization_hints = <sm_103 = {allow_tma = true, latency = 4}>} : () -> (!cuda_tile.tile<4xf32>, !cuda_tile.token)
    %tok2 = cuda_tile.store_view_tko %val, %pv, %c0, %tok1, {memory_ordering_semantics = weak, optimization_hints = <sm_103 = {latency = 2}>} : !cuda_tile.token
    cuda_tile.return
  }
}
`
	mod, err := ParseString(src)
	if err != nil {
		t.Fatalf("ParseString: %v", err)
	}
	if mod.Functions[0].OptHints != "<sm_103 = {num_cta_in_cga = 2, occupancy = 2}>" {
		t.Fatalf("parsed fn.OptHints = %q", mod.Functions[0].OptHints)
	}
	if !strings.Contains(mod.String(), "optimization_hints = <sm_103 = {num_cta_in_cga = 2, occupancy = 2}>") {
		t.Fatalf("printed module missing entry optimization_hints:\n%s", mod.String())
	}

	for _, ver := range []BytecodeVersion{{Major: 13, Minor: 4}, {Major: 13, Minor: 5}} {
		t.Run(ver.String(), func(t *testing.T) {
			bc, err := mod.EncodeBytecodeVersion(ver)
			if err != nil {
				t.Fatalf("EncodeBytecodeVersion(%s): %v", ver, err)
			}
			bm, err := DecodeBytecodeBytes(bc)
			if err != nil {
				t.Fatalf("DecodeBytecodeBytes(%s): %v", ver, err)
			}
			bfn := bm.Functions[0]
			if bfn.BodyDecodeError != nil {
				t.Fatalf("BodyDecodeError: %v", bfn.BodyDecodeError)
			}
			if !bfn.HasOptHints {
				t.Fatalf("HasOptHints = false, want true")
			}
			if bfn.OptHints != "<sm_103 = {num_cta_in_cga = 2, occupancy = 2}>" {
				t.Fatalf("decoded fn.OptHints = %q", bfn.OptHints)
			}
			if ver.Minor == 4 && bfn.EntryFlag&FuncHasOptHints == 0 {
				t.Fatalf("13.4 EntryFlag = 0x%x, want FuncHasOptHints set", bfn.EntryFlag)
			}
			if ver.Minor == 5 && bfn.EntryFlag&FuncHasOptHints != 0 {
				t.Fatalf("13.5 EntryFlag = 0x%x, want FuncHasOptHints clear (form layout)", bfn.EntryFlag)
			}

			decodedMod := bm.ToModule()
			if decodedMod == nil {
				t.Fatal("ToModule returned nil")
			}
			if decodedMod.Functions[0].OptHints != "<sm_103 = {num_cta_in_cga = 2, occupancy = 2}>" {
				t.Fatalf("ToModule OptHints = %q", decodedMod.Functions[0].OptHints)
			}
			text := decodedMod.String()
			if !strings.Contains(text, "optimization_hints = <sm_103 = {allow_tma = true, latency = 4}>") {
				t.Fatalf("decoded text missing load_view_tko hints:\n%s", text)
			}
			if !strings.Contains(text, "optimization_hints = <sm_103 = {latency = 2}>") {
				t.Fatalf("decoded text missing store_view_tko hints:\n%s", text)
			}

			// Re-encode from decoded module must match byte-for-byte.
			bc2, err := decodedMod.EncodeBytecodeVersion(ver)
			if err != nil {
				t.Fatalf("re-encode(%s): %v", ver, err)
			}
			if !bytes.Equal(bc, bc2) {
				t.Fatalf("round-trip bytecode mismatch for %s", ver)
			}

			// Re-parse printed text and re-encode must match byte-for-byte.
			reparsed, err := ParseString(text)
			if err != nil {
				t.Fatalf("re-parse(%s): %v", ver, err)
			}
			bc3, err := reparsed.EncodeBytecodeVersion(ver)
			if err != nil {
				t.Fatalf("re-encode reparsed(%s): %v", ver, err)
			}
			if !bytes.Equal(bc, bc3) {
				t.Fatalf("re-parsed bytecode mismatch for %s", ver)
			}
		})
	}
}

func TestOptHintsNonEntryRefused(t *testing.T) {
	m := &Module{
		Name: "bad",
		Functions: []*Function{{
			Name:     "f",
			Entry:    false,
			OptHints: "<sm_103 = {occupancy = 2}>",
			Operations: []*Operation{
				{OpCode: "cuda_tile.return"},
			},
		}},
	}
	if _, err := m.EncodeBytecode(); !errors.Is(err, ErrUnsupportedASTEncoding) {
		t.Fatalf("non-entry OptHints err = %v, want ErrUnsupportedASTEncoding", err)
	}
}

func TestParseFuncHeaderInlineLoc(t *testing.T) {
	src := `cuda_tile.module @inline_loc_mod {
  cuda_tile.func @helper(%x: !cuda_tile.tile<f32>) -> !cuda_tile.tile<f32> loc("kernel.py":12:4) {
    cuda_tile.return %x : !cuda_tile.tile<f32>
  }
}`
	mod, err := ParseString(src)
	if err != nil {
		t.Fatalf("ParseString: %v", err)
	}
	if len(mod.Functions) != 1 {
		t.Fatalf("len(Functions) = %d, want 1", len(mod.Functions))
	}
	fn := mod.Functions[0]
	if len(fn.Returns) != 1 || fn.Returns[0] != "!cuda_tile.tile<f32>" {
		t.Fatalf("fn.Returns = %q, want [!cuda_tile.tile<f32>]", fn.Returns)
	}
}
