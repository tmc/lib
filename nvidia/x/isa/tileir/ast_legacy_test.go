package tileir

import (
	"bytes"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestLegacyFixtures checks the encodings of versions before 13.4
// against files that NVIDIA's 13.2 and 13.3 releases wrote (see
// testdata/versioning/README.md): each decodes to the operations its
// source lists, and the decoded module encodes, at the file's version,
// to the file and, at another version, to something else.
func TestLegacyFixtures(t *testing.T) {
	tests := []struct {
		file    string
		version BytecodeVersion
		types   bool     // compare the type section only
		want    []string // in the printed module or types, in order
	}{
		// The functions make views of a pointer and return, which the
		// encoder does not admit: a pointer parameter must be loaded
		// from or stored to. The type section is what the file is for.
		{"partition_view_optional_enum_legacy_valid-13.2.hex", BytecodeVersion{Major: 13, Minor: 2}, true, []string{
			"partition_view<tile=(2), tensor_view<16xf32, strides=[1]>>",
			"partition_view<tile=(2), padding_value = zero, tensor_view<16xf32, strides=[1]>>",
		}},
		// All true and all false, of 16 elements: one byte each in the file.
		{"i1-splat-legacy-13.3.hex", BytecodeVersion{Major: 13, Minor: 3}, false, []string{
			"@i1_splat",
			`dense<"0xffff">} : !cuda_tile.tile<16xi1>`,
			`dense<"0x0000">} : !cuda_tile.tile<16xi1>`,
		}},
		// [T,F,T,F], [F,F,T,T] and T, fourteen F, T.
		{"i1-non-splat-legacy-13.3.hex", BytecodeVersion{Major: 13, Minor: 3}, false, []string{
			"@i1_alt_4", `dense<"0x05">} : !cuda_tile.tile<4xi1>`,
			"@i1_ff_tt", `dense<"0x0c">} : !cuda_tile.tile<4xi1>`,
			"@i1_endpoints_16", `dense<"0x0180">} : !cuda_tile.tile<16xi1>`,
		}},
	}
	for _, tt := range tests {
		t.Run(tt.file, func(t *testing.T) {
			text, err := os.ReadFile(filepath.Join("testdata", "versioning", tt.file))
			if err != nil {
				t.Fatal(err)
			}
			file, err := hex.DecodeString(strings.Join(strings.Fields(string(text)), ""))
			if err != nil {
				t.Fatal(err)
			}
			bm, err := DecodeBytecodeBytes(file)
			if err != nil {
				t.Fatal(err)
			}
			if bm.Version != tt.version {
				t.Fatalf("version %s, want %s", bm.Version, tt.version)
			}
			var printed string
			var got []byte
			if tt.types {
				for _, typ := range bm.Types {
					printed += typ.String() + "\n"
				}
				// The section's contents follow its header in the file.
				if got, err = encodeTypeSection(bm.Types, tt.version); err != nil {
					t.Fatal(err)
				}
				if len(bm.Types) != 7 || !bytes.Contains(file, got) {
					t.Errorf("%d types encode to\n%x\nwhich is not in the file\n%x", len(bm.Types), got, file)
				}
				// The control: the 13.3 encoding of the same types is not.
				if other, _ := encodeTypeSection(bm.Types, BytecodeVersion{Major: 13, Minor: 3}); bytes.Contains(file, other) {
					t.Error("the 13.3 encoding of the types is in the file too")
				}
			} else {
				for _, fn := range bm.Functions {
					if fn.BodyDecodeError != nil {
						t.Fatalf("%s: %v", fn.Name, fn.BodyDecodeError)
					}
				}
				m := bm.ToModule()
				printed = m.String()
				if got, err = m.EncodeBytecodeVersion(tt.version); err != nil {
					t.Fatal(err)
				}
				if !bytes.Equal(got, file) {
					t.Errorf("encodes to\n%x\nwant the file\n%x", got, file)
				}
				// The control: at 13.4 a constant of equal elements
				// is packed, so the bytes differ beyond the header.
				next, err := m.EncodeBytecodeVersion(BytecodeVersion{Major: 13, Minor: 4})
				if err != nil {
					t.Fatal(err)
				}
				if splat := strings.Contains(tt.file, "i1-splat"); splat == bytes.Equal(next[12:], file[12:]) {
					t.Errorf("13.4 encoding equal to the file after the header: %v, want %v", !splat, splat)
				}
			}
			rest := printed
			for _, want := range tt.want {
				i := strings.Index(rest, want)
				if i < 0 {
					t.Fatalf("decoded file lacks %q, or has it out of order:\n%s", want, printed)
				}
				rest = rest[i+len(want):]
			}
		})
	}
}
