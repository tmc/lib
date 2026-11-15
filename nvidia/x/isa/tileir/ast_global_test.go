package tileir

import (
	"fmt"
	"strings"
	"testing"
)

// TestParseGlobalSection reads global sections as a file of 13.2, whose
// globals have four fields, and of 13.3, which adds the visibility and
// the constant flag, holds them (BytecodeReader.cpp:2868-2945). The
// encoder writes no global before 13.3: this is the reader of a file
// another producer wrote.
func TestParseGlobalSection(t *testing.T) {
	strs := []string{"g"}
	types := []Type{NewTile([]int64{2}, Int32)}
	constants := [][]byte{{8, 1, 0, 0, 0, 2, 0, 0, 0}}
	v132, v133 := BytecodeVersion{Major: 13, Minor: 2}, BytecodeVersion{Major: 13, Minor: 3}
	for _, tt := range []struct {
		name    string
		payload []byte
		version BytecodeVersion
		want    string // the global printed, or the error
	}{
		{"13.2", []byte{1, 0, 0, 0, 8}, v132, `cuda_tile.global @g {alignment = 8, value = dense<"0x0100000002000000">} : !cuda_tile.tile<2xi32>`},
		{"13.3", []byte{1, 0, 0, 0, 4, 1, 1}, v133, `cuda_tile.global @g {alignment = 4, constant, symbol_visibility = private, value = dense<"0x0100000002000000">} : !cuda_tile.tile<2xi32>`},
		{"13.3 public", []byte{1, 0, 0, 0, 4, 0, 1}, v133, `cuda_tile.global @g {alignment = 4, constant, value = dense<"0x0100000002000000">} : !cuda_tile.tile<2xi32>`},
		{"13.2 with flags", []byte{1, 0, 0, 0, 4, 0, 1}, v132, "trailing bytes"},
		{"13.3 without flags", []byte{1, 0, 0, 0, 4}, v133, "truncated global"},
		{"bad flag", []byte{1, 0, 0, 0, 4, 2, 0}, v133, "invalid global visibility"},
		{"bad name", []byte{1, 1, 0, 0, 4}, v132, "invalid global name"},
		{"two at 13.2", []byte{2, 0, 0, 0, 8, 0, 0, 0, 16}, v132, `cuda_tile.global @g {alignment = 16, value = dense<"0x0100000002000000">} : !cuda_tile.tile<2xi32>`},
		{"two at 13.3", []byte{2, 0, 0, 0, 8, 0, 0, 0, 0, 0, 16, 1, 1}, v133, `cuda_tile.global @g {alignment = 16, constant, symbol_visibility = private, value = dense<"0x0100000002000000">} : !cuda_tile.tile<2xi32>`},
	} {
		globals, err := parseGlobalSection(tt.payload, strs, types, constants, tt.version)
		got := ""
		if err != nil {
			got = err.Error()
		} else {
			// The last global: one more shows, as does a field misread.
			mg := moduleGlobals(&BytecodeModule{Globals: globals})
			got = mg[len(mg)-1].String()
			if n := tt.payload[0]; len(mg) != int(n) {
				got = fmt.Sprintf("%d globals, want %d", len(mg), n)
			}
		}
		if !strings.Contains(got, tt.want) {
			t.Errorf("%s: got %s, want %s", tt.name, got, tt.want)
		}
	}
}
