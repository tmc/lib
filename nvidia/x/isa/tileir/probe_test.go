package tileir_test

import (
	"bytes"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// TestProbeModule checks that the bytes Probe loads are the module its
// comment shows, as package tileir encodes and decodes it.
func TestProbeModule(t *testing.T) {
	const src = "cuda_tile.module @m {\n  cuda_tile.entry @probe() {\n    cuda_tile.return\n  }\n}\n"
	mod, err := tileir.ParseString(src)
	if err != nil {
		t.Fatal(err)
	}
	want, err := mod.EncodeBytecodeVersion(tileir.BytecodeVersion{Major: 13, Minor: 4})
	if err != nil {
		t.Fatal(err)
	}
	if got := []byte(tileir.ProbeModule); !bytes.Equal(got, want) {
		t.Errorf("probe module is\n%q\nwant the encoding of the module in its comment\n%q", got, want)
	}
	if _, err := tileir.DecodeBytecodeBytes([]byte(tileir.ProbeModule)); err != nil {
		t.Errorf("decode probe module: %v", err)
	}
}
