package afmoe

import (
	"bytes"
	"encoding/binary"
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestStreamFP8Rows(t *testing.T) {
	// Stream separate rows, each with its own scale.
	weights := [][]uint16{{0x3f80, 0xbf80, 0x3f00, 0x8000}, {0x4000, 0xc000, 0x3f80, 0}}
	var src, dst []byte
	for _, row := range weights {
		for _, x := range row {
			src = binary.LittleEndian.AppendUint16(src, x)
		}
	}
	err := streamFP8Rows(bytes.NewReader(src), 2, 4, make([]byte, 8), make([]byte, 8), func(offset int, chunk []byte) error {
		if offset != len(dst) || len(chunk) != 8 {
			t.Fatalf("write at %d with %d bytes", offset, len(chunk))
		}
		dst = append(dst, chunk...)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	for i, row := range weights {
		encoded := dst[i*8 : (i+1)*8]
		scale := math.Float32frombits(binary.LittleEndian.Uint32(encoded))
		if got, want := scale, float32(i+1)/448; got != want {
			t.Errorf("row %d: scale %g, want %g", i, got, want)
		}
		for j, x := range row {
			value := math.Float32frombits(uint32(x) << 16)
			got := cuda.E4M3frombits(encoded[4+j]) * scale
			if got != value || math.Signbit(float64(got)) != math.Signbit(float64(value)) {
				t.Errorf("row %d column %d: got %g want %g", i, j, got, value)
			}
		}
	}
}

func TestStreamFP8RejectsNonfiniteAndShort(t *testing.T) {
	for _, input := range [][]byte{{0x80, 0x7f, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}} {
		err := streamFP8Rows(bytes.NewReader(input), 1, 4, make([]byte, 8), make([]byte, 8), func(_ int, _ []byte) error {
			t.Fatal("unexpected upload")
			return nil
		})
		if err == nil {
			t.Fatalf("accepted invalid weights %x", input)
		}
	}
}
