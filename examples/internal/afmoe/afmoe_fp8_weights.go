package afmoe

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// A row starts with its little-endian float32 scale and continues with one
// E4M3FN byte per column. All row starts are float32-aligned.
func fp8MatrixBytes(rows, cols int) (int, error) {
	if rows < 1 || cols < 4 || cols%4 != 0 || cols > math.MaxInt-4 || rows > math.MaxInt/(cols+4) {
		return 0, fmt.Errorf("invalid FP8 matrix shape %d x %d", rows, cols)
	}
	return rows * (cols + 4), nil
}

func streamFP8Rows(r io.Reader, rows, cols int, src, dst []byte, write func(int, []byte) error) error {
	if _, err := fp8MatrixBytes(rows, cols); err != nil {
		return err
	}
	stride := cols + 4
	chunk := min(len(src)/cols/2, len(dst)/stride)
	if chunk < 1 {
		return fmt.Errorf("FP8 staging must hold one complete row")
	}
	for start := 0; start < rows; start += chunk {
		n := min(rows-start, chunk)
		in := src[:n*cols*2]
		if _, err := io.ReadFull(r, in); err != nil {
			return fmt.Errorf("read BF16 rows at %d: %w", start, err)
		}
		for i := range n {
			if err := encodeExpertRow(dst[i*stride:(i+1)*stride], in[i*cols*2:(i+1)*cols*2]); err != nil {
				return fmt.Errorf("quantize row %d: %w", start+i, err)
			}
		}
		if err := write(start*stride, dst[:n*stride]); err != nil {
			return err
		}
	}
	return nil
}

func encodeExpertRow(dst, src []byte) error {
	var absMax uint16
	for i := 0; i < len(src); i += 2 {
		bits := binary.LittleEndian.Uint16(src[i:]) & 0x7fff
		if bits >= 0x7f80 {
			return fmt.Errorf("nonfinite BF16 weight at column %d", i/2)
		}
		absMax = max(absMax, bits)
	}
	maxValue := math.Float32frombits(uint32(absMax) << 16)
	scale := float32(1)
	if absMax != 0 {
		scale = max(maxValue/fp8E4M3MaxFinite, math.SmallestNonzeroFloat32)
	}
	binary.LittleEndian.PutUint32(dst, math.Float32bits(scale))
	for i := 0; i < len(src); i += 2 {
		value := math.Float32frombits(uint32(binary.LittleEndian.Uint16(src[i:])) << 16)
		dst[4+i/2] = cuda.E4M3bits(value / scale)
	}
	return nil
}
