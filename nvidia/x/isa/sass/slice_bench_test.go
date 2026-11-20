package sass_test

import (
	"encoding/hex"
	"errors"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// v41Contract returns the cubin image and decoded ds4_v41_quantize of
// testdata/slice, whose long arithmetic chains once made the parameter
// slice behind Contract take minutes.
func v41Contract(tb testing.TB) (*sass.CubinImage, *sass.Function) {
	text, err := os.ReadFile("testdata/slice/ds4_v41_ops.sm_121a.cubin.hex")
	if err != nil {
		tb.Fatal(err)
	}
	raw, err := hex.DecodeString(strings.Join(strings.Fields(string(text)), ""))
	if err != nil {
		tb.Fatal(err)
	}
	im, err := sass.OpenCubin(raw)
	if err != nil {
		tb.Fatal(err)
	}
	d, err := sass.DecodeCUBINFunction(raw, "ds4_v41_quantize")
	if errors.Is(err, sass.ErrNoISATables) {
		sass.SkipWithoutISATables(tb, err)
	}
	if err != nil {
		tb.Fatal(err)
	}
	return im, d.Function("ds4_v41_quantize")
}

// TestContractSliceBounded fails if Contract on ds4_v41_quantize is slow
// enough that the test times out, as it did when the slice was
// exponential.
func TestContractSliceBounded(t *testing.T) {
	im, fn := v41Contract(t)
	if _, err := im.Contract(fn, "ds4_v41_quantize"); err != nil {
		t.Fatal(err)
	}
}

func BenchmarkContractV41Quantize(b *testing.B) {
	im, fn := v41Contract(b)
	for b.Loop() {
		if _, err := im.Contract(fn, "ds4_v41_quantize"); err != nil {
			b.Fatal(err)
		}
	}
}
