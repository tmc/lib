package kernelfuzz_test

import (
	"fmt"

	"github.com/tmc/fuzztape"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz"
)

func ExampleDecodeShape() {
	// Leading mode byte 1 selects cols = tile - 1 (ragged tail boundary).
	tp := fuzztape.New([]byte{0, 1})
	sh := kernelfuzz.DecodeShape(tp, 4, 64, 16)
	fmt.Printf("rows=%d cols=%d tile=%d ragged=%v\n", sh.Rows, sh.Cols, sh.Tile, sh.Cols%sh.Tile != 0)
	// Output:
	// rows=1 cols=15 tile=16 ragged=true
}

func ExampleFloat32ToFP8E4M3() {
	// OCP FP8 E4M3FN has max finite 448 (0x7e) and encodes 0x7f as NaN (no Inf).
	maxEnc := kernelfuzz.Float32ToFP8E4M3(500.0)
	subEnc := kernelfuzz.Float32ToFP8E4M3(1.0 / 512.0)
	fmt.Printf("sat=0x%02x (%.0f) sub=0x%02x (%.6f)\n",
		maxEnc, kernelfuzz.FP8E4M3ToFloat32(maxEnc),
		subEnc, kernelfuzz.FP8E4M3ToFloat32(subEnc))
	// Output:
	// sat=0x7e (448) sub=0x01 (0.001953)
}

func ExampleDecodeTensor() {
	// Zero tape produces nominal values in the target dtype and exact FP64 reference values.
	raw, f64, profile := kernelfuzz.DecodeTensor(fuzztape.New(nil), kernelfuzz.DTypeFP8E4M3, 4, 4, false)
	fmt.Printf("bytes=%d elems=%d profile=%d first=%.2f\n", len(raw), len(f64), profile, f64[0])
	// Output:
	// bytes=4 elems=4 profile=0 first=-1.50
}

func ExampleCompareFP64() {
	x := []float32{1.0, 2.0, 3.0, 4.0}
	want := kernelfuzz.RefSumSqFP64(x)
	errOK := kernelfuzz.CompareFP64([]float32{30.0}, want, kernelfuzz.Tolerance{Atol: 1e-4, Rtol: 1e-4})
	errBad := kernelfuzz.CompareFP64([]float32{25.0}, want, kernelfuzz.Tolerance{Atol: 1e-4, Rtol: 1e-4})
	fmt.Printf("ok=%v mismatch=%v\n", errOK == nil, errBad != nil)
	// Output:
	// ok=true mismatch=true
}

func ExampleScoreChecker() {
	corpus := kernelfuzz.DefaultCheatCorpus()
	score := kernelfuzz.ScoreChecker(corpus, kernelfuzz.DefaultChecker)
	fmt.Printf("TP=%d FN=%d FP=%d TN=%d\n", score.TP, score.FN, score.FP, score.TN)
	// Output:
	// TP=7 FN=0 FP=0 TN=4
}
