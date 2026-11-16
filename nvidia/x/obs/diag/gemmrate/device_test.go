package gemmrate_test

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"math"
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/obs/diag/gemmrate"
)

var out = flag.String("gemmrate.out", "", "file to write one JSON line per result to; created or truncated")

// A line is one record of the -gemmrate.out file: a result, or a
// configuration the device does not support.
type line struct {
	gemmrate.Result
	Unsupported string `json:",omitempty"`
}

// TestGEMMRate measures 4096^3 BF16, FP8 and NVFP4 products with one input pair
// and with a ring of eight. It fails if a correctness check fails or a rate
// is not positive; an unsupported FP8 or NVFP4 product is recorded, with
// the error and its cuBLASLt status text, not failed.
func TestGEMMRate(t *testing.T) {
	dev, _ := cudatest.RequireOwned(context.Background(), t)

	var w *json.Encoder
	if *out != "" {
		f, err := os.Create(*out)
		if err != nil {
			t.Fatal(err)
		}
		defer func() {
			if err := f.Close(); err != nil {
				t.Error(err)
			}
		}()
		w = json.NewEncoder(f)
	}
	emit := func(l line) {
		if w == nil {
			return
		}
		if err := w.Encode(l); err != nil {
			t.Fatal(err)
		}
	}

	for _, precision := range []string{gemmrate.BF16, gemmrate.FP8, gemmrate.NVFP4} {
		for _, ring := range []int{1, 8} {
			cfg := gemmrate.Config{M: 4096, N: 4096, K: 4096, Precision: precision, Runs: 50, Warmup: 20, Ring: ring}
			res, err := gemmrate.Run(dev, cfg)
			if precision != gemmrate.BF16 && errors.Is(err, gemmrate.ErrUnsupported) {
				t.Logf("%s ring %d: %v", precision, ring, err)
				emit(line{Result: gemmrate.Result{Config: cfg}, Unsupported: err.Error()})
				continue
			}
			if err != nil {
				t.Fatal(err)
			}
			if len(res.TFLOPS) != cfg.Runs {
				t.Fatalf("%s ring %d: %d rates, want %d", precision, ring, len(res.TFLOPS), cfg.Runs)
			}
			for i, r := range res.TFLOPS {
				if !(r > 0) || math.IsInf(r, 0) {
					t.Fatalf("%s ring %d: run %d rate %v", precision, ring, i, r)
				}
			}
			t.Logf("%s ring %d on %s: median %.2f min %.2f max %.2f TFLOPS; %s", precision, ring, res.Device, res.Median, res.Min, res.Max, res.Algorithm)
			emit(line{Result: res})
		}
	}
}
