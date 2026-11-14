package kernelrank_test

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

// The write-mix record, testdata/gb10-wmix.json, is the same bytes as
// nvidia/x/cudaprobe/bwprobe/testdata/gb10-wmix.json at f9679e3b0: a
// stream that writes 3.125%, 9.375% or 25% of the bytes it moves, beside
// the read-only stream and the copy in the same processes, alone on 8 to
// 48 SMs of one GB10. No fact is loaded from it. It is why a launch that
// reads more than it writes is priced as a copy and a read-only stream,
// and only up to [kernelrank.MaxWriteShare] written.
const wmixSHA256 = "8e3a4e27f59754b2b26a423dea7783d718611e0d19fc8990a82f922c6caa03d5"

// TestWriteMixRecord checks that the record says what the pricing
// assumes: at every share and SM count it measured, the median over
// processes of the time predicted by adding read and write times (read
// rate from the stream, write cost from the copy) over the time measured
// is within the record's band of 2.8%, and the largest share it measured
// is [kernelrank.MaxWriteShare].
func TestWriteMixRecord(t *testing.T) {
	b, err := os.ReadFile("testdata/gb10-wmix.json")
	if err != nil {
		t.Fatal(err)
	}
	if sum := sha256.Sum256(b); hex.EncodeToString(sum[:]) != wmixSHA256 {
		t.Fatalf("record sha256 %x, want %s", sum, wmixSHA256)
	}
	var r struct {
		Ratios []struct {
			Of            string
			Basis         string
			SMs           int
			WriteFraction float64 `json:"write_fraction"`
			Ratio         struct{ Median float64 }
		}
	}
	if err := json.Unmarshal(b, &r); err != nil {
		t.Fatal(err)
	}
	cells, largest := 0, 0.0
	for _, x := range r.Ratios {
		if x.Basis != "reference" {
			continue
		}
		cells++
		largest = max(largest, x.WriteFraction)
		if q := x.Ratio.Median; math.Abs(q-1) > 0.028 {
			t.Errorf("%s on %d SMs (%.4f written): Q median %.4f, outside the band of 2.8%%", x.Of, x.SMs, x.WriteFraction, q)
		}
	}
	if cells != 18 {
		t.Errorf("%d cells on the reference basis, want 18 (3 shares on 6 SM counts)", cells)
	}
	if math.Abs(largest-kernelrank.MaxWriteShare) > 1e-3 {
		t.Errorf("largest write share measured %.5f, MaxWriteShare %g", largest, kernelrank.MaxWriteShare)
	}
}
