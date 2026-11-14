package kernelrank_test

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"testing"
)

// The shape record, testdata/gb10-shape.json, is the same bytes as
// nvidia/x/cudaprobe/bwprobe/testdata/gb10-shape.json at 519a39bd5: the
// read-only stream of the mix record (one block of 1024 threads per SM)
// against the two-stage memory step's block shape (six resident blocks
// of 256 threads per SM), in the same processes, alone on 8 to 48 SMs.
// No fact is loaded from it. It is why the memory stage is priced by
// the stream's record whatever its blocks: the shapes read within 2%.
const shapeSHA256 = "373295f52e6f6afb7619cf6ecb407793af38b15a607a3f1dddba2d3f4de46404"

// TestShapeRecord checks that the record says what the pricing assumes:
// the two-stage shape over the mix record's, within each process, has
// medians within 2% of 1 on every SM count measured.
func TestShapeRecord(t *testing.T) {
	b, err := os.ReadFile("testdata/gb10-shape.json")
	if err != nil {
		t.Fatal(err)
	}
	if sum := sha256.Sum256(b); hex.EncodeToString(sum[:]) != shapeSHA256 {
		t.Fatalf("record sha256 %x, want %s", sum, shapeSHA256)
	}
	var r struct {
		Ratios []struct {
			Of    string
			SMs   int
			Ratio struct{ Median float64 }
		}
	}
	if err := json.Unmarshal(b, &r); err != nil {
		t.Fatal(err)
	}
	seen := make(map[int]bool)
	for _, x := range r.Ratios {
		if x.Of != "narrow/mix" {
			continue
		}
		seen[x.SMs] = true
		if m := x.Ratio.Median; m < 0.98 || m > 1.02 {
			t.Errorf("narrow/mix on %d SMs: median %.4f, want within 2%% of 1", x.SMs, m)
		}
	}
	for _, k := range []int{8, 16, 24, 32, 40, 48} {
		if !seen[k] {
			t.Errorf("no narrow/mix ratio on %d SMs", k)
		}
	}
}
