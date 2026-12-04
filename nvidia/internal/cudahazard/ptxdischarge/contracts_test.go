package ptxdischarge

import (
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudahazard/ptxhazard"
)

// TestContractFiles checks that the stated contracts in testdata parse
// and apply to the kernels they name.
func TestContractFiles(t *testing.T) {
	const pack = "_ZN9deep_gemm20pack_fp32_into_ue8m0ILj1ELj512ELj128ELj16ELb1ELb0EEEvPfPjS2_jjjjj"
	for _, tt := range []struct {
		file     string
		entry    string
		products int
	}{
		{"deepgemm-490.json", pack, 0},
		{"deepgemm-490-small.json", pack, 1},
	} {
		k, err := ptxhazard.ReadContractFiles([]string{filepath.Join("testdata", "contracts", tt.file)})
		if err != nil {
			t.Fatal(err)
		}
		c := k.ForEntry(tt.entry)
		if c == nil {
			t.Errorf("%s: no contract for %s", tt.file, tt.entry)
			continue
		}
		if len(c.Products) != tt.products || c.Block[0] != (ptxhazard.Interval{Lo: 512, Hi: 512}) {
			t.Errorf("%s: %+v", tt.file, c)
		}
	}
}
