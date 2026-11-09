package cudasample

import (
	"fmt"
	"strings"
	"testing"
)

// TestArgmaxTileMatchesKernel checks that ArgmaxBlocks sizes the grid with
// the tile the kernel reads.
func TestArgmaxTileMatchesKernel(t *testing.T) {
	if want := fmt.Sprintf("#define ARGMAX_TILE %d\n", argmaxTile); !strings.Contains(ArgmaxKernelTemplate, want) {
		t.Fatalf("kernel lacks %q", want)
	}
	for _, tt := range []struct{ n, want int }{{0, 1}, {1, 1}, {2048, 1}, {2049, 2}, {128256, 63}} {
		if got := ArgmaxBlocks(tt.n); got != uint32(tt.want) {
			t.Errorf("ArgmaxBlocks(%d) = %d, want %d", tt.n, got, tt.want)
		}
	}
}
