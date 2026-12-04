package mega

import (
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudahazard/ptxhazard"
)

func TestWarpSpecPreviewMBarrierInit(t *testing.T) {
	for _, pdl := range []bool{false, true} {
		t.Run(fmt.Sprintf("pdl=%t", pdl), func(t *testing.T) {
			const slots = 3
			ptx := EmitCUDALowerWarpSpecPTXPreview("cross_ws_pdl_mega", 4, 24, 4, 232, slots, pdl, true, nil)
			if n := strings.Count(ptx, "mbarrier.init.shared.b64"); n != 2*slots {
				t.Fatalf("got %d initializers, want full and empty barriers for each of %d slots", n, slots)
			}
			findings, err := ptxhazard.CheckPTX([]byte(ptx))
			if err != nil {
				t.Fatal(err)
			}
			for _, f := range findings {
				if f.Rule == "mbarrier-init" {
					t.Errorf("%s:%d: %s: %s", f.Function, f.Line, f.Rule, f.Message)
				}
			}
			// Only the initializing thread fences. All threads join at bar.sync.
			lastInit := strings.LastIndex(ptx, "mbarrier.init.shared.b64")
			if !strings.Contains(ptx[lastInit:], "    fence.mbarrier_init.release.cluster;\nring_ready:\n    bar.sync 0;") {
				t.Error("missing release fence followed by CTA barrier after ring initialization")
			}
		})
	}
}
