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
			// Only thread zero initializes and fences the ring. All threads
			// join at the CTA barrier before using it.
			const guard = `mov.u32 %thread, %tid.x;
    setp.ne.u32 %not_first, %thread, 0;
    @%not_first bra ring_ready;`
			const join = `fence.mbarrier_init.release.cluster;
ring_ready:
    bar.sync 0;`
			_, rest, ok := strings.Cut(ptx, guard)
			if !ok {
				t.Fatal("missing thread-zero guard")
			}
			ring, _, ok := strings.Cut(rest, join)
			if !ok {
				t.Fatal("missing release fence followed by CTA barrier after ring initialization")
			}
			if n := strings.Count(ring, "mbarrier.init.shared.b64"); n != 2*slots {
				t.Errorf("got %d initializers inside the thread-zero guard, want %d", n, 2*slots)
			}
		})
	}
}
