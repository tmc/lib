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
			src := EmitCUDALowerWarpSpecPTXPreview("cross_ws_pdl_mega", 4, 24, 4, 232, slots, pdl, true, nil)
			// Only thread zero initializes and fences the ring. All threads
			// join at the CTA barrier before using it.
			const guard = `mov.u32 %thread, %tid.x;
    setp.ne.u32 %not_first, %thread, 0;
    @%not_first bra ring_ready;`
			const join = `fence.mbarrier_init.release.cluster;
ring_ready:
    bar.sync 0;`
			_, rest, ok := strings.Cut(src, guard)
			if !ok {
				t.Fatal("missing thread-zero guard")
			}
			ring, _, ok := strings.Cut(rest, join)
			if !ok {
				t.Fatal("missing release fence or CTA barrier")
			}
			const op = "mbarrier.init.shared.b64"
			if strings.Count(ring, op) != 2*slots || strings.Count(src, op) != 2*slots {
				t.Fatalf("want two guarded initializers per slot, got:\n%s", src)
			}
			findings, err := ptxhazard.CheckPTX([]byte(src))
			if err != nil {
				t.Fatal(err)
			}
			for _, f := range findings {
				if f.Rule == "mbarrier-init" {
					t.Errorf("%s:%d: %s: %s", f.Function, f.Line, f.Rule, f.Message)
				}
			}
		})
	}
}
