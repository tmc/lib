package devicetable

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudahazard/ptxhazard"
)

func TestMBarrierProbeHazards(t *testing.T) {
	for _, tt := range []struct {
		feature, target, rule string
		ops                   []string // instruction prefixes in protocol order
	}{
		{"mbarrier", "sm_80", "mbarrier-init", []string{
			".reqntid 128, 1, 1", "mov.u32 %r0, %tid.x;", "setp.eq.u32 %p0, %r0, 0;",
			"@%p0 mbarrier.init.", "bar.sync 0;", "mbarrier.arrive.", "mbarrier.test_wait.",
		}},
		{"mbarriertx", "sm_90a", "mbarrier-init", []string{
			".reqntid 128, 1, 1", "mov.u32 %r0, %tid.x;", "setp.eq.u32 %p0, %r0, 0;",
			"@%p0 mbarrier.init.", "@%p0 fence.mbarrier_init.release.cluster;", "bar.sync 0;", "mbarrier.expect_tx.",
		}},
		{"mbarriertx", "sm_90a", "dangling-expect-tx", []string{
			"mov.u32 %r1, 1024;",
			"mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%rd1], %r1;",
			"mbarrier.arrive.expect_tx.release.cluster.shared::cta.b64 %rd2, [%rd1], %r1;",
			"add.u32 %r1, %r1, %r1;",
			"mbarrier.complete_tx.relaxed.cta.shared::cta.b64 [%rd1], %r1;",
			"mbarrier.try_wait.parity.",
		}},
	} {
		t.Run(tt.feature+"/"+tt.rule, func(t *testing.T) {
			src := strings.ReplaceAll(Fixtures()[tt.feature], targetPlaceholder, tt.target)
			if n := strings.Count(src, "mbarrier.init."); n != 1 {
				t.Fatalf("got %d barrier initializers, want 1", n)
			}
			findings, err := ptxhazard.CheckPTX([]byte(src))
			if err != nil {
				t.Fatal(err)
			}
			for _, f := range findings {
				if f.Rule == tt.rule {
					t.Errorf("line %d: %s: %s", f.Line, f.Rule, f.Message)
				}
			}
			ops := tt.ops
			for line := range strings.SplitSeq(src, "\n") {
				if strings.HasPrefix(strings.TrimSpace(line), ops[0]) {
					ops = ops[1:]
					if len(ops) == 0 {
						return
					}
				}
			}
			t.Errorf("probe protocol is missing %q or emits it out of order", ops[0])
		})
	}
}
