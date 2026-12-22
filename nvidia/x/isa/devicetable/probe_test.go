package devicetable

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudahazard/ptxhazard"
)

// Check both the emitted barrier protocol and the hazard analyzer verdict.
func TestMBarrierProbeProtocol(t *testing.T) {
	fixtures := Fixtures()
	for _, tt := range []struct {
		feature, target string
		steps           []string
	}{
		{"mbarrier", "sm_80", []string{
			".reqntid 128, 1, 1",
			"mov.u32 %r0, %tid.x;",
			"setp.eq.u32 %p0, %r0, 0;",
			"@%p0 mbarrier.init.shared.b64 [%rd1], 128;",
			"bar.sync 0;",
			"mbarrier.arrive.shared.b64",
			"mbarrier.test_wait.",
		}},
		{"mbarriertx", "sm_90a", []string{
			".reqntid 128, 1, 1",
			"mov.u32 %r1, 1024;",
			"mov.u32 %r0, %tid.x;",
			"setp.eq.u32 %p0, %r0, 0;",
			"@%p0 mbarrier.init.shared::cta.b64 [%rd1], 128;",
			"@%p0 fence.mbarrier_init.release.cluster;",
			"bar.sync 0;",
			"mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%rd1], %r1;",
			"mbarrier.arrive.expect_tx.release.cluster.shared::cta.b64 %rd2, [%rd1], %r1;",
			"add.u32 %r1, %r1, %r1;",
			"mbarrier.complete_tx.relaxed.cta.shared::cta.b64 [%rd1], %r1;",
			"mbarrier.try_wait.parity.",
		}},
	} {
		t.Run(tt.feature, func(t *testing.T) {
			src := strings.ReplaceAll(fixtures[tt.feature], targetPlaceholder, tt.target)
			findings, err := ptxhazard.CheckPTX([]byte(src))
			if err != nil {
				t.Fatal(err)
			}
			for _, f := range findings {
				if f.Rule == "mbarrier-init" || f.Rule == "dangling-expect-tx" {
					t.Errorf("line %d: %s: %s", f.Line, f.Rule, f.Message)
				}
			}
			if n := strings.Count(src, "mbarrier.init."); n != 1 {
				t.Fatalf("got %d barrier initializers, want 1", n)
			}
			steps := tt.steps
			for line := range strings.Lines(src) {
				if strings.HasPrefix(strings.TrimSpace(line), steps[0]) {
					steps = steps[1:]
					if len(steps) == 0 {
						return
					}
				}
			}
			t.Errorf("probe is missing %q or emits it out of order", steps[0])
		})
	}
}
