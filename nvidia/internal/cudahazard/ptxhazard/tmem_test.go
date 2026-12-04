package ptxhazard

import (
	"fmt"
	"strings"
	"testing"
)

func TestTMEMWait(t *testing.T) {
	// The caller supplies a live TMEM address, an initialized shared
	// handback barrier, and a warp-uniform choice.
	const header = `.version 9.0
.target %s
.address_size 64
.func release_tile(.reg .b32 %%addr, .reg .b32 %%bar, .reg .u32 %%choice) {
    .reg .b32 %%data;
    .reg .pred %%p;
    setp.eq.u32 %%p, %%choice, 0;
    mov.b32 %%data, 0;
`
	const (
		ld     = "tcgen05.ld.sync.aligned.16x64b.x1.b32 {%data}, [%addr];\n"
		st     = "tcgen05.st.sync.aligned.16x64b.x1.b32 [%addr], {%data};\n"
		waitLD = "tcgen05.wait::ld.sync.aligned;\n"
		waitST = "tcgen05.wait::st.sync.aligned;\n"
		fence  = "tcgen05.fence::before_thread_sync;\n"
		arrive = "mbarrier.arrive.shared::cta.b64 _, [%bar];\n"
	)
	for _, tt := range []struct {
		name, target, before, signal string
		want                         string
	}{
		{"positive", "sm_100a", ld + fence, arrive, "wait::ld"},
		{"negative", "sm_100a", ld + waitLD + fence, arrive, ""},
		{"store", "sm_100f", st, arrive, "wait::st"},
		{"store-wait", "sm_100f", st + waitST + fence, arrive, ""},
		{"different-wait", "sm_100a", ld + waitST, arrive, "wait::ld"},
		{"both-kinds", "sm_100a", ld + st + waitLD, arrive, "wait::st"},
		{"wait-too-early", "sm_100a", waitLD + ld, arrive, "wait::ld"},
		{"bypass-wait", "sm_100a", ld + "@%p bra handoff;\n" + waitLD + "handoff:\n", arrive, "wait::ld"},
		{"unreachable-load", "sm_100a", "bra handoff;\n" + ld + "handoff:\n", arrive, ""},
		{"warp-guard", "sm_100a", "@%p " + ld, "@!%p " + arrive, ""},
		{"loop-carried", "sm_100a", "bra issue;\nissue_again:\n", arrive + "issue:\n" + ld + "@%p bra issue_again;\n", "wait::ld"},
		// Synthetic PTX checks the rule filter separately from ptxas target validation.
		{"bare-target", "sm_100", ld, arrive, "wait::ld"},
		{"hopper", "sm_90a", ld, arrive, ""},
		{"sm103-load", "sm_103a", ld + fence, arrive, "wait::ld"},
		{"sm103-store", "sm_103a", st, arrive, "wait::st"},
		{"sm103f-load", "sm_103f", ld, arrive, "wait::ld"},
		{"sm110-store", "sm_110a", st, arrive, "wait::st"},
		{"sm103-negative", "sm_103a", ld + waitLD + fence, arrive, ""},
		{"consumer-blackwell", "sm_120a", st, arrive, ""},
		{"drop", "sm_100a", st, "mbarrier.arrive_drop.shared.b64 _, [%bar];\n", "wait::st"},
		{"mma-completion", "sm_100a", st, "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%bar];\n", ""},
		{"transaction-arrival", "sm_100a", ld, "mbarrier.arrive.expect_tx.shared.b64 _, [%bar], 8;\n", "wait::ld"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			prefix := fmt.Sprintf(header, tt.target) + tt.before
			findings, err := CheckPTX([]byte(prefix + tt.signal + "ret;\n}\n"))
			if err != nil {
				t.Fatal(err)
			}
			n := 0
			for _, f := range findings {
				if f.Rule != ruleTMEM {
					continue
				}
				n++
				if wantLine := strings.Count(prefix, "\n") + 1; f.Line != wantLine || !strings.Contains(f.Message, tt.want) || f.Function != "release_tile" {
					t.Errorf("got %+v, want release_tile line %d with %q", f, wantLine, tt.want)
				}
			}
			if tt.want == "" && n != 0 || tt.want != "" && n != 1 {
				t.Errorf("got %d TMEM findings, want wait %q", n, tt.want)
			}
		})
	}
}
