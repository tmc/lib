package ptxhazard

import (
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudahazard"
)

func TestPTXFunctions(t *testing.T) {
	const src = `.version 8.0
.target sm_90
.address_size 64
.extern .func external();
.func first() {
  .shared .align 8 .b64 b;
  mbarrier.arrive.expect_tx.release.cluster.shared::cluster.b64 _, [b], 16;
  ret;
}
.entry second() {
  .reg .pred p;
  .reg .b32 lane;
  .shared .align 8 .b64 b;
  {
    mov.u32 lane, %laneid;
    setp.eq.u32 p, lane, 0;
    @!p bra skip;
    mbarrier.init.shared.b64 [b], 1;
  }
skip:
  ret;
}
`
	fs, err := CheckPTX([]byte(src))
	if err != nil {
		t.Fatal(err)
	}
	if len(fs) != 1 {
		t.Fatalf("findings = %+v, want one dangling expect_tx", fs)
	}
	f := fs[0]
	if f.Function != "first" || f.Line != 7 || f.Rule != ruleExpect || f.Scope != cudahazard.ScopeCluster || f.Space != cudahazard.MemoryDSMEM {
		t.Errorf("finding = %+v, want first:7, %s, cluster/DSMEM", f, ruleExpect)
	}
}

func TestPTXParseError(t *testing.T) {
	if fs, err := CheckPTX([]byte(".entry unfinished() {")); err == nil || len(fs) != 0 {
		t.Fatalf("CheckPTX(unfinished) = %v, %v", fs, err)
	}
}
