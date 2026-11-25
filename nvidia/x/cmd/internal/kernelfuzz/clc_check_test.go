package kernelfuzz

import (
	"github.com/tmc/lib/nvidia/x/cmd/internal/sasstest"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/contract"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// Synthetic protocol controls exercise the static gate, including the scope
// rule for multicast. They do not establish assembler acceptance.
const clcControlPTX = `.version 8.8
.target sm_103a
.address_size 64
.visible .entry k() {
    .reg .b32 %r;
    .reg .b64 %bar, %addr;
    .reg .b128 %response;
    .reg .pred %ready, %ok;
    mbarrier.arrive.expect_tx.shared::cta.b64 _, [%bar], 16;
    clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%addr], [%bar];
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %ready, [%bar], 0;
    ld.shared.b128 %response, [%addr];
    clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %ok, %response;
    @%ok clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %r, %response;
    ret;
}
`

func TestCLCPTXContract(t *testing.T) {
	const plain = "complete_tx::bytes.b128"
	const multi = "complete_tx::bytes.multicast::cluster::all.b128"
	multicast := strings.ReplaceAll(clcControlPTX, plain, multi)
	const expect = "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%bar], 16;"
	const wait = "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %ready, [%bar], 0;"
	const query = "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %ok, %response;"
	for _, tt := range []struct {
		name, ptx, want string
	}{
		{"single CTA", clcControlPTX, ""},
		{"multicast", strings.ReplaceAll(multicast, "acquire.cta.", "acquire.cluster."), ""},
		{"Hopper", strings.ReplaceAll(clcControlPTX, "sm_103a", "sm_90a"), "clc_unsupported_target"},
		{"old ISA", strings.ReplaceAll(clcControlPTX, ".version 8.8", ".version 8.5"), "clc_unsupported_target"},
		{"no expect", strings.ReplaceAll(clcControlPTX, expect, "// "+expect), "clc_mbarrier_expect_missing"},
		{"missing wait", strings.ReplaceAll(clcControlPTX, wait, ""), "clc_mbarrier_wait_missing"},
		{"wrong wait barrier", strings.ReplaceAll(clcControlPTX, wait, strings.ReplaceAll(wait, "[%bar]", "[%other]")), "clc_mbarrier_wait_missing"},
		{"wrong scope", multicast, "clc_multicast_scope"},
		{"unguarded", strings.ReplaceAll(clcControlPTX, query, ""), "clc_query_unguarded"},
		{"guard for another response", strings.ReplaceAll(clcControlPTX, query, strings.ReplaceAll(query, "%response", "%other")), "clc_query_unguarded"},
		{"condition ignored", strings.ReplaceAll(clcControlPTX, "@%ok ", ""), "clc_query_unguarded"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			req := GateRequest{KernelName: "k", TargetArch: "sm_103a", PTX: []byte(tt.ptx)}
			r, err := RunHostGate(t.Context(), req)
			if err != nil || r.Pass != (tt.want == "") || r.PTXSHA256 == "" {
				t.Fatalf("RunHostGate = %+v, %v", r, err)
			}
			if tt.want != "" && !slices.Equal(r.RejectReasons, []string{tt.want}) {
				t.Fatalf("rejections = %v, want %s", r.RejectReasons, tt.want)
			}
		})
	}
}

func TestCLCLoweringSurvival(t *testing.T) {
	dis, err := sass.ParseString(sasstest.Listing("k", "NOP") + sasstest.Listing("other", "UGETNEXTWORKID.SELFCAST"))
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct{ entry, want string }{{"k", "clc_lowering_missing"}, {"other", ""}} {
		got := checkGateEntryOpcodes(dis, tt.entry, "sm_103a", true)
		if (len(got) == 0 && tt.want != "") || (len(got) > 0 && !slices.Equal(got, []string{tt.want})) {
			t.Fatalf("entry %s = %v, want %q", tt.entry, got, tt.want)
		}
	}
}

func TestCLCSmallGrid(t *testing.T) {
	for _, tt := range []struct {
		grid contract.Dim3
		want bool
	}{
		{contract.Dim3{X: 76, Y: 2, Z: 1}, true},
		{contract.Dim3{X: 77, Y: 2, Z: 1}, false},
		{contract.Dim3{X: 1 << 31, Y: 1 << 31, Z: 16}, false},
		{contract.Dim3{}, false},
	} {
		req := GateRequest{DeviceSMCount: 152, Launch: &contract.HostLaunch{Grid: tt.grid}}
		if got := clcGridTooSmall(req); got != tt.want {
			t.Errorf("grid %v = %v, want %v", tt.grid, got, tt.want)
		}
		c := contract.LaunchContract{Grid: contract.DimBounds{Max: tt.grid}}
		r, err := RunHostGate(t.Context(), GateRequest{
			KernelName: "k", TargetArch: "sm_103a", PTX: []byte(clcControlPTX), DeviceSMCount: 152, Contract: &c,
		})
		if err != nil || slices.Contains(r.RejectReasons, "clc_grid_too_small") != tt.want {
			t.Errorf("gate grid %v = %+v, %v", tt.grid, r, err)
		}
	}
}
