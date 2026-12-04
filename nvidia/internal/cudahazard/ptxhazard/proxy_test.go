package ptxhazard

import (
	"strings"
	"testing"
)

func TestAsyncProxyFence(t *testing.T) {
	const head = `.version 8.7
.target TARGET
.address_size 64
.visible .entry put(.param .u64 out) {
	.shared .align 16 .b8 tile[128];
	.shared .align 16 .b8 other[128];
	.reg .b64 %out, %ptr, %a, %b;
	.reg .b32 %r;
	.reg .pred %p;
	.reg .f32 %f<4>;
	ld.param.u64 %out, [out];
`
	const store = "st.shared.u32 [tile], 1;\n"
	const bulk = "cp.async.bulk.global.shared::cta.bulk_group [%out], [tile], 16;"
	const fence = "fence.proxy.async.shared::cta;\n"

	for _, tt := range []struct {
		name, target, before, consumer string
		want                           bool
	}{
		{"positive", "sm_90", store, bulk, true},
		{"negative", "sm_90", store + fence, bulk, false},
		{"wrong-space", "sm_90", store + "fence.proxy.async.global;", bulk, true},
		{"cta-barrier", "sm_90", store + "bar.sync 0;", bulk, true},
		{"all-spaces", "sm_90", store + "fence.proxy.async;", bulk, false},
		{"cluster-window", "sm_90", store + "fence.proxy.async.shared::cluster;", bulk, false},
		{"cluster-store", "sm_90", "st.shared::cluster.u32 [%ptr], 1;\n" + fence, bulk, true},
		{"fresh-store", "sm_90", store + fence + store, bulk, true},
		{"other-allocation", "sm_90", "st.shared.u32 [other], 1;", bulk, false},
		{"disjoint-bytes", "sm_90", "st.shared.u32 [tile+16], 1;", bulk, false},
		{"overlapping-bytes", "sm_90", "st.shared.u32 [tile+12], 1;", bulk, true},
		{"generic-store", "sm_90", "cvta.shared.u64 %ptr, tile;\nst.u32 [%ptr], 1;", bulk, true},
		{"generic-overwritten", "sm_90", "cvta.shared.u64 %ptr, tile;\nmov.b64 %ptr, %out;\nst.u32 [%ptr], 1;", bulk, false},
		{"generic-global", "sm_90", "st.u32 [%out], 1;", bulk, false},
		{"predicated-fence", "sm_90", store + "@%p " + fence, bulk, true},
		{"conditional-pair", "sm_90", "@%p " + store + "@%p " + fence, bulk, false},
		{"branch-around-fence", "sm_90", store + "@%p bra copy;\n" + fence + "copy:", bulk, true},
		{"load-from-global", "sm_90", store, "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [tile], [%out], 16, [other];", false},
		{"copy-to-cluster", "sm_90", store, "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%ptr], [tile], 16, [other];", true},
		{"tma-store", "sm_90", store, "cp.async.bulk.tensor.1d.global.shared::cta.bulk_group [%out, {0}], [tile];", true},
		{"tma-load", "sm_90", store, "cp.async.bulk.tensor.1d.shared::cluster.global.mbarrier::complete_tx::bytes [tile], [%out, {0}], [other];", false},
		{"wgmma", "sm_90a", store, "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%f0,%f1,%f2,%f3}, %a, %b, 1, 1, 1, 0, 0;", true},
		{"wgmma-fence", "sm_90a", store, "wgmma.fence.sync.aligned;", false},
		{"tcgen05", "sm_100a", store, "tcgen05.mma.cta_group::1.kind::f16 [%r], %a, %b, %r, %p;", true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			prefix := strings.Replace(head, "TARGET", tt.target, 1) + tt.before + "\n"
			src := prefix + tt.consumer + "\nret;\n}\n"
			got, err := CheckPTX([]byte(src))
			if err != nil {
				t.Fatal(err)
			}
			line := 1 + strings.Count(prefix, "\n")
			var count int
			for _, f := range got {
				if f.Rule == ruleProxy {
					count++
					if f.Line != line || f.Function != "put" {
						t.Errorf("expected put line %d, got %+v", line, f)
					}
				}
			}
			want := 0
			if tt.want {
				want = 1
			}
			if count != want {
				t.Errorf("got %d %s findings, want %d", count, ruleProxy, want)
			}
		})
	}
}

func TestProxyFixtures(t *testing.T) {
	checkFixtures(t, "testdata/proxy", ruleProxy)
}
