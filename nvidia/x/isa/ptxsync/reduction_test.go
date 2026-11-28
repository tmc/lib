package ptxsync

import (
	"os"
	"strings"
	"testing"
)

func TestCheckParamLoad(t *testing.T) {
	tests := []struct {
		name, body string
		want       []uint8
		reason     string
	}{
		{
			name: "ld_param_scalar",
			body: ".reg .b64 %rd<2>; .reg .b32 %r<2>; ld.param.b64 %rd0, [p0]; ld.param.u32 %r0, [p1]; bar.sync 0; ret;",
			want: []uint8{0},
		},
		{
			name: "ld_param_offset",
			body: ".reg .b64 %rd<2>; ld.param.b64 %rd0, [p0+8]; bar.sync 0; ret;",
			want: []uint8{0},
		},
		{
			name:   "ld_param_guarded_rejected",
			body:   ".reg .pred %p; .reg .b64 %rd0; @%p ld.param.b64 %rd0, [p0]; bar.sync 0; ret;",
			reason: "unmodeled instruction ld.param.b64",
		},
		{
			name:   "ld_global_rejected",
			body:   ".reg .b64 %rd<2>; ld.global.b64 %rd0, [%rd1]; bar.sync 0; ret;",
			reason: "unmodeled instruction ld.global.b64",
		},
		{
			name:   "ld_param_volatile_rejected",
			body:   ".reg .b64 %rd0; ld.param.volatile.b64 %rd0, [p0]; bar.sync 0; ret;",
			reason: "unmodeled instruction ld.param.volatile.b64",
		},
		{
			name:   "ld_param_indirect_rejected",
			body:   ".reg .b64 %rd<2>; ld.param.b64 %rd0, [%rd1]; bar.sync 0; ret;",
			reason: "unmodeled instruction ld.param.b64",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			src := []byte(header + ".visible .entry k(.param .u64 p0, .param .u32 p1) {\n" + tt.body + "\n}\n")
			reports, err := Check(src)
			if err != nil {
				t.Fatal(err)
			}
			if len(reports) != 1 {
				t.Fatalf("got %d reports, want 1", len(reports))
			}
			r := reports[0]
			if tt.reason != "" {
				if r.Status != Unknown || len(r.Findings) == 0 || !strings.Contains(r.Findings[0].Reason, tt.reason) {
					t.Fatalf("report = %+v, want UNKNOWN containing %q", r, tt.reason)
				}
				return
			}
			if r.Status != Checked || len(r.Barriers) != len(tt.want) {
				t.Fatalf("report = %+v, want CHECKED with barriers %v", r, tt.want)
			}
		})
	}
}

const validWarpSmemReductionPTX = `.version 9.5
.target sm_121a
.address_size 64
.visible .entry ScaledFP8GEMV(
	.param .u64 p_x,
	.param .u64 p_w,
	.param .u64 p_s,
	.param .u64 p_y,
	.param .u32 p_k,
	.param .u32 p_n
) {
	.reg .pred %p<10>;
	.reg .b32 %r<24>;
	.reg .b64 %rd<8>;
	.shared .align 4 .b8 s_sum[128];
	ld.param.b64 %rd0, [p_x];
	ld.param.b64 %rd1, [p_w];
	ld.param.b64 %rd2, [p_s];
	ld.param.b64 %rd3, [p_y];
	ld.param.b32 %r9, [p_k];
	ld.param.b32 %r10, [p_n];
	mov.u32 %r1, %ctaid.x;
	setp.ge.s32 %p1, %r1, %r10;
	@%p1 bra $L_exit;
	mov.u32 %r2, %tid.x;
	and.b32 %r3, %r2, 31;
	shr.u32 %r4, %r2, 5;
	setp.eq.b64 %p2, %rd2, 0;
	mov.b32 %r11, 0f3F800000;
	@%p2 bra $L_after_scale;
	ld.global.nc.b32 %r11, [%rd2];
$L_after_scale:
	mov.b32 %r12, 0f00000000;
	shfl.sync.down.b32 %r13|%p3, %r12, 16, 31, -1;
	add.f32 %r14, %r12, %r13;
	shfl.sync.down.b32 %r15|%p4, %r14, 1, 31, -1;
	add.f32 %r16, %r14, %r15;
	setp.ne.b32 %p5, %r3, 0;
	@%p5 bra $L_after_store;
	shl.b32 %r17, %r4, 2;
	mov.b32 %r18, s_sum;
	add.s32 %r19, %r18, %r17;
	st.shared.b32 [%r19], %r16;
$L_after_store:
	bar.sync 0;
	setp.ge.u32 %p6, %r3, 4;
	mov.b32 %r20, 0f00000000;
	@%p6 bra $L_after_load;
	shl.b32 %r21, %r3, 2;
	mov.b32 %r22, s_sum;
	add.s32 %r23, %r22, %r21;
	ld.shared.b32 %r20, [%r23];
$L_after_load:
	setp.ne.b32 %p7, %r4, 0;
	@%p7 bra $L_after_warp0;
	shfl.sync.down.b32 %r13|%p8, %r20, 16, 31, -1;
	add.f32 %r20, %r20, %r13;
$L_after_warp0:
	setp.ne.b32 %p9, %r2, 0;
	@%p9 bra $L_exit;
	st.global.b32 [%rd3], %r20;
$L_exit:
	ret;
}
`

func TestCheckReduction(t *testing.T) {
	t.Run("positive_warp_smem_reduction", func(t *testing.T) {
		reports, err := CheckReduction([]byte(validWarpSmemReductionPTX))
		if err != nil {
			t.Fatal(err)
		}
		if len(reports) != 1 {
			t.Fatalf("got %d reports, want 1", len(reports))
		}
		r := reports[0]
		if r.Status != Checked {
			t.Fatalf("status = %s findings = %+v, want CHECKED", r.Status, r.Findings)
		}
		if len(r.Barriers) != 1 || r.Barriers[0].ID != 0 {
			t.Fatalf("barriers = %+v, want [ID=0]", r.Barriers)
		}
		if len(r.WarpSyncs) != 3 {
			t.Fatalf("warpSyncs = %v, want 3 shfl.sync lines", r.WarpSyncs)
		}
		if !r.SharedSync {
			t.Fatalf("SharedSync = false, want true")
		}
	})

	t.Run("positive_nvrtc_pragma_and_debug_section", func(t *testing.T) {
		withMeta := strings.Replace(validWarpSmemReductionPTX, "\tbar.sync 0;\n", "\t.pragma \"nounroll\";\n\tbar.sync 0;\n", 1) +
			"\n\t.section\t.debug_str { .b8 0 }\n"
		reports, err := CheckReduction([]byte(withMeta))
		if err != nil {
			t.Fatal(err)
		}
		if len(reports) != 1 || reports[0].Status != Checked {
			t.Fatalf("reports = %+v, want CHECKED", reports)
		}
	})

	t.Run("negative_non_debug_section_rejected", func(t *testing.T) {
		withBadSec := validWarpSmemReductionPTX + "\n.section .custom_raw { .b8 0 }\n"
		reports, err := CheckReduction([]byte(withBadSec))
		if err != nil {
			t.Fatal(err)
		}
		if len(reports) != 1 || reports[0].Status != Unknown {
			t.Fatalf("reports = %+v, want UNKNOWN for non-debug opaque section", reports)
		}
	})

	negatives := []struct {
		name   string
		mutate func(string) string
		reason string
	}{
		{
			name: "missing_bar_sync_between_smem_store_and_load",
			mutate: func(s string) string {
				return strings.Replace(s, "\tbar.sync 0;\n", "", 1)
			},
			reason: "shared load reachable from shared store without full-CTA barrier",
		},
		{
			name: "bar_sync_under_warp_divergent_branch",
			mutate: func(s string) string {
				return strings.Replace(s,
					"\tshfl.sync.down.b32 %r13|%p8, %r20, 16, 31, -1;\n",
					"\tbar.sync 1;\n\tshfl.sync.down.b32 %r13|%p8, %r20, 16, 31, -1;\n", 1)
			},
			reason: "bar.sync under non-CTA-uniform control flow",
		},
		{
			name: "shfl_under_lane_divergent_branch",
			mutate: func(s string) string {
				return strings.Replace(s,
					"\tst.shared.b32 [%r19], %r16;\n",
					"\tshfl.sync.down.b32 %r13|%p8, %r16, 1, 31, -1;\n\tst.shared.b32 [%r19], %r16;\n", 1)
			},
			reason: "shfl.sync under lane-divergent control flow",
		},
		{
			name: "shfl_partial_mask",
			mutate: func(s string) string {
				return strings.Replace(s, "shfl.sync.down.b32 %r13|%p3, %r12, 16, 31, -1;",
					"shfl.sync.down.b32 %r13|%p3, %r12, 16, 31, 65535;", 1)
			},
			reason: "full-warp mask",
		},
		{
			name: "bar_sync_under_data_branch",
			mutate: func(s string) string {
				return strings.Replace(s,
					"\tld.global.nc.b32 %r11, [%rd2];\n",
					"\tld.global.nc.b32 %r11, [%rd2];\n\tsetp.eq.b32 %p2, %r11, 0;\n\t@%p2 bra $L_after_scale;\n\tbar.sync 2;\n", 1)
			},
			reason: "bar.sync under non-CTA-uniform control flow",
		},
		{
			name: "unmodeled_atomic_ordering_gap",
			mutate: func(s string) string {
				return strings.Replace(s,
					"\tst.global.b32 [%rd3], %r20;\n",
					"\tatom.global.add.u32 %r11, [%rd3], 1;\n", 1)
			},
			reason: "memory order and scope pairing are unproved",
		},
	}

	for _, tc := range negatives {
		t.Run(tc.name, func(t *testing.T) {
			reports, err := CheckReduction([]byte(tc.mutate(validWarpSmemReductionPTX)))
			if err != nil {
				t.Fatal(err)
			}
			if len(reports) != 1 {
				t.Fatalf("got %d reports, want 1", len(reports))
			}
			r := reports[0]
			if r.Status != Unknown || len(r.Findings) == 0 || !strings.Contains(r.Findings[0].Reason, tc.reason) {
				t.Fatalf("report = %+v, want UNKNOWN containing %q", r, tc.reason)
			}
		})
	}

	t.Run("positive_compiler_emitted_shuffle_reduce", func(t *testing.T) {
		src, err := os.ReadFile("../sass/testdata/lowering.sm121a.ptx")
		if err != nil {
			t.Fatal(err)
		}
		reports, err := CheckReduction(src)
		if err != nil {
			t.Fatal(err)
		}
		var found *ReductionReport
		for i := range reports {
			if reports[i].Entry == "_Z13shuffleReducePfPKfi" {
				found = &reports[i]
				break
			}
		}
		if found == nil {
			t.Fatalf("_Z13shuffleReducePfPKfi not found in reports: %+v", reports)
		}
		if found.Status != Checked || len(found.WarpSyncs) != 5 {
			t.Fatalf("report = %+v, want CHECKED with 5 shfl.sync lines", found)
		}
	})

	t.Run("negative_divergent_join_and_unmodeled_sync", func(t *testing.T) {
		const probeHead = `.version 9.0
.target sm_121a
.address_size 64
.visible .entry probe(
	.param .u64 p_y
) {
	.reg .pred %p<4>;
	.reg .b32 %r<16>;
	.reg .b64 %rd<4>;
	.reg .f32 %f<16>;
	.shared .align 4 .b8 s[512];
	ld.param.b64 %rd0, [p_y];
	mov.u32 %r2, %tid.x;
`
		cases := []struct {
			name   string
			body   string
			reason string
		}{
			{
				name: "tid_divergent_join_guards_barsync",
				body: `	mov.u32 %r5, 0;
	setp.eq.u32 %p1, %r2, 0;
	@%p1 bra $L1;
	mov.u32 %r5, 1;
$L1:
	setp.eq.u32 %p2, %r5, 0;
	@%p2 bra $L2;
	bar.sync 0;
$L2:
	ret;
}`,
				reason: "bar.sync under non-CTA-uniform control flow",
			},
			{
				name: "data_divergent_join_guards_barsync",
				body: `	ld.global.u32 %r6, [%rd0];
	mov.u32 %r5, 0;
	setp.eq.u32 %p1, %r6, 0;
	@%p1 bra $L1;
	mov.u32 %r5, 1;
$L1:
	setp.eq.u32 %p2, %r5, 0;
	@%p2 bra $L2;
	bar.sync 0;
$L2:
	ret;
}`,
				reason: "bar.sync under non-CTA-uniform control flow",
			},
			{
				name: "mma_sync_aligned_under_data_branch",
				body: `	ld.global.u32 %r6, [%rd0];
	setp.eq.u32 %p1, %r6, %r2;
	@%p1 bra $L1;
	mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%f0,%f1,%f2,%f3}, {%r10,%r11}, {%r12}, {%f4,%f5,%f6,%f7};
$L1:
	bar.sync 0;
	ret;
}`,
				reason: "unmodeled collective or sync instruction",
			},
			{
				name: "wgmma_fence_under_data_branch",
				body: `	ld.global.u32 %r6, [%rd0];
	setp.eq.u32 %p1, %r6, %r2;
	@%p1 bra $L1;
	wgmma.fence.sync.aligned;
$L1:
	bar.sync 0;
	ret;
}`,
				reason: "unmodeled collective or sync instruction",
			},
			{
				name: "ld_volatile_shared_rejected",
				body: `	mov.u32 %r8, s;
	ld.volatile.shared.u32 %r7, [%r8];
	bar.sync 0;
	ret;
}`,
				reason: "volatile memory ordering is unproved",
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				reports, err := CheckReduction([]byte(probeHead + tc.body + "\n"))
				if err != nil {
					t.Fatal(err)
				}
				if len(reports) != 1 {
					t.Fatalf("got %d reports, want 1", len(reports))
				}
				r := reports[0]
				if r.Status != Unknown || len(r.Findings) == 0 || !strings.Contains(r.Findings[0].Reason, tc.reason) {
					t.Fatalf("report = %+v, want UNKNOWN containing %q", r, tc.reason)
				}
			})
		}
	})
}
