package layout

import (
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

const reductionKernelPTX = `.version 9.5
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

func TestCheckSyncWarpSmemReduction(t *testing.T) {
	launch := SyncLaunch{
		Block: [3]int{128, 1, 1},
		Grid:  [3]int{1024, 1, 1},
		CTA:   [3]int{0, 0, 0},
		Args:  map[string]int64{"p_k": 5120, "p_n": 1024},
	}

	t.Run("positive_accepts_cta0_and_cta1023", func(t *testing.T) {
		m, err := ptx.ParseBytes([]byte(reductionKernelPTX))
		if err != nil {
			t.Fatal(err)
		}
		for _, cta := range []int{0, 1023} {
			l := launch
			l.CTA = [3]int{cta, 0, 0}
			r, err := CheckSync(m.Kernels[0], l)
			if err != nil {
				t.Fatalf("cta=%d: %v", cta, err)
			}
			if r.Verdict != SyncAccepted {
				t.Fatalf("cta=%d: verdict=%s witness=%+v, want accepted", cta, r.Verdict, r.Witness)
			}
		}
	})

	t.Run("negative_divergent_shfl_rejected", func(t *testing.T) {
		bad := strings.Replace(reductionKernelPTX,
			"\tst.shared.b32 [%r19], %r16;\n",
			"\tshfl.sync.down.b32 %r13|%p8, %r16, 1, 31, -1;\n\tst.shared.b32 [%r19], %r16;\n", 1)
		m, err := ptx.ParseBytes([]byte(bad))
		if err != nil {
			t.Fatal(err)
		}
		r, err := CheckSync(m.Kernels[0], launch)
		if err != nil {
			t.Fatal(err)
		}
		if r.Verdict != SyncUnsupported || r.Witness == nil || !strings.Contains(r.Witness.Message, "shfl.sync") {
			t.Fatalf("verdict=%s witness=%+v, want unsupported shfl.sync mismatch", r.Verdict, r.Witness)
		}
	})

	t.Run("negative_divergent_barsync_rejected", func(t *testing.T) {
		bad := strings.Replace(reductionKernelPTX,
			"\tshfl.sync.down.b32 %r13|%p8, %r20, 16, 31, -1;\n",
			"\tbar.sync 1;\n\tshfl.sync.down.b32 %r13|%p8, %r20, 16, 31, -1;\n", 1)
		m, err := ptx.ParseBytes([]byte(bad))
		if err != nil {
			t.Fatal(err)
		}
		r, err := CheckSync(m.Kernels[0], launch)
		if err != nil {
			t.Fatal(err)
		}
		if r.Verdict != SyncUnsupported || r.Witness == nil || !strings.Contains(r.Witness.Message, "bar.sync 1") {
			t.Fatalf("verdict=%s witness=%+v, want unsupported bar.sync 1 mismatch", r.Verdict, r.Witness)
		}
	})

	t.Run("negative_data_branch_wrapping_barsync_rejected", func(t *testing.T) {
		bad := strings.Replace(reductionKernelPTX,
			"\tld.global.nc.b32 %r11, [%rd2];\n",
			"\tld.global.nc.b32 %r11, [%rd2];\n\tbar.sync 2;\n", 1)
		m, err := ptx.ParseBytes([]byte(bad))
		if err != nil {
			t.Fatal(err)
		}
		r, err := CheckSync(m.Kernels[0], launch)
		if err != nil {
			t.Fatal(err)
		}
		if r.Verdict != SyncUnsupported || r.Witness == nil || !strings.Contains(r.Witness.Message, "depends on data") {
			t.Fatalf("verdict=%s witness=%+v, want unsupported data-dependent branch", r.Verdict, r.Witness)
		}
	})

	t.Run("negative_data_hammock_forbidden_ops", func(t *testing.T) {
		const hammockHead = `.version 9.0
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
	ld.param.u64 %rd0, [p_y];
	mov.u32 %r2, %tid.x;
	ld.global.u32 %r6, [%rd0];
	setp.eq.u32 %p1, %r6, %r2;
	@%p1 bra $L1;
`
		const hammockTail = `$L1:
	bar.sync 0;
	ret;
}
`
		for _, tc := range []struct {
			name string
			body string
		}{
			{"mma_sync_aligned", "\tmma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%f0,%f1,%f2,%f3}, {%r10,%r11}, {%r12}, {%f4,%f5,%f6,%f7};\n"},
			{"wgmma_fence_sync_aligned", "\twgmma.fence.sync.aligned;\n"},
			{"ld_volatile_shared", "\tmov.u32 %r8, s;\n\tld.volatile.shared.u32 %r7, [%r8];\n"},
			{"setmaxnreg", "\tsetmaxnreg.inc.sync.aligned.u32 168;\n"},
			{"griddepcontrol", "\tgriddepcontrol.wait;\n"},
			{"multimem", "\tmultimem.ld_reduce.relaxed.sys.global.add.f32 %f0, [%rd0];\n"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				m, err := ptx.ParseBytes([]byte(hammockHead + tc.body + hammockTail))
				if err != nil {
					t.Fatalf("parse: %v", err)
				}
				r, err := CheckSync(m.Kernels[0], SyncLaunch{Block: [3]int{128, 1, 1}, Grid: [3]int{1, 1, 1}})
				if err != nil {
					t.Fatalf("CheckSync: %v", err)
				}
				if r.Verdict != SyncUnsupported || r.Witness == nil || !strings.Contains(r.Witness.Message, "depends on data") {
					t.Fatalf("%s: verdict=%s witness=%+v, want unsupported (depends on data)", tc.name, r.Verdict, r.Witness)
				}
			})
		}
	})

	t.Run("positive_compiler_emitted_shuffle_reduce", func(t *testing.T) {
		src, err := os.ReadFile("../../isa/sass/testdata/lowering.sm121a.ptx")
		if err != nil {
			t.Fatal(err)
		}
		m, err := ptx.ParseBytes(src)
		if err != nil {
			t.Fatal(err)
		}
		var kern *ptx.Kernel
		for _, k := range m.Kernels {
			if k.Name == "_Z13shuffleReducePfPKfi" {
				kern = k
				break
			}
		}
		if kern == nil {
			t.Fatal("_Z13shuffleReducePfPKfi not found in lowering.sm121a.ptx")
		}
		r, err := CheckSync(kern, SyncLaunch{
			Block: [3]int{128, 1, 1},
			Grid:  [3]int{1, 1, 1},
			Args:  map[string]int64{"_Z13shuffleReducePfPKfi_param_2": 128},
		})
		if err != nil {
			t.Fatal(err)
		}
		if r.Verdict != SyncAccepted {
			t.Fatalf("verdict=%s witness=%+v, want accepted", r.Verdict, r.Witness)
		}
	})

	t.Run("no_barriers_verdict_preserved", func(t *testing.T) {
		const noBarPTX = `.version 9.0
.target sm_121a
.address_size 64
.visible .entry noop() {
	.reg .b32 %r<2>;
	mov.u32 %r0, %tid.x;
	add.u32 %r1, %r0, 1;
	ret;
}
`
		m, err := ptx.ParseBytes([]byte(noBarPTX))
		if err != nil {
			t.Fatal(err)
		}
		r, err := CheckSync(m.Kernels[0], SyncLaunch{Block: [3]int{32, 1, 1}})
		if err != nil {
			t.Fatal(err)
		}
		if r.Verdict != SyncNoBarriers {
			t.Fatalf("verdict=%s, want %s", r.Verdict, SyncNoBarriers)
		}
	})
}
