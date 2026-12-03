package mxfp8gemm

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

// mxgSyncPTX returns a 4-warp, 2-stage PTX model of mxfp8gemm.cu's mbarrier
// and tcgen05 protocol. When syncBeforeCommit is true, warp 1 reconverges with
// bar.warp.sync after its full[s] wait and before lane 0 commits empty[s];
// when false, it reproduces the pre-fix race where bar.warp.sync follows the
// lane-0 commit.
func mxgSyncPTX(syncBeforeCommit bool) string {
	preSync := ""
	if syncBeforeCommit {
		preSync = "\tbar.warp.sync 0xffffffff;\n"
	}
	return fmt.Sprintf(`.version 8.8
.target sm_100a
.address_size 64

.visible .entry mxg_sync_model(
	.param .u32 mxg_kt,
	.param .align 64 .b8 mxg_tm_w[128],
	.param .align 64 .b8 mxg_tm_x[128]
)
.reqntid 128, 1, 1
{
	.reg .pred %%p<12>;
	.reg .b32 %%r<32>;
	.reg .b64 %%rd<8>;
	.shared .align 8 .b64 full[2];
	.shared .align 8 .b64 empty[2];
	.shared .align 8 .b64 accum;
	.shared .align 128 .b8 sA[16384];
	.shared .align 128 .b8 sB[4096];
	.shared .align 4 .b32 tslot;

	ld.param.u32 %%r1, [mxg_kt];
	mov.u32 %%r2, %%tid.x;
	shr.u32 %%r3, %%r2, 5;
	and.b32 %%r4, %%r2, 31;

	setp.ne.u32 %%p1, %%r2, 0;
	@%%p1 bra $L_init_done;
	mbarrier.init.shared::cta.b64 [full], 2;
	mbarrier.init.shared::cta.b64 [full+8], 2;
	mbarrier.init.shared::cta.b64 [empty], 1;
	mbarrier.init.shared::cta.b64 [empty+8], 1;
	mbarrier.init.shared::cta.b64 [accum], 1;
	fence.mbarrier_init.release.cluster;
$L_init_done:
	bar.sync 0;

	ld.shared.b32 %%r20, [tslot];
	mov.b64 %%rd1, mxg_tm_w;
	mov.b64 %%rd2, mxg_tm_x;
	mov.b64 %%rd3, 0;
	mov.b64 %%rd4, 0;
	mov.u32 %%r10, 0;

	// Warp 0 lane 0: TMA operand producer.
	setp.ne.u32 %%p2, %%r2, 0;
	@%%p2 bra $L_check_w2;
	mov.u32 %%r5, 0;
$L_w0_loop:
	setp.ge.u32 %%p3, %%r5, %%r1;
	@%%p3 bra $L_epilogue;
	and.b32 %%r6, %%r5, 1;
	shl.b32 %%r7, %%r6, 3;
	setp.lt.u32 %%p4, %%r5, 2;
	@%%p4 bra $L_w0_tma;
	shr.u32 %%r8, %%r5, 1;
	sub.u32 %%r8, %%r8, 1;
	and.b32 %%r8, %%r8, 1;
	mov.u32 %%r11, empty;
	add.u32 %%r11, %%r11, %%r7;
$L_w0_wait:
	mbarrier.try_wait.parity.shared::cta.b64 %%p5, [%%r11], %%r8;
	@!%%p5 bra $L_w0_wait;
$L_w0_tma:
	mov.u32 %%r12, full;
	add.u32 %%r12, %%r12, %%r7;
	mbarrier.arrive.expect_tx.shared::cta.b64 _, [%%r12], 20480;
	mov.u32 %%r13, 0;
	cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [sA], [%%rd1, {%%r13, %%r13}], [%%r12];
	cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [sB], [%%rd2, {%%r13, %%r13}], [%%r12];
	add.u32 %%r5, %%r5, 1;
	bra.uni $L_w0_loop;

	// Warp 2: scale producer (all 32 lanes wait on empty[s], __syncwarp, lane 0 arrives on full[s]).
$L_check_w2:
	setp.ne.u32 %%p2, %%r3, 2;
	@%%p2 bra $L_check_w1;
	mov.u32 %%r5, 0;
$L_w2_loop:
	setp.ge.u32 %%p3, %%r5, %%r1;
	@%%p3 bra $L_epilogue;
	and.b32 %%r6, %%r5, 1;
	shl.b32 %%r7, %%r6, 3;
	setp.lt.u32 %%p4, %%r5, 2;
	@%%p4 bra $L_w2_arrive;
	shr.u32 %%r8, %%r5, 1;
	sub.u32 %%r8, %%r8, 1;
	and.b32 %%r8, %%r8, 1;
	mov.u32 %%r11, empty;
	add.u32 %%r11, %%r11, %%r7;
$L_w2_wait:
	mbarrier.try_wait.parity.shared::cta.b64 %%p5, [%%r11], %%r8;
	@!%%p5 bra $L_w2_wait;
$L_w2_arrive:
	fence.proxy.async.shared::cta;
	bar.warp.sync 0xffffffff;
	setp.ne.u32 %%p6, %%r4, 0;
	@%%p6 bra $L_w2_next;
	mov.u32 %%r12, full;
	add.u32 %%r12, %%r12, %%r7;
	mbarrier.arrive.shared::cta.b64 _, [%%r12];
$L_w2_next:
	add.u32 %%r5, %%r5, 1;
	bra.uni $L_w2_loop;

	// Warp 1: MMA consumer (all 32 lanes wait on full[s], lane 0 issues tcgen05 and commits empty[s] / accum).
$L_check_w1:
	setp.ne.u32 %%p2, %%r3, 1;
	@%%p2 bra $L_epilogue;
	mov.u32 %%r5, 0;
$L_w1_loop:
	setp.ge.u32 %%p3, %%r5, %%r1;
	@%%p3 bra $L_w1_done;
	and.b32 %%r6, %%r5, 1;
	shl.b32 %%r7, %%r6, 3;
	shr.u32 %%r8, %%r5, 1;
	and.b32 %%r8, %%r8, 1;
	mov.u32 %%r12, full;
	add.u32 %%r12, %%r12, %%r7;
$L_w1_wait:
	mbarrier.try_wait.parity.shared::cta.b64 %%p5, [%%r12], %%r8;
	@!%%p5 bra $L_w1_wait;
%s	setp.ne.u32 %%p6, %%r4, 0;
	@%%p6 bra $L_w1_after_commit;
	setp.ne.u32 %%p7, %%r5, 0;
	tcgen05.mma.cta_group::1.kind::f16 [%%r20], %%rd3, %%rd4, %%r10, %%p7;
	mov.u32 %%r11, empty;
	add.u32 %%r11, %%r11, %%r7;
	tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%%r11];
$L_w1_after_commit:
	bar.warp.sync 0xffffffff;
	add.u32 %%r5, %%r5, 1;
	bra.uni $L_w1_loop;
$L_w1_done:
	setp.ne.u32 %%p6, %%r4, 0;
	@%%p6 bra $L_w1_exit;
	tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [accum];
$L_w1_exit:
	bar.warp.sync 0xffffffff;

	// Epilogue: all 4 warps wait on accum, reconverge, and load TMEM.
$L_epilogue:
	mbarrier.try_wait.parity.shared::cta.b64 %%p8, [accum], 0;
	@!%%p8 bra $L_epilogue;
	bar.warp.sync 0xffffffff;
	shl.b32 %%r21, %%r2, 16;
	add.u32 %%r22, %%r20, %%r21;
	tcgen05.ld.sync.aligned.32x32b.x1.b32 {%%r23}, [%%r22];
	tcgen05.wait::ld.sync.aligned;
	bar.sync 0;
	ret;
}
`, preSync)
}

// TestGroupedGEMMSyncProtocol checks mxfp8gemm's 4-warp mbarrier/tcgen05
// protocol with layout.CheckSync. When warp 1 commits empty[s] from lane 0
// before bar.warp.sync, a ring wrap (KT > S) lets full[s] advance past the
// phase a lagging lane is waiting on; placing bar.warp.sync before lane 0's
// commit makes CheckSync accept the protocol with no assumptions.
func TestGroupedGEMMSyncProtocol(t *testing.T) {
	tests := []struct {
		name             string
		syncBeforeCommit bool
		kt               int64
		want             layout.SyncVerdict
	}{
		{"fixed no wrap", true, 2, layout.SyncAccepted},
		{"fixed ring wraps", true, 3, layout.SyncAccepted},
		{"missing syncwarp no wrap", false, 2, layout.SyncAccepted},
		{"missing syncwarp ring wraps", false, 3, layout.SyncRejected},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m, err := ptx.ParseString(mxgSyncPTX(tt.syncBeforeCommit))
			if err != nil {
				t.Fatal(err)
			}
			launch := layout.SyncLaunch{
				Block: [3]int{128, 1, 1},
				Args:  map[string]int64{"mxg_kt": tt.kt},
				TensorBytes: map[string]int64{
					"mxg_tm_w": 16384,
					"mxg_tm_x": 4096,
				},
			}
			r, err := layout.CheckSync(m.Kernels[0], launch)
			if err != nil {
				t.Fatal(err)
			}
			if r.Verdict != tt.want {
				t.Fatalf("verdict %s (witness %+v), want %s", r.Verdict, r.Witness, tt.want)
			}
			if tt.want == layout.SyncRejected {
				if r.Witness == nil || r.Witness.Check != layout.SyncCheckWait {
					t.Fatalf("witness %+v, want %s", r.Witness, layout.SyncCheckWait)
				}
				if th := r.Roles[r.Events[r.Witness.Events[0]].Role].Threads; !slices.Equal(th, []int{33}) {
					t.Fatalf("witness wait by threads %v, want [33] (warp 1 lane 1)", th)
				}
				return
			}
			if len(r.Assumptions) != 0 {
				t.Fatalf("accepted with assumptions %v", r.Assumptions)
			}
		})
	}
}

// TestGroupedGEMMLagLane runs a ring-wrapping configuration (K=384, Stages=2,
// so KT=3 > S=2) with warp 1's lane 1 held at the start of its parity wait.
// The fixed kernel must match the reference. Removing the __syncwarp()
// before warp 1's lane-0 commit must deadlock in mbarrier wait.
func TestGroupedGEMMLagLane(t *testing.T) {
	t.Parallel()
	g := GroupedGEMM{Name: "mxg_lag", N: 128, K: 384, Tile: 16, Stages: 2, Out: BF16}
	p := newProblem(17, g, 32, []int32{0, 20, 32}, 110, 140)
	// Lag only the consumer. If warp 2's lane 1 also lags at empty[0],
	// its warp cannot finish refilling full[0] until that lane runs.
	// The consumer could then observe full[0] before the refill.
	flags := []string{"-DEG_EMU_LAG_LANE=(threadIdx.x / 32 == 1 ? 1 : -1)"}

	t.Run("fixed", func(t *testing.T) {
		t.Parallel()
		out, err := p.emulateFlags(t, "", flags)
		if err != nil {
			t.Fatal(err)
		}
		worst, err := p.check(out)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("fixed kernel: worst %.3g of the bound", worst)
	})

	t.Run("missing syncwarp deadlocks", func(t *testing.T) {
		t.Parallel()
		src := p.source(t)
		const fixedBlock = "            mxg_bar_wait(&full[s], (kt / S) & 1);\n" +
			"            // Every lane must leave the full[s] wait before lane 0 releases the\n" +
			"            // stage: once KT > S, a lagging lane could see full[s] advance past\n" +
			"            // the waited phase and deadlock.\n" +
			"            __syncwarp();\n" +
			"            mxg_fence_after();\n"
		const buggyBlock = "            mxg_bar_wait(&full[s], (kt / S) & 1);\n" +
			"            mxg_fence_after();\n"
		mut := strings.Replace(src, fixedBlock, buggyBlock, 1)
		if mut == src {
			t.Fatalf("expected fixed __syncwarp block not found in mxfp8gemm.cu")
		}
		_, err := p.emulateFlags(t, mut, flags)
		if err == nil {
			t.Fatal("missing-__syncwarp mutant unexpectedly succeeded with warp 1 lane 1 held")
		}
		if !strings.Contains(err.Error(), "deadlock in mbarrier wait") {
			t.Fatalf("missing-__syncwarp mutant failed with %v, want deadlock in mbarrier wait", err)
		}
		t.Logf("mutant rejected as expected: %.200s", err)
	})
}
