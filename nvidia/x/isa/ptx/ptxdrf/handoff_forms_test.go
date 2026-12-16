package ptxdrf_test

import (
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxdrf"
)

// edit applies replacements to src in order, each exactly once.
func edit(t *testing.T, src string, oldnew ...string) string {
	t.Helper()
	for i := 0; i < len(oldnew); i += 2 {
		if !strings.Contains(src, oldnew[i]) {
			t.Fatalf("edit: %q not in source", oldnew[i])
		}
		src = strings.Replace(src, oldnew[i], oldnew[i+1], 1)
	}
	return src
}

// TestCheckTileHandoffForms checks how CheckTileHandoff classifies the
// instruction forms of a handoff: each case edits a valid producer or
// consumer and states the verdict and the finding kinds PTX implies.
func TestCheckTileHandoffForms(t *testing.T) {
	mt := ptxdrf.HandoffOptions{MultiThreadProducer: true, MultiThreadConsumer: true}
	named := mt
	named.SemParam, named.DataParam = "sem", "data"
	const (
		bar   = "bar.sync 0;"
		fence = "fence.acq_rel.gpu;"
		poll  = "ld.acquire.gpu.global.u32 %r2, [%rd2];"
		load  = "ld.global.f32 %f1, [%rd1];"
		store = "st.global.f32 [%rd1], %f1;"
		sig1  = "atom.release.gpu.global.add.u32 %r2, [%rd2], 1;"
		lane  = "setp.ne.u32 %p1, %r1, 0;"
	)
	// smem declares shared memory and an mbarrier in a consumer.
	smem := func(src string) string {
		return strings.Replace(src, "\t.reg .b64 %rd<4>;\n", "\t.reg .b64 %rd<8>;\n\t.shared .align 16 .b8 smem[1024];\n\t.shared .align 8 .b64 mbar;\n", 1)
	}
	bulkRead := "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [smem], [%rd1], 16, [mbar];"
	tests := []struct {
		name       string
		prod, cons string
		opt        ptxdrf.HandoffOptions
		want       ptxdrf.Verdict
		kinds      []ptxdrf.HandoffFindingKind // every finding kind, sorted
	}{
		// CTA barriers (PTX 9.7.15.1): bar.sync and barrier.sync
		// gather and broadcast; bar.warp.sync and bar.arrive do not,
		// nor does a barrier only some lanes run.
		{name: "prod_barrier_sync", prod: edit(t, prodP1, bar, "barrier.sync 0;"), cons: consC1, want: ptxdrf.Proved},
		{name: "prod_barrier_sync_aligned", prod: edit(t, prodP1, bar, "barrier.sync.aligned 0;"), cons: consC1, want: ptxdrf.Proved},
		{name: "prod_warp_sync", prod: edit(t, prodP1, bar, "bar.warp.sync -1;"), cons: consC1,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingGather}},
		{name: "prod_bar_arrive", prod: edit(t, prodP1, bar, "bar.arrive 0, 64;"), cons: consC1,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingGather}},
		{name: "cons_barrier_sync", prod: prodP1, cons: edit(t, consC1, bar, "barrier.sync 0;"), want: ptxdrf.Proved},
		{name: "cons_lane_guarded_bar", prod: prodP1, cons: edit(t, consC1, "L_after:\n\t"+bar, "L_after:\n\t@%p1 "+bar), want: ptxdrf.Racy,
			kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingBroadcast}},
		{name: "cons_elect_sync", prod: prodP1, cons: edit(t, consC1, lane+"\n\t@%p1 bra L_after;", "elect.sync %r3|%p3, -1;\n\t@!%p3 bra L_after;"), want: ptxdrf.Proved},
		{name: "cons_elect_sync_no_bar", prod: prodP1, cons: edit(t, consC1, lane+"\n\t@%p1 bra L_after;", "elect.sync %r3|%p3, -1;\n\t@!%p3 bra L_after;", "L_after:\n\t"+bar, "L_after:"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingBroadcast}},

		// Release fences (PTX 9.7.15.4): sc and acq_rel at .gpu or
		// wider; membar.gl and membar.sys are fence.sc. A proxy fence,
		// fence.mbarrier_init and a sync_restrict fence order no
		// generic memory across CTAs.
		{name: "prod_fence_sc", prod: edit(t, prodP2, fence, "fence.sc.gpu;"), cons: consC2, want: ptxdrf.Proved},
		{name: "prod_fence_sys", prod: edit(t, prodP2, fence, "fence.acq_rel.sys;"), cons: consC2, want: ptxdrf.Proved},
		{name: "prod_membar_sys", prod: edit(t, prodP2, fence, "membar.sys;"), cons: consC2, want: ptxdrf.Proved},
		{name: "prod_membar_cta", prod: edit(t, prodP2, fence, "membar.cta;"), cons: consC2,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingUnderscopedSync}},
		{name: "prod_fence_cluster", prod: edit(t, prodP2, fence, "fence.acq_rel.cluster;"), cons: consC2,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingUnderscopedSync}},
		{name: "prod_proxy_fence", prod: edit(t, prodP2, fence, "fence.proxy.async.global;"), cons: consC2,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingRelease}},
		{name: "prod_mbarrier_init_fence", prod: edit(t, prodP2, fence, "fence.mbarrier_init.release.cluster;"), cons: consC2,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingRelease}},
		{name: "prod_sync_restrict_fence", prod: edit(t, prodP2, fence, "fence.release.sync_restrict::shared::cluster.cluster;"), cons: consC2,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingRelease}},
		{name: "cons_membar_sys", prod: prodP2, cons: edit(t, consC2, fence, "membar.sys;"), want: ptxdrf.Proved},
		{name: "cons_membar_cta", prod: prodP2, cons: edit(t, consC2, fence, "membar.cta;"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingUnderscopedSync}},
		{name: "cons_proxy_fence", prod: prodP2, cons: edit(t, consC2, fence, "fence.proxy.async;"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingWeakConsumerPoll}},
		// Strong signals and polls (PTX 8.4.2, 8.7): an atom with no
		// scope is .gpu; a relaxed .cta access is under-scoped.
		{name: "prod_red_signal", prod: edit(t, prodP2, "atom.relaxed.gpu.global.add.u32 %r2, [%rd2], 1;", "red.relaxed.gpu.global.add.u32 [%rd2], 1;"), cons: consC2, want: ptxdrf.Proved},
		{name: "prod_relaxed_cta_signal", prod: edit(t, prodP2, "atom.relaxed.gpu.", "atom.relaxed.cta."), cons: consC2,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingUnderscopedSync}},
		{name: "cons_relaxed_cta_poll", prod: prodP2, cons: edit(t, consC2, "ld.relaxed.gpu.", "ld.relaxed.cta."),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingUnderscopedSync}},
		{name: "cons_atom_poll", prod: prodP2, cons: edit(t, consC2, "ld.relaxed.gpu.global.u32 %r2, [%rd2];", "atom.global.add.u32 %r2, [%rd2], 0;"), want: ptxdrf.Proved},
		{name: "cons_acquire_cta_poll", prod: prodP1, cons: edit(t, consC1, poll, "ld.acquire.cta.global.u32 %r2, [%rd2];"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingUnderscopedSync}},
		{name: "cons_sc_poll", prod: prodP1, cons: edit(t, consC1, poll, "ld.sc.gpu.global.u32 %r2, [%rd2];"), want: ptxdrf.Proved},

		// Async-proxy tile stores need fence.proxy.async (generic or
		// .global) before the signal (PTX 8.6); a shared::cta proxy
		// fence or another proxy does not do.
		{name: "prod_async_no_proxy_fence", prod: edit(t, prodAsyncTensorValid, "fence.proxy.async.global;", ""), cons: consC1,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingAsyncProxy}},
		{name: "prod_async_generic_proxy_fence", prod: edit(t, prodAsyncTensorValid, "fence.proxy.async.global;", "fence.proxy.async;"), cons: consC1, want: ptxdrf.Proved},
		{name: "prod_async_shared_proxy_fence", prod: edit(t, prodAsyncTensorValid, "fence.proxy.async.global;", "fence.proxy.async.shared::cta;"), cons: consC1,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingAsyncProxy}},
		{name: "prod_async_alias_proxy_fence", prod: edit(t, prodAsyncTensorValid, "fence.proxy.async.global;", "fence.proxy.alias;"), cons: consC1,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingAsyncProxy}},
		{name: "prod_async_bulk_store", prod: edit(t, prodAsyncTensorValid,
			"cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%rd1, {%r3, %r4}], [smem];", "cp.async.bulk.global.shared::cta.bulk_group [%rd1], [smem], 16;",
			"fence.proxy.async.global;", ""), cons: consC1,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingAsyncProxy}},
		{name: "prod_async_bulk_reduce", prod: edit(t, prodAsyncTensorValid,
			"cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%rd1, {%r3, %r4}], [smem];", "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.u32 [%rd1], [smem], 16;",
			"fence.proxy.async.global;", ""), cons: consC1,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingAsyncProxy}},
		// A prefetch or a bulk read into shared memory stores no tile.
		{name: "prod_async_prefetch_only", prod: edit(t, prodAsyncTensorValid,
			"cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%rd1, {%r3, %r4}], [smem];", "cp.async.bulk.prefetch.L2.global [%rd1], 16;"), cons: consC1,
			want: ptxdrf.Vacuous, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoTileAccess}},
		{name: "prod_bulk_read_before", prod: smem(edit(t, prodP1, store, bulkRead+"\n\t"+store)), cons: consC1, want: ptxdrf.Proved},

		// A bulk read of the tile into shared memory is a tile load.
		{name: "cons_bulk_read", prod: prodP1, cons: smem(edit(t, consC1, load, bulkRead)), want: ptxdrf.Proved},
		{name: "cons_bulk_read_first", prod: prodP1, cons: smem(edit(t, consC1, load, "", "mov.u32 %r1, %tid.x;", bulkRead+"\n\tmov.u32 %r1, %tid.x;")),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingLoadBeforeAcquire}},
		// A bulk store to global memory or a prefetch loads no tile.
		{name: "cons_bulk_store", prod: prodP1, cons: smem(edit(t, consC1, load, "cp.async.bulk.global.shared::cta.bulk_group [%rd1], [smem], 16;")),
			want: ptxdrf.Vacuous, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoTileAccess}},
		{name: "cons_prefetch", prod: prodP1, cons: edit(t, consC1, load, "cp.async.bulk.prefetch.L2.global [%rd1], 16;"),
			want: ptxdrf.Vacuous, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoTileAccess}},

		// State spaces: only global accesses are tile or semaphore
		// accesses, whatever their address.
		{name: "prod_shared_store_after_signal", prod: smem(edit(t, prodP1, "L_done:", "st.shared.u32 [smem], 1;\nL_done:")), cons: consC1, want: ptxdrf.Proved},
		{name: "cons_local_load_first", prod: prodP1, cons: edit(t, consC1, "\t.reg .b64 %rd<4>;\n", "\t.reg .b64 %rd<4>;\n\t.local .align 4 .b8 lbuf[16];\n",
			"mov.u32 %r1, %tid.x;", "ld.local.u32 %r3, [lbuf];\n\tmov.u32 %r1, %tid.x;"), want: ptxdrf.Proved},
		{name: "cons_const_load_first", prod: prodP1, cons: edit(t, consC1, ".visible .entry cons(", ".const .align 4 .b8 cbuf[16];\n.visible .entry cons(",
			"mov.u32 %r1, %tid.x;", "ld.const.u32 %r3, [cbuf];\n\tmov.u32 %r1, %tid.x;"), want: ptxdrf.Proved},
		{name: "prod_global_through_loaded_pointer", prod: edit(t, prodP1, store, "ld.global.u64 %rd3, [%rd1];\n\tst.global.f32 [%rd3], %f1;",
			"L_done:", "st.global.f32 [%rd3], %f1;\nL_done:"), cons: consC1,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingStoreAfterSignal}},

		// Address provenance: the parameter and constant offset of the
		// semaphore through mov, cvta, add, sub and mad.
		{name: "sem_offset_add", prod: semAt(t, prodP1, "add.u64 %rd3, %rd2, 8;", sig1), cons: semAt(t, consC1, "add.u64 %rd3, %rd2, 8;", poll), opt: named, want: ptxdrf.Proved},
		{name: "sem_offset_add_imm_first", prod: semAt(t, prodP1, "add.u64 %rd3, 8, %rd2;", sig1), cons: semAt(t, consC1, "add.u64 %rd3, %rd2, 8;", poll), opt: named, want: ptxdrf.Proved},
		{name: "sem_offset_sub", prod: semAt(t, prodP1, "sub.u64 %rd3, %rd2, 8;", sig1), cons: semAt(t, consC1, "add.u64 %rd3, %rd2, -8;", poll), opt: named, want: ptxdrf.Proved},
		{name: "sem_offset_mismatch", prod: semAt(t, prodP1, "add.u64 %rd3, %rd2, 8;", sig1), cons: semAt(t, consC1, "add.u64 %rd3, %rd2, 16;", poll), opt: named,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingSemaphoreMismatch}},
		{name: "sem_offset_sub_mismatch", prod: semAt(t, prodP1, "sub.u64 %rd3, %rd2, 8;", sig1), cons: semAt(t, consC1, "add.u64 %rd3, %rd2, 8;", poll), opt: named,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingSemaphoreMismatch}},
		{name: "sem_offset_imm_first_mismatch", prod: semAt(t, prodP1, "add.u64 %rd3, 8, %rd2;", sig1), cons: semAt(t, consC1, "add.u64 %rd3, %rd2, 16;", poll), opt: named,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingSemaphoreMismatch}},
		{name: "sem_cvta_mov", prod: semAt(t, prodP1, "cvta.to.global.u64 %rd5, %rd2;\n\tmov.u64 %rd3, %rd5;", sig1), cons: semAt(t, consC1, "mov.u64 %rd3, %rd2;", poll), opt: named, want: ptxdrf.Proved},
		{name: "sem_cvta_mov_mismatch", prod: semAt(t, prodP1, "cvta.to.global.u64 %rd5, %rd2;\n\tadd.u64 %rd3, %rd5, 4;", sig1), cons: semAt(t, consC1, "mov.u64 %rd3, %rd2;", poll), opt: named,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingSemaphoreMismatch}},
		// A register offset or mad keeps the parameter but not the
		// offset, so no mismatch can be shown.
		{name: "sem_offset_reg", prod: semAt(t, prodP1, "cvt.u64.u32 %rd4, %r1;\n\tadd.u64 %rd3, %rd2, %rd4;", sig1), cons: semAt(t, consC1, "add.u64 %rd3, %rd2, 16;", poll), opt: named, want: ptxdrf.Proved},
		{name: "sem_offset_reg_first", prod: semAt(t, prodP1, "cvt.u64.u32 %rd4, %r1;\n\tadd.u64 %rd3, %rd4, %rd2;", sig1), cons: semAt(t, consC1, "add.u64 %rd3, %rd2, 16;", poll), opt: named, want: ptxdrf.Proved},
		{name: "sem_mad", prod: semAt(t, prodP1, "cvt.u64.u32 %rd4, %r1;\n\tmad.lo.u64 %rd3, %rd4, 4, %rd2;", sig1), cons: semAt(t, consC1, "add.u64 %rd3, %rd2, 16;", poll), opt: named, want: ptxdrf.Proved},
		// A pointer loaded from memory, or computed from an immediate
		// minus the parameter, is not the parameter.
		{name: "sem_loaded_pointer", prod: semAt(t, prodP1, "ld.global.u64 %rd3, [%rd2];", sig1), cons: consC1, opt: named,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingSemaphoreMismatch}},
		{name: "sem_imm_minus_param", prod: semAt(t, prodP1, "sub.u64 %rd3, 8, %rd2;", sig1), cons: consC1, opt: named,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingSemaphoreMismatch}},
		{name: "sem_overwritten", prod: semAt(t, prodP1, "mov.u64 %rd3, %rd2;\n\tmul.lo.u64 %rd3, %rd3, 2;", sig1), cons: consC1, opt: named,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingSemaphoreMismatch}},

		// Lane identity: a predicate on %tid.x or %laneid, also through
		// and, or, xor, shl and shr, makes the poll single-lane, which
		// needs the broadcast barrier.
		{name: "lane_and", prod: prodP1, cons: edit(t, consC1, lane, "and.b32 %r3, %r1, 31;\n\tsetp.ne.u32 %p1, %r3, 0;"), want: ptxdrf.Proved},
		{name: "lane_and_no_bar", prod: prodP1, cons: edit(t, consC1, lane, "and.b32 %r3, %r1, 31;\n\tsetp.ne.u32 %p1, %r3, 0;", "L_after:\n\t"+bar, "L_after:"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingBroadcast}},
		{name: "lane_shr_no_bar", prod: prodP1, cons: edit(t, consC1, lane, "shr.u32 %r3, %r1, 5;\n\tsetp.ne.u32 %p1, %r3, 0;", "L_after:\n\t"+bar, "L_after:"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingBroadcast}},
		{name: "lane_add_no_bar", prod: prodP1, cons: edit(t, consC1, lane, "add.u32 %r3, %r1, 1;\n\tsetp.ne.u32 %p1, %r3, 1;", "L_after:\n\t"+bar, "L_after:"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingBroadcast}},
		{name: "lane_imm_first_no_bar", prod: prodP1, cons: edit(t, consC1, lane, "setp.ne.u32 %p1, 0, %r1;", "L_after:\n\t"+bar, "L_after:"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingBroadcast}},
		{name: "lane_laneid_no_bar", prod: prodP1, cons: edit(t, consC1, "mov.u32 %r1, %tid.x;", "mov.u32 %r1, %laneid;", "L_after:\n\t"+bar, "L_after:"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingBroadcast}},
		{name: "lane_direct_tid_no_bar", prod: prodP1, cons: edit(t, consC1, "mov.u32 %r1, %tid.x;\n\t", "", lane, "setp.ne.u32 %p1, %tid.x, 0;", "L_after:\n\t"+bar, "L_after:"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingBroadcast}},
		// A predicate on a loaded value is uniform: every thread polls,
		// and the tile load must follow the poll on every path.
		{name: "uniform_guard_load_bypasses", prod: prodP1, cons: edit(t, consC1, "mov.u32 %r1, %tid.x;", "ld.global.u32 %r1, [%rd2+8];", "L_after:\n\t"+bar, "L_after:"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingLoadBeforeAcquire}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			opt := tt.opt
			if opt == (ptxdrf.HandoffOptions{}) {
				opt = mt
			}
			rep, err := ptxdrf.CheckTileHandoff([]byte(tt.prod), []byte(tt.cons), opt)
			if err != nil {
				t.Fatal(err)
			}
			var kinds []ptxdrf.HandoffFindingKind
			for _, f := range rep.Findings {
				if !slices.Contains(kinds, f.Kind) {
					kinds = append(kinds, f.Kind)
				}
			}
			slices.Sort(kinds)
			if rep.Verdict != tt.want || !slices.Equal(kinds, tt.kinds) {
				t.Fatalf("verdict %v, kinds %v; want %v, %v; findings %+v", rep.Verdict, kinds, tt.want, tt.kinds, rep.Findings)
			}
		})
	}
}

// semAt computes %rd3 from the semaphore parameter (%rd2) with addr just
// before op and makes op use [%rd3].
func semAt(t *testing.T, src, addr, op string) string {
	t.Helper()
	src = edit(t, src, "\t.reg .b64 %rd<4>;\n", "\t.reg .b64 %rd<8>;\n")
	return edit(t, src, op, addr+"\n\t"+strings.Replace(op, "[%rd2]", "[%rd3]", 1))
}
