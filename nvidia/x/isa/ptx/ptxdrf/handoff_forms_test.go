package ptxdrf_test

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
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
		scopes     []ptxdrf.MemScope           // if set, ProducerScope and ConsumerScope
		reason     string                      // if set, a substring of some finding's reason
		nfind      int                         // if set, the number of findings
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
		// bar.red is a CTA barrier too, in its full-CTA form. A thread
		// count makes a barrier full only when it covers the CTA's
		// .reqntid (or .maxntid); with no CTA size it does not.
		{name: "prod_bar_red", prod: edit(t, prodP1, bar, "mov.u32 %r1, %tid.x;\n\tsetp.ne.u32 %p1, %r1, 0;\n\tbar.red.popc.u32 %r3, 0, %p1;"), cons: consC1, want: ptxdrf.Proved},
		{name: "cons_bar_red", prod: prodP1, cons: edit(t, consC1, "L_after:\n\t"+bar, "L_after:\n\tbar.red.or.pred %p1, 0, %p1;"), want: ptxdrf.Proved},
		{name: "prod_bar_red_count_unknown_cta", prod: edit(t, prodP1, bar, "mov.u32 %r1, %tid.x;\n\tsetp.ne.u32 %p1, %r1, 0;\n\tbar.red.popc.u32 %r3, 0, 64, %p1;"), cons: consC1,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingGather}},
		{name: "prod_bar_red_count_full", prod: reqntid(edit(t, prodP1, bar, "mov.u32 %r1, %tid.x;\n\tsetp.ne.u32 %p1, %r1, 0;\n\tbar.red.popc.u32 %r3, 0, 128, %p1;"), 128), cons: consC1, want: ptxdrf.Proved},
		{name: "prod_bar_red_count_part", prod: reqntid(edit(t, prodP1, bar, "mov.u32 %r1, %tid.x;\n\tsetp.ne.u32 %p1, %r1, 0;\n\tbar.red.popc.u32 %r3, 0, 64, %p1;"), 128), cons: consC1,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingGather}},
		{name: "prod_bar_sync_count_part", prod: reqntid(edit(t, prodP1, bar, "bar.sync 0, 64;"), 128), cons: consC1,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingGather}},
		// Found by independent review: lane 0 publishes after a
		// 32-thread barrier while the other warp may still store.
		{name: "prod_bar_sync_count_32_of_64", prod: reqntid(edit(t, prodP1, bar, "bar.sync 0, 32;"), 64), cons: consC1,
			opt:  ptxdrf.HandoffOptions{MultiThreadProducer: true, MultiThreadConsumer: true, SemParam: "sem", DataParam: "data"},
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingGather}},
		{name: "prod_bar_sync_count_full", prod: reqntid(edit(t, prodP1, bar, "bar.sync 0, 128;"), 128), cons: consC1, want: ptxdrf.Proved},
		{name: "prod_bar_sync_count_maxntid", prod: strings.Replace(edit(t, prodP1, bar, "bar.sync 0, 128;"), ")\n{", ")\n.maxntid 128, 1, 1\n{", 1), cons: consC1, want: ptxdrf.Proved},
		{name: "cons_bar_sync_count_unknown_cta", prod: prodP1, cons: edit(t, consC1, "L_after:\n\t"+bar, "L_after:\n\tbar.sync 0, 64;"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingBroadcast}},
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
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingLoadBeforeAcquire, ptxdrf.FindingNoWait}},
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
		// Shared-memory atomics, reductions, release stores and loads
		// are neither signals, polls nor tile accesses.
		{name: "prod_shared_atom_first", prod: smem(edit(t, prodP1, store, "atom.shared.add.u32 %r3, [smem], 1;\n\t"+store)), cons: consC1, want: ptxdrf.Proved},
		{name: "prod_shared_red_first", prod: smem(edit(t, prodP1, store, "red.shared.add.u32 [smem], 1;\n\t"+store)), cons: consC1, want: ptxdrf.Proved},
		{name: "prod_shared_release_first", prod: smem(edit(t, prodP1, store, "st.release.cta.shared.u32 [smem], 1;\n\t"+store)), cons: consC1, want: ptxdrf.Proved},
		{name: "cons_shared_acquire_last", prod: prodP1, cons: smem(edit(t, consC1, load, load+"\n\tld.acquire.cta.shared.u32 %r3, [smem];")), want: ptxdrf.Proved},
		// A release store signals; it is not a tile store after the
		// signal.
		{name: "prod_st_release_signal", prod: edit(t, prodP1, sig1, "st.release.gpu.global.u32 [%rd2], 1;"), cons: consC1, want: ptxdrf.Proved},
		{name: "prod_st_release_signal_twice", prod: edit(t, prodP1, sig1, "st.release.gpu.global.u32 [%rd2], 1;\n\tst.release.gpu.global.u32 [%rd2], 2;"), cons: consC1, want: ptxdrf.Proved},
		{name: "cons_shared_atom_last", prod: prodP1, cons: smem(edit(t, consC1, load, load+"\n\tatom.shared.add.u32 %r3, [smem], 1;")), want: ptxdrf.Proved},
		{name: "cons_shared_atom_first", prod: prodP1, cons: smem(edit(t, consC1, "mov.u32 %r1, %tid.x;", "atom.shared.add.u32 %r3, [smem], 1;\n\tmov.u32 %r1, %tid.x;")), want: ptxdrf.Proved},
		// Generic accesses through parameter pointers are global: a
		// generic atom signals, a generic ld or atom polls, and a
		// generic ld loads the tile.
		{name: "prod_generic_atom_signal", prod: edit(t, prodP1, sig1, "atom.release.gpu.add.u32 %r2, [%rd2], 1;"), cons: consC1, opt: named, want: ptxdrf.Proved},
		{name: "cons_generic_poll", prod: prodP1, cons: edit(t, consC1, poll, "ld.acquire.gpu.u32 %r2, [%rd2];"), opt: named, want: ptxdrf.Proved},
		{name: "cons_generic_atom_poll", prod: prodP2, cons: edit(t, consC2, "ld.relaxed.gpu.global.u32 %r2, [%rd2];", "atom.add.u32 %r2, [%rd2], 0;"), opt: named, want: ptxdrf.Proved},
		{name: "cons_generic_load_first", prod: prodP1, cons: edit(t, consC1, load, "", "mov.u32 %r1, %tid.x;", "ld.f32 %f1, [%rd1];\n\tmov.u32 %r1, %tid.x;"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingLoadBeforeAcquire, ptxdrf.FindingNoWait}},
		// A predicate computed from lane predicates by not, and, or,
		// xor or mov, or through selp and setp, selects lanes. One
		// that also depends on data (here %clock) does not: when it
		// selects no lane, no thread polls.
		{name: "lane_not", prod: prodP1, cons: lanes(t, "setp.eq.u32 %p3, %r1, 0;\n\tnot.pred %p1, %p3;"), want: ptxdrf.Proved},
		{name: "lane_and_pred", prod: prodP1, cons: lanes(t, "setp.ne.u32 %p3, %r1, 0;\n\tsetp.ne.u32 %p4, %r1, 1;\n\tand.pred %p1, %p3, %p4;"), want: ptxdrf.Proved},
		{name: "lane_or_mov", prod: prodP1, cons: lanes(t, "setp.ne.u32 %p3, %r1, 0;\n\tor.pred %p4, %p3, 0;\n\tmov.pred %p1, %p4;"), want: ptxdrf.Proved},
		{name: "lane_xor", prod: prodP1, cons: lanes(t, "setp.eq.u32 %p3, %r1, 0;\n\txor.pred %p1, %p3, 1;"), want: ptxdrf.Proved},
		{name: "lane_selp", prod: prodP1, cons: lanes(t, "setp.ne.u32 %p3, %r1, 0;\n\tselp.u32 %r3, 1, 0, %p3;\n\tsetp.ne.u32 %p1, %r3, 0;"), want: ptxdrf.Proved},
		{name: "lane_elect_not", prod: prodP1, cons: lanes(t, "elect.sync %r3|%p3, -1;\n\tnot.pred %p1, %p3;"), want: ptxdrf.Proved},
		{name: "data_pred", prod: prodP1, cons: lanes(t, "mov.u32 %r3, %clock;\n\tsetp.ne.u32 %p1, %r3, 0;"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingLoadBeforeAcquire, ptxdrf.FindingNoWait}},
		{name: "data_or_lane_pred", prod: prodP1, cons: lanes(t, "mov.u32 %r3, %clock;\n\tsetp.ne.u32 %p3, %r3, 0;\n\tsetp.ne.u32 %p4, %r1, 0;\n\tor.pred %p1, %p3, %p4;"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingLoadBeforeAcquire, ptxdrf.FindingNoWait}},
		{name: "data_plus_tid", prod: prodP1, cons: lanes(t, "mov.u32 %r3, %clock;\n\tadd.u32 %r3, %r3, %r1;\n\tsetp.ne.u32 %p1, %r3, 0;"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingLoadBeforeAcquire, ptxdrf.FindingNoWait}},
		{name: "data_and_tid", prod: prodP1, cons: lanes(t, "mov.u32 %r3, %clock;\n\tand.b32 %r3, %r3, %r1;\n\tsetp.ne.u32 %p1, %r3, 0;"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingLoadBeforeAcquire, ptxdrf.FindingNoWait}},
		{name: "data_selp", prod: prodP1, cons: lanes(t, "setp.ne.u32 %p3, %r1, 0;\n\tmov.u32 %r2, %clock;\n\tselp.u32 %r3, %r2, 0, %p3;\n\tsetp.ne.u32 %p1, %r3, 0;"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingLoadBeforeAcquire, ptxdrf.FindingNoWait}},
		{name: "data_pred_one_path", prod: prodP1, cons: lanes(t, "mov.u32 %r3, %clock;\n\tsetp.ne.u32 %p1, %r3, 0;\n\t@%p1 bra L_pick;\n\tsetp.ne.u32 %p1, %r1, 0;\nL_pick:"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingLoadBeforeAcquire, ptxdrf.FindingNoWait}},
		{name: "data_pred_other_path", prod: prodP1, cons: lanes(t, "setp.ne.u32 %p1, %r1, 0;\n\tmov.u32 %r3, %clock;\n\tsetp.ne.u32 %p4, %r3, 0;\n\t@%p4 bra L_pick;\n\tsetp.ne.u32 %p1, %r3, 0;\nL_pick:"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingLoadBeforeAcquire, ptxdrf.FindingNoWait}},
		{name: "const_pred", prod: prodP1, cons: lanes(t, "mov.u32 %r3, 1;\n\tsetp.ne.u32 %p1, %r3, 0;"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingLoadBeforeAcquire, ptxdrf.FindingNoWait}},
		{name: "const_imm_pred", prod: prodP1, cons: lanes(t, "setp.ne.u32 %p1, 1, 0;"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingLoadBeforeAcquire, ptxdrf.FindingNoWait}},
		{name: "bar_red_overwrites_lane", prod: prodP1, cons: lanes(t, "mov.u32 %r3, %r1;\n\tsetp.ne.u32 %p4, %r1, 0;\n\tbar.red.popc.u32 %r3, 0, %p4;\n\tsetp.ne.u32 %p1, %r3, 0;"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingLoadBeforeAcquire, ptxdrf.FindingNoWait}},
		{name: "call_overwrites_lane", prod: prodP1, cons: edit(t, lanes(t, "mov.u32 %r3, %r1;\n\tcall (%r3), f, (%r1);\n\tsetp.ne.u32 %p1, %r3, 0;"), ".visible .entry", ".func (.reg .b32 r) f (.reg .b32 a)\n{\n\tmov.u32 r, 1;\n\tret;\n}\n.visible .entry"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingLoadBeforeAcquire, ptxdrf.FindingNoWait}},
		{name: "data_pred_shadowed", prod: prodP1, cons: lanes(t, "mov.u32 %r3, %clock;\n\tsetp.ne.u32 %p1, %r3, 0;\n\t{\n\t.reg .pred %p1;\n\tsetp.ne.u32 %p1, %r1, 0;\n\t}"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingLoadBeforeAcquire, ptxdrf.FindingNoWait}},
		{name: "data_guarded_setp", prod: prodP1, cons: lanes(t, "setp.ne.u32 %p1, %r1, 0;\n\tmov.u32 %r3, %clock;\n\tsetp.ne.u32 %p4, %r3, 0;\n\t@%p4 setp.eq.u32 %p1, %r1, 5;"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingLoadBeforeAcquire, ptxdrf.FindingNoWait}},
		{name: "cons_data_guarded_bar", prod: prodP1, cons: edit(t, lanes(t, "setp.ne.u32 %p1, %r1, 0;\n\tmov.u32 %r3, %clock;\n\tsetp.ne.u32 %p4, %r3, 0;"), "L_after:\n\t"+bar, "L_after:\n\t@%p4 "+bar),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingBroadcast}},
		// A lane predicate must select some thread of the CTA: of
		// .reqntid or .maxntid threads, or thread 0 when the entry
		// declares neither.
		{name: "lane_none_reqntid", prod: prodP1, cons: reqntid(lanes(t, "setp.ne.u32 %p1, %r1, 100;"), 64),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWaiter}, reason: "64 threads"},
		{name: "lane_some_reqntid", prod: prodP1, cons: reqntid(lanes(t, "setp.ne.u32 %p1, %r1, 100;"), 128), want: ptxdrf.Proved},
		{name: "lane_some_maxntid", prod: prodP1, cons: strings.Replace(lanes(t, "setp.ne.u32 %p1, %r1, 100;"), ")\n{", ")\n.maxntid 128, 1, 1\n{", 1), want: ptxdrf.Proved},
		{name: "lane_none_noshape", prod: prodP1, cons: lanes(t, "setp.ne.u32 %p1, %r1, 100;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWaiter}},
		{name: "lane_tid0_noshape", prod: prodP1, cons: lanes(t, "setp.ne.u32 %p1, %r1, 0;"), want: ptxdrf.Proved},
		{name: "lane_none_never", prod: prodP1, cons: lanes(t, "setp.eq.u32 %p1, %r1, %r1;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWaiter}},
		{name: "lane_last_reqntid", prod: prodP1, cons: reqntid(lanes(t, "setp.ne.u32 %p1, %r1, 63;"), 64), want: ptxdrf.Proved},
		{name: "lane_past_last_reqntid", prod: prodP1, cons: reqntid(lanes(t, "setp.ne.u32 %p1, %r1, 64;"), 64),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWaiter}},
		{name: "lane_none_laneid", prod: prodP1, cons: reqntid(lanes(t, "mov.u32 %r3, %laneid;\n\tsetp.ne.u32 %p1, %r3, 32;"), 1024),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWaiter}},
		{name: "lane_none_nested", prod: prodP1, cons: edit(t, lanes(t, "setp.ne.u32 %p1, %r1, 0;\n\tsetp.ne.u32 %p3, %r1, 1;"), "L_spin:", "@%p3 bra L_after;\nL_spin:"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWaiter}},
		{name: "lane_some_nested", prod: prodP1, cons: reqntid(edit(t, lanes(t, "setp.gt.u32 %p1, %r1, 1;\n\tsetp.ne.u32 %p3, %r1, 1;"), "L_spin:", "@%p3 bra L_after;\nL_spin:"), 64), want: ptxdrf.Proved},
		{name: "lane_none_guarded_poll", prod: prodP1, cons: reqntid(edit(t, lanes(t, "setp.ne.u32 %p1, %r1, 0;\n\tsetp.ne.u32 %p3, %r1, 0;"), poll, "@%p3 "+poll), 64),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWaiter}},
		{name: "lane_some_guarded_poll", prod: prodP1, cons: reqntid(edit(t, lanes(t, "setp.ne.u32 %p1, %r1, 0;\n\tsetp.ne.u32 %p3, %r1, 0;"), poll, "@!%p3 "+poll), 64), want: ptxdrf.Proved},
		{name: "lane_elect_and_tid", prod: prodP1, cons: lanes(t, "elect.sync %r3|%p3, -1;\n\tsetp.eq.u32 %p4, %r1, 0;\n\tand.pred %p3, %p3, %p4;\n\tnot.pred %p1, %p3;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWaiter}},
		{name: "lane_not_elected", prod: prodP1, cons: lanes(t, "elect.sync %r3|%p1, -1;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWaiter}},
		{name: "lane_elect_mov", prod: prodP1, cons: lanes(t, "elect.sync %r3|%p3, -1;\n\tmov.pred %p4, %p3;\n\tnot.pred %p1, %p4;"), want: ptxdrf.Proved},
		{name: "lane_elect_one_path", prod: prodP1, cons: reqntid(lanes(t, "mov.u32 %r3, %clock;\n\tsetp.ne.u32 %p4, %r3, 0;\n\t@%p4 bra L_other;\n\telect.sync %r3|%p3, -1;\n\tbra L_pick;\nL_other:\n\tsetp.eq.u32 %p3, %r1, 100;\nL_pick:\n\tnot.pred %p1, %p3;"), 64),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWaiter}},
		{name: "lane_elect_data_mask", prod: prodP1, cons: lanes(t, "mov.u32 %r2, %clock;\n\telect.sync %r3|%p3, %r2;\n\tnot.pred %p1, %p3;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWaiter}},
		{name: "lane_elect_part_mask", prod: prodP1, cons: lanes(t, "elect.sync %r3|%p3, 1;\n\tnot.pred %p1, %p3;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWaiter}},
		// The thread that polls must not skip the poll on a data
		// branch or under a data guard.
		{name: "waiter_skips_poll", prod: prodP1, cons: edit(t, lanes(t, "setp.ne.u32 %p1, %r1, 0;\n\tmov.u32 %r3, %clock;\n\tsetp.ne.u32 %p4, %r3, 0;"), "L_spin:", "@%p4 bra L_after;\nL_spin:"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingLoadBeforeAcquire, ptxdrf.FindingNoWait}, reason: "without executing poll"},
		{name: "waiter_data_guarded_poll", prod: prodP1, cons: edit(t, lanes(t, "setp.ne.u32 %p1, %r1, 0;\n\tmov.u32 %r3, %clock;\n\tsetp.ne.u32 %p4, %r3, 0;"), poll, "@%p4 "+poll),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingLoadBeforeAcquire, ptxdrf.FindingNoWait}},
		{name: "waiter_data_guarded_then_poll", prod: prodP1, cons: edit(t, lanes(t, "setp.ne.u32 %p1, %r1, 0;\n\tmov.u32 %r3, %clock;\n\tsetp.ne.u32 %p4, %r3, 0;"), poll, "@%p4 "+poll+"\n\t"+poll), want: ptxdrf.Proved},
		{name: "waiter_data_branch_in_spin", prod: prodP1, cons: edit(t, lanes(t, "setp.ne.u32 %p1, %r1, 0;\n\tmov.u32 %r3, %clock;\n\tsetp.ne.u32 %p4, %r3, 0;"), "@%p2 bra L_spin;", "@%p4 bra L_spin;\n\t@%p2 bra L_spin;"), want: ptxdrf.Proved},
		{name: "waiter_lane_skips_nested", prod: prodP1, cons: reqntid(edit(t, lanes(t, "setp.gt.u32 %p1, %r1, 1;\n\tsetp.ne.u32 %p3, %r1, 1;"), "L_spin:", "@%p3 bra L_after;\nL_spin:"), 64), want: ptxdrf.Proved},
		// Thread 0 polls in the first lane region; a later lane region
		// for the same thread holds another poll that a data branch
		// skips, as a spin-limit abort path does. Thread 0 has already
		// polled.
		{name: "waiter_second_region", prod: prodP1, cons: edit(t, lanes(t, "setp.ne.u32 %p1, %r1, 0;\n\tmov.u32 %r3, %clock;\n\tsetp.ne.u32 %p4, %r3, 0;"), "L_after:\n\t"+bar, "L_after:\n\t"+bar+"\n\t@%p1 bra L_x;\n\t@%p4 bra L_x;\n\tatom.global.add.u32 %r3, [%rd2+4], 1;\n\tret;\nL_x:"), want: ptxdrf.Proved},
		{name: "all_data_guarded_poll", prod: prodP1, cons: edit(t, consC1, "@%p1 bra L_after;", "mov.u32 %r3, %clock;\n\tsetp.ne.u32 %p1, %r3, 0;", poll, "@%p1 "+poll),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingLoadBeforeAcquire, ptxdrf.FindingNoWait}},
		{name: "all_poll", prod: prodP1, cons: edit(t, consC1, "@%p1 bra L_after;", ""), want: ptxdrf.Proved},
		// The loads must follow a poll that read a value other than
		// the semaphore's initial one (SemInit, default 0).
		{name: "wait_single_read", prod: prodP1, cons: edit(t, consC1, "@%p2 bra L_spin;", ""),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "wait_exits_on_initial", prod: prodP1, cons: edit(t, consC1, "setp.lt.u32 %p2, %r2, 1;", "setp.ge.u32 %p2, %r2, 1;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "wait_seminit_1", prod: prodP1, cons: consC1, opt: ptxdrf.HandoffOptions{MultiThreadProducer: true, MultiThreadConsumer: true, SemInit: 1},
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "wait_seminit_1_target_2", prod: prodP1, cons: edit(t, consC1, "setp.lt.u32 %p2, %r2, 1;", "setp.lt.u32 %p2, %r2, 2;"), opt: ptxdrf.HandoffOptions{MultiThreadProducer: true, MultiThreadConsumer: true, SemInit: 1}, want: ptxdrf.Proved},
		{name: "wait_ne_target", prod: prodP1, cons: edit(t, consC1, "setp.lt.u32 %p2, %r2, 1;", "setp.ne.u32 %p2, %r2, 1;"), want: ptxdrf.Proved},
		{name: "wait_invariant_reg", prod: prodP1, cons: edit(t, consC1, "L_spin:", "mov.u32 %r3, 1;\nL_spin:", "setp.lt.u32 %p2, %r2, 1;", "setp.lt.u32 %p2, %r2, %r3;"), want: ptxdrf.Proved},
		{name: "wait_variant_reg", prod: prodP1, cons: edit(t, consC1, "L_spin:", "mov.u32 %r3, 1;\nL_spin:", "setp.lt.u32 %p2, %r2, 1;", "xor.b32 %r3, %r3, 1;\n\tsetp.lt.u32 %p2, %r2, %r3;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		// A poll before the loop that read the initial value keeps the
		// loop spinning: the loop exits only on a signaled value.
		{name: "wait_earlier_poll", prod: prodP1, cons: edit(t, consC1, "L_spin:", "ld.acquire.gpu.global.u32 %r3, [%rd2];\nL_spin:", "setp.lt.u32 %p2, %r2, 1;", "setp.lt.u32 %p2, %r3, 1;"), want: ptxdrf.Proved},
		// The comparand is recomputed in the loop to the same value.
		{name: "wait_recomputed_comparand", prod: prodP1, cons: edit(t, consC1, "L_spin:", "mov.u32 %r3, 1;\nL_spin:", "setp.lt.u32 %p2, %r2, 1;", "add.u32 %r4, %r3, 0;\n\tsetp.lt.u32 %p2, %r2, %r4;"), want: ptxdrf.Proved},
		// A comparand the checker cannot evaluate is not known.
		{name: "wait_unknown_comparand", prod: prodP1, cons: edit(t, consC1, "L_spin:", "mov.u32 %r3, %clock;\nL_spin:", "setp.lt.u32 %p2, %r2, 1;", "setp.lt.u32 %p2, %r2, %r3;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		// A spin that also exits on a counter may exit before a signal.
		{name: "wait_bounded_spin", prod: prodP1, cons: edit(t, consC1, "L_spin:", "mov.u32 %r3, 0;\nL_spin:", "@%p2 bra L_spin;", "add.u32 %r3, %r3, 1;\n\tsetp.ge.u32 %p3, %r3, 100;\n\t@%p3 bra L_after;\n\t@%p2 bra L_spin;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "wait_guarded_load_initial", prod: prodP1, cons: edit(t, consC1, "@%p2 bra L_spin;", "", load, "setp.eq.u32 %p2, %r2, 0;\n\t@%p2 "+load),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "wait_guarded_load_signaled", prod: prodP1, cons: edit(t, consC1, "@%p2 bra L_spin;", "", "L_after:\n\t"+bar+"\n\t"+load, "setp.ne.u32 %p2, %r2, 0;\n\t@%p2 "+load+"\nL_after:"), opt: ptxdrf.HandoffOptions{MultiThreadProducer: true}, want: ptxdrf.Proved},
		{name: "wait_relaxed_spin", prod: prodP2, cons: consC2, want: ptxdrf.Proved},
		{name: "wait_relaxed_single_read", prod: prodP2, cons: edit(t, consC2, "@%p2 bra L_spin;", ""),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		// A loop that branches out to the load on a signaled value:
		// a branch the checker cannot decide may go to the load.
		{name: "go_ge", prod: prodP1, cons: inv(t, "setp.ge.u32 %p2, %r2, 1;"), want: ptxdrf.Proved},
		{name: "go_imm_first", prod: prodP1, cons: inv(t, "setp.le.u32 %p2, 1, %r2;"), want: ptxdrf.Proved},
		{name: "go_pair_neg", prod: prodP1, cons: inv(t, "setp.eq.u32 %p3|%p2, %r2, 0;"), want: ptxdrf.Proved},
		{name: "go_pair_pos", prod: prodP1, cons: inv(t, "setp.eq.u32 %p2|%p3, %r2, 0;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "go_guarded_setp", prod: prodP1, cons: inv(t, "mov.u32 %r3, %clock;\n\tsetp.ne.u32 %p3, %r3, 0;\n\t@%p3 setp.ne.u32 %p2, %r2, 0;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "go_setp_and", prod: prodP1, cons: inv(t, "mov.u32 %r3, %clock;\n\tsetp.ne.u32 %p3, %r3, 0;\n\tsetp.ne.and.u32 %p2, %r2, 0, %p3;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "go_float", prod: prodP1, cons: edit(t, inv(t, "setp.ne.f32 %p2, %f2, 0f00000000;"), "ld.acquire.gpu.global.u32 %r2, [%rd2];", "ld.acquire.gpu.global.f32 %f2, [%rd2];"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "go_unknown_comparand", prod: prodP1, cons: inv(t, "mov.u32 %r3, %clock;\n\tsetp.ne.u32 %p2, %r2, %r3;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "go_two_defs", prod: prodP1, cons: inv(t, "setp.ne.u32 %p2, %r2, 0;\n\tmov.u32 %r3, %clock;\n\tsetp.ne.u32 %p3, %r3, 0;\n\t@%p3 bra L_x;\n\tsetp.eq.u32 %p2, %r2, 0;\nL_x:"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "go_poll_vs_poll", prod: prodP1, cons: inv(t, "ld.acquire.gpu.global.u32 %r3, [%rd2];\n\tsetp.ne.u32 %p2, %r2, %r3;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "go_signed_hs", prod: prodP1, cons: inv(t, "setp.hs.s32 %p2, %r2, -1;"),
			want: ptxdrf.Proved},
		{name: "go_pair_pos_proved", prod: prodP1, cons: inv(t, "setp.ne.u32 %p2|%p3, %r2, 0;"), want: ptxdrf.Proved},
		{name: "go_pair_pos_waits", prod: prodP1, cons: inv(t, "setp.eq.u32 %p2|%p3, %r2, 1;"), want: ptxdrf.Proved},
		{name: "go_signed_lo", prod: prodP1, cons: inv(t, "setp.lo.s32 %p2, %r2, -1;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "go_signed_ls", prod: prodP1, cons: inv(t, "setp.ls.s32 %p2, %r2, -1;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		// A comparand from a kernel parameter may equal the initial
		// value: then the loop does not wait.
		{name: "wait_param_comparand", prod: prodP1, cons: edit(t, consC1, "L_spin:", "ld.param.u32 %r3, [data];\nL_spin:", "setp.lt.u32 %p2, %r2, 1;", "setp.lt.u32 %p2, %r2, %r3;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		// A comparand with a bit set is not 0, the initial value: an
		// unsigned loop until the flag reaches it waits.
		{name: "wait_param_or_1", prod: prodP1, cons: edit(t, consC1, "L_spin:", "ld.param.u32 %r3, [data];\n\tor.b32 %r3, %r3, 1;\nL_spin:", "setp.lt.u32 %p2, %r2, 1;", "setp.lt.u32 %p2, %r2, %r3;"), want: ptxdrf.Proved},
		{name: "wait_param_or_0", prod: prodP1, cons: edit(t, consC1, "L_spin:", "ld.param.u32 %r3, [data];\n\tor.b32 %r3, %r3, 0;\nL_spin:", "setp.lt.u32 %p2, %r2, 1;", "setp.lt.u32 %p2, %r2, %r3;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "go_param_or_1_ge", prod: prodP1, cons: edit(t, inv(t, "setp.ge.u32 %p2, %r2, %r3;"), "L_spin:", "ld.param.u32 %r3, [data];\n\tor.b32 %r3, %r3, 1;\nL_spin:"), want: ptxdrf.Proved},
		{name: "go_param_or_1_ne", prod: prodP1, cons: edit(t, inv(t, "setp.ne.u32 %p2, %r2, %r3;"), "L_spin:", "ld.param.u32 %r3, [data];\n\tor.b32 %r3, %r3, 1;\nL_spin:"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "go_param_or_1_eq", prod: prodP1, cons: edit(t, inv(t, "setp.eq.u32 %p2, %r2, %r3;"), "L_spin:", "ld.param.u32 %r3, [data];\n\tor.b32 %r3, %r3, 1;\nL_spin:"), want: ptxdrf.Proved},
		{name: "go_param_or_1_le", prod: prodP1, cons: edit(t, inv(t, "setp.le.u32 %p2, %r3, %r2;"), "L_spin:", "ld.param.u32 %r3, [data];\n\tor.b32 %r3, %r3, 1;\nL_spin:"), want: ptxdrf.Proved},
		{name: "go_param_or_1_signed", prod: prodP1, cons: edit(t, inv(t, "setp.ge.s32 %p2, %r2, %r3;"), "L_spin:", "ld.param.u32 %r3, [data];\n\tor.b32 %r3, %r3, 1;\nL_spin:"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "go_param_or_1_guarded", prod: prodP1, cons: edit(t, inv(t, "setp.ge.u32 %p2, %r2, %r3;"), "L_spin:", "ld.param.u32 %r3, [data];\nL_spin:", "setp.ge.u32", "mov.u32 %r4, %clock;\n\tsetp.ne.u32 %p3, %r4, 0;\n\t@%p3 or.b32 %r3, %r3, 1;\n\tsetp.ge.u32"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		// Thread 0 waits, but thread 32 reads the flag once and loads
		// the tile itself.
		{name: "wait_one_region_of_two", prod: prodP1, cons: edit(t, consC1, ".visible .entry cons(", ".visible .entry cons(", "\n{", " .reqntid 64\n{",
			"L_after:\n\tbar.sync 0;\n\t"+load, "L_after:\n\tsetp.ne.u32 %p3, %r1, 32;\n\t@%p3 bra L_b;\n\tld.acquire.gpu.global.u32 %r3, [%rd2];\n\t"+load+"\nL_b:\n\tbar.sync 0;\n\t"+load),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingBroadcast, ptxdrf.FindingNoWait}},
		// Thread 32 reads the flag once, but the barrier after it
		// waits for thread 0, which waits for the signal.
		{name: "wait_two_regions_one_waits", prod: prodP1, cons: edit(t, consC1, ".visible .entry cons(", ".visible .entry cons(", "\n{", " .reqntid 64\n{",
			"L_after:\n\tbar.sync 0;", "L_after:\n\tsetp.ne.u32 %p3, %r1, 32;\n\t@%p3 bra L_b;\n\tld.acquire.gpu.global.u32 %r3, [%rd2];\nL_b:\n\tbar.sync 0;"),
			want: ptxdrf.Proved},
		// A waiter that exits on the initial value holds no barrier:
		// the other threads pass it.
		{name: "wait_exit_on_initial", prod: prodP1, cons: edit(t, consC1, "@%p2 bra L_spin;", "@%p2 bra L_ret;", "ret;\n}", "ret;\nL_ret:\n\tret;\n}"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "wait_exit_on_initial_exit", prod: prodP1, cons: edit(t, consC1, "@%p2 bra L_spin;", "@%p2 bra L_ret;", "ret;\n}", "ret;\nL_ret:\n\texit;\n}"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		// A barrier the waiter reaches before it waits does not let
		// other threads past a later barrier it does not reach.
		{name: "wait_leading_bar", prod: prodP1, cons: edit(t, consC1, "mov.u32 %r1, %tid.x;", "bar.sync 0;\n\tmov.u32 %r1, %tid.x;"), want: ptxdrf.Proved},
		// A red with no .sem is relaxed: a strong access.
		{name: "sem_cons_red", prod: prodP1, cons: edit(t, consC1, "ret;", "red.global.add.u32 [%rd2], 1;\n\tret;"), opt: named, want: ptxdrf.Proved},
		// Semaphore accesses that overlap are one semaphore.
		{name: "sem_offset_overlap", prod: globalSem(t, prodP1, sig1, "atom.release.gpu.global.add.u32 %r2, [gsem+4], 1;"),
			cons: globalSem(t, consC1, poll, "ld.acquire.gpu.global.u64 %rd3, [gsem];\n\tcvt.u32.u64 %r2, %rd3;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "sem_offset_disjoint", prod: globalSem(t, prodP1, sig1, "atom.release.gpu.global.add.u32 %r2, [gsem+4], 1;"),
			cons: globalSem(t, consC1, poll, "ld.acquire.gpu.global.u32 %r2, [gsem];"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingSemaphoreMismatch}},
		{name: "sem_offset_byte", prod: globalSem(t, prodP1, sig1, "st.release.gpu.global.u8 [gsem+1], 1;"),
			cons: globalSem(t, consC1, poll, "ld.acquire.gpu.global.u32 %r2, [gsem];"), want: ptxdrf.Proved},
		{name: "sem_offset_byte_out", prod: globalSem(t, prodP1, sig1, "st.release.gpu.global.u8 [gsem+4], 1;"),
			cons: globalSem(t, consC1, poll, "ld.acquire.gpu.global.u32 %r2, [gsem];"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingSemaphoreMismatch}},
		// A red or atom on the data parameter writes the tile.
		{name: "prod_red_data", prod: edit(t, prodP1, store, "red.global.add.f32 [%rd1], %f1;"), cons: consC1, opt: named, want: ptxdrf.Proved},
		{name: "prod_atom_data", prod: edit(t, prodP1, store, "atom.global.add.f32 %f1, [%rd1], %f1;"), cons: consC1, opt: named, want: ptxdrf.Proved},
		{name: "prod_red_data_after_signal", prod: edit(t, prodP1, store, "", "L_done:", "red.global.add.f32 [%rd1], %f1;\nL_done:"), cons: consC1, opt: named,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingStoreAfterSignal}},
		{name: "prod_red_data_no_gather", prod: edit(t, prodP1, store, "red.global.add.f32 [%rd1], %f1;", "bar.sync 0;", ""), cons: consC1, opt: named,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingGather}},
		{name: "prod_red_data_only_dataparam", prod: edit(t, prodP1, store, "red.global.add.f32 [%rd1], %f1;"), cons: consC1, opt: ptxdrf.HandoffOptions{MultiThreadProducer: true, MultiThreadConsumer: true, DataParam: "data"}, want: ptxdrf.Proved},
		{name: "cons_atom_data_before_poll", prod: prodP1, cons: edit(t, consC1, "mov.u32 %r1, %tid.x;", "atom.global.add.f32 %f1, [%rd1], 0f3F800000;\n\tmov.u32 %r1, %tid.x;"), opt: named,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingLoadBeforeAcquire, ptxdrf.FindingNoWait}},
		// A bounded spin broadcasts its timeout through bar.red.or: the
		// waiter sets the input only on the timeout path, every thread
		// skips the load on the result, and thread 0 then traps.
		{name: "abort_red_or", prod: prodP1, cons: consAbort(t, "or", "%p5", "@%p4 bra L_abort;"), want: ptxdrf.Proved},
		{name: "abort_red_or_reqntid", prod: prodP1, cons: edit(t, consAbort(t, "or", "%p5", "@%p4 bra L_abort;"), "\n{", " .reqntid 64\n{"), want: ptxdrf.Proved},
		{name: "abort_red_or_guard", prod: prodP1, cons: consAbort(t, "or", "%p5", "@%p4 bra L_abort;", "ld.global.f32 %f1, [%rd1];", "@!%p4 ld.global.f32 %f1, [%rd1];"), want: ptxdrf.Proved},
		{name: "abort_local_pred", prod: prodP1, cons: consAbort(t, "or", "%p5", "@%p5 bra L_abort;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "abort_red_and", prod: prodP1, cons: edit(t, consAbort(t, "and", "%p5", "@%p4 bra L_abort;"), "\n{", " .reqntid 64\n{"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "abort_red_or_count", prod: prodP1, cons: edit(t, consAbort(t, "or", "%p5", "@%p4 bra L_abort;"), "\n{", " .reqntid 64\n{", "bar.red.or.pred %p4, 0, %p5;", "bar.red.or.pred %p4, 0, 32, %p5;"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingBroadcast, ptxdrf.FindingNoWait}},
		{name: "abort_red_or_data_input", prod: prodP1, cons: consAbort(t, "or", "%p5", "@%p4 bra L_abort;", "setp.eq.u32 %p5, %r1, %r1;", "mov.u32 %r4, %clock;\n\tsetp.ne.u32 %p5, %r4, 0;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "abort_red_or_neg_input", prod: prodP1, cons: consAbort(t, "or", "!%p5", "@%p4 bra L_abort;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "abort_red_or_neg_input_set", prod: prodP1, cons: consAbort(t, "or", "!%p5", "@%p4 bra L_abort;", "setp.eq.u32 %p5, %r1, %r1;", "setp.ne.u32 %p5, %r1, %r1;", "setp.ne.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1", "setp.eq.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1"), want: ptxdrf.Proved},
		{name: "abort_red_popc", prod: prodP1, cons: consAbort(t, "or", "%p5", "@%p4 bra L_abort;", "bar.red.or.pred %p4, 0, %p5;", "bar.red.popc.u32 %r5, 0, %p5;\n\tsetp.ne.u32 %p4, %r5, 0;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		// Every thread reads the semaphore once and skips the load on
		// bar.red.or over tid != 0. With no thread count declared, the
		// lane evaluator models thread 0 alone, which does not say
		// what every thread's input is.
		{name: "all_red_or_tid_noshape", prod: prodP1, cons: allRedOr(t, ""),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "all_red_or_tid_one_thread", prod: prodP1, cons: allRedOr(t, " .reqntid 1"), want: ptxdrf.Proved},
		{name: "all_red_or_tid_64", prod: prodP1, cons: allRedOr(t, " .reqntid 64"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		// nvcc carries the abort in an integer register whose value
		// depends on the path, and passes the bar.red.or input and
		// result through selp and setp.
		{name: "flag_nvcc", prod: prodP1, cons: consFlag(t), want: ptxdrf.Proved},
		{name: "flag_nvcc_one_cause", prod: prodP1, cons: consFlag(t, "mov.u32 %r4, 4;", "mov.u32 %r4, 7;"), want: ptxdrf.Proved},
		{name: "flag_pair_complement", prod: prodP1, cons: consFlag(t, "setp.ne.u32 %p7, %r4, 0;\n\tselp", "setp.ne.u32 %p3|%p7, %r4, 0;\n\tselp"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "flag_one_cause_clear", prod: prodP1, cons: consFlag(t, "mov.u32 %r4, 4;", "mov.u32 %r4, 0;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "flag_u64_max", prod: prodP1, cons: flag64(t, "mov.u64 %rd3, 7;", "mov.u64 %rd3, -1;", "setp.ne.u64 %p7, %rd3, 0;", "setp.gt.u64 %p7, %rd3, 0;"), want: ptxdrf.Proved},
		{name: "flag_u32_wrap", prod: prodP1, cons: consFlag(t, "mov.u32 %r4, 7;", "mov.u32 %r4, 4294967296;", "mov.u32 %r4, 4;", "mov.u32 %r4, 4294967296;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "flag_s32_negative", prod: prodP1, cons: consFlag(t, "mov.u32 %r4, 7;", "mov.u32 %r4, 4294967295;", "mov.u32 %r4, 4;", "mov.u32 %r4, 4294967294;", "setp.ne.u32 %p7, %r4, 0;", "setp.lt.s32 %p7, %r4, 0;"), want: ptxdrf.Proved},
		{name: "flag_float_negzero", prod: prodP1, cons: consFlag(t, ".reg .f32 %f<2>;", ".reg .f32 %f<4>;", "mov.u32 %r4, 7;", "mov.u32 %r4, 7;\n\tmov.f32 %f3, 0f80000000;", "mov.u32 %r4, 4;", "mov.u32 %r4, 4;\n\tmov.f32 %f3, 0f80000000;", "setp.ne.u32 %p7, %r4, 0;", "setp.ne.f32 %p7, %f3, 0f00000000;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "flag_result_guarded", prod: prodP1, cons: consFlag(t, "\tselp.u32 %r7, 1, 0, %p2;\n\t}", "\tmov.u32 %r7, 0;\n\t@%p7 selp.u32 %r7, 1, 0, %p2;\n\t}"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "flag_result_pair", prod: prodP1, cons: consFlag(t, "setp.ne.u32 %p8, %r7, 0;", "setp.ne.u32 %p3|%p8, %r7, 0;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "flag_guarded_mov", prod: prodP1, cons: consFlag(t, "mov.u32 %r4, 7;", "@%p3 mov.u32 %r4, 7;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "flag_loaded", prod: prodP1, cons: consFlag(t, "mov.u32 %r4, 7;", "mov.u64 %rd3, 0;\n\tld.shared.u32 %r4, [%rd3];"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "flag_selp_undecided", prod: prodP1, cons: consFlag(t, "mov.u32 %r4, 7;", "selp.u32 %r4, 7, 0, %p3;", "setp.eq.u32 %p3, %r6, 0;", "setp.eq.u32 %p3, %r6, 0;\n\tsetp.lt.u32 %p3, %r6, 9;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "flag_cleared_on_abort", prod: prodP1, cons: consFlag(t, "L_check:\n\tsetp.ne.u32 %p6, %r4, 0;", "L_check:\n\tmov.u32 %r4, 0;\n\tsetp.ne.u32 %p6, %r4, 0;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "flag_result_inverted", prod: prodP1, cons: consFlag(t, "selp.u32 %r7, 1, 0, %p2;", "selp.u32 %r7, 0, 1, %p2;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "flag_arith", prod: prodP1, cons: consFlag(t, "mov.u32 %r4, 7;", "add.u32 %r4, %r3, 7;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "flag_one_arm", prod: prodP1, cons: consFlag(t, "mov.u32 %r4, 0;\n\t@%p1 bra L_join;", "@%p1 bra L_join;", "mov.u32 %r4, 7;\n\t@%p3 bra L_check;", "@%p3 bra L_check;", "mov.u32 %r4, 4;\n\t@%p7 bra L_check;", "@%p7 bra L_check;", "mov.u32 %r4, 0;\n\t@%p2 bra L_check;", "@%p2 bra L_check;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		// A volatile poll with the acquire fence on the success path
		// only: the abort path is unfenced, but bar.red.or over the
		// abort skips the load in every thread on it. Skipping on the
		// waiter's own predicate leaves the other threads' loads after
		// the unfenced poll.
		{name: "vol_abort_red_or", prod: prodP1, cons: volAbort(t, "@%p4 bra L_abort;"), want: ptxdrf.Proved},
		{name: "vol_abort_no_fence", prod: prodP1, cons: edit(t, volAbort(t, "@%p4 bra L_abort;"), "\tfence.acq_rel.gpu;\nL_join:", "L_join:"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingWeakConsumerPoll}},
		{name: "vol_abort_local_pred", prod: prodP1, cons: volAbort(t, "@%p5 bra L_abort;"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait, ptxdrf.FindingWeakConsumerPoll}},
		{name: "vol_abort_red_and", prod: prodP1, cons: edit(t, volAbort(t, "@%p4 bra L_abort;"), "bar.red.or", "bar.red.and", "\n{", " .reqntid 64\n{"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait, ptxdrf.FindingWeakConsumerPoll}},
		// The same with an all-ready flag: every thread starts ready,
		// the waiter clears it on a timeout, and bar.red.and gates the
		// load. Here an undecided reduction must let the load run.
		{name: "ready_red_and", prod: prodP1, cons: consAbort(t, "and", "%p5", "@!%p4 bra L_abort;", "setp.ne.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1", "setp.eq.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1", "setp.eq.u32 %p5, %r1, %r1;\nL_join:", "setp.ne.u32 %p5, %r1, %r1;\nL_join:"), want: ptxdrf.Proved},
		{name: "ready_red_or", prod: prodP1, cons: edit(t, consAbort(t, "and", "%p5", "@!%p4 bra L_abort;", "setp.ne.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1", "setp.eq.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1", "setp.eq.u32 %p5, %r1, %r1;\nL_join:", "setp.ne.u32 %p5, %r1, %r1;\nL_join:"), "bar.red.and", "bar.red.or"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "ready_red_and_data_input", prod: prodP1, cons: edit(t, consAbort(t, "and", "%p5", "@!%p4 bra L_abort;", "setp.ne.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1", "setp.eq.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1", "setp.eq.u32 %p5, %r1, %r1;\nL_join:", "setp.ne.u32 %p5, %r1, %r1;\nL_join:"), "setp.ne.u32 %p5, %r1, %r1;\nL_join:", "mov.u32 %r4, %clock;\n\tsetp.ne.u32 %p5, %r4, 0;\nL_join:"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "ready_red_and_count", prod: prodP1, cons: edit(t, consAbort(t, "and", "%p5", "@!%p4 bra L_abort;", "setp.ne.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1", "setp.eq.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1", "setp.eq.u32 %p5, %r1, %r1;\nL_join:", "setp.ne.u32 %p5, %r1, %r1;\nL_join:"), "\n{", " .reqntid 64\n{", "bar.red.and.pred %p4, 0, %p5;", "bar.red.and.pred %p4, 0, 32, %p5;"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingBroadcast, ptxdrf.FindingNoWait}},
		{name: "ready_red_and_popc", prod: prodP1, cons: edit(t, consAbort(t, "and", "%p5", "@!%p4 bra L_abort;", "setp.ne.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1", "setp.eq.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1", "setp.eq.u32 %p5, %r1, %r1;\nL_join:", "setp.ne.u32 %p5, %r1, %r1;\nL_join:"), "bar.red.and.pred %p4, 0, %p5;", "bar.red.popc.u32 %r5, 0, %p5;\n\tsetp.ne.u32 %p4, %r5, 0;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "ready_red_and_others_unset", prod: prodP1, cons: edit(t, consAbort(t, "and", "%p5", "@!%p4 bra L_abort;", "setp.ne.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1", "setp.eq.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1", "setp.eq.u32 %p5, %r1, %r1;\nL_join:", "setp.ne.u32 %p5, %r1, %r1;\nL_join:"), "setp.eq.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1", "setp.ne.u32 %p1"), want: ptxdrf.Proved},
		{name: "ready_red_and_guarded_input", prod: prodP1, cons: edit(t, consAbort(t, "and", "%p5", "@!%p4 bra L_abort;", "setp.ne.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1", "setp.eq.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1", "setp.eq.u32 %p5, %r1, %r1;\nL_join:", "setp.ne.u32 %p5, %r1, %r1;\nL_join:"), "setp.ne.u32 %p5, %r1, %r1;\nL_join:", "@%p3 setp.ne.u32 %p5, %r1, %r1;\nL_join:"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "ready_red_and_tid_input", prod: prodP1, cons: edit(t, consAbort(t, "and", "%p5", "@!%p4 bra L_abort;", "setp.ne.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1", "setp.eq.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1", "setp.eq.u32 %p5, %r1, %r1;\nL_join:", "setp.ne.u32 %p5, %r1, %r1;\nL_join:"), "\n{", " .reqntid 64\n{", "setp.ne.u32 %p5, %r1, %r1;\nL_join:", "setp.eq.u32 %p5, %r1, 5;\nL_join:"),
			want: ptxdrf.Proved},
		{name: "ready_red_and_two_values", prod: prodP1, cons: edit(t, consAbort(t, "and", "%p5", "@!%p4 bra L_abort;", "setp.ne.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1", "setp.eq.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1", "setp.eq.u32 %p5, %r1, %r1;\nL_join:", "setp.ne.u32 %p5, %r1, %r1;\nL_join:"), "@%p3 bra L_spin;", "@%p3 bra L_spin;\n\tmov.u32 %r4, %clock;\n\tsetp.ne.u32 %p3, %r4, 0;\n\t@%p3 bra L_join;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "ready_red_and_unset_path", prod: prodP1, cons: edit(t, consAbort(t, "and", "%p5", "@!%p4 bra L_abort;", "setp.ne.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1", "setp.eq.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1", "setp.eq.u32 %p5, %r1, %r1;\nL_join:", "setp.ne.u32 %p5, %r1, %r1;\nL_join:"), "setp.eq.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1", "setp.ne.u32 %p1", "@%p3 bra L_spin;", "@%p3 bra L_spin;\n\tmov.u32 %r4, %clock;\n\tsetp.ne.u32 %p3, %r4, 0;\n\t@%p3 bra L_join;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		{name: "ready_red_and_elect", prod: prodP1, cons: edit(t, consAbort(t, "and", "%p5", "@!%p4 bra L_abort;", "setp.ne.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1", "setp.eq.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1", "setp.eq.u32 %p5, %r1, %r1;\nL_join:", "setp.ne.u32 %p5, %r1, %r1;\nL_join:"), "setp.ne.u32 %p1, %r1, 0;\n\t@%p1 bra L_join;", "elect.sync %r4|%p1, 0xffffffff;\n\t@!%p1 bra L_join;"), want: ptxdrf.Proved},
		{name: "ready_red_and_elect_tid_input", prod: prodP1, cons: edit(t, consAbort(t, "and", "%p5", "@!%p4 bra L_abort;", "setp.ne.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1", "setp.eq.u32 %p5, %r1, %r1;\n\tsetp.ne.u32 %p1", "setp.eq.u32 %p5, %r1, %r1;\nL_join:", "setp.ne.u32 %p5, %r1, %r1;\nL_join:"), "\n{", " .reqntid 64\n{", "setp.ne.u32 %p1, %r1, 0;\n\t@%p1 bra L_join;", "elect.sync %r4|%p1, 0xffffffff;\n\t@!%p1 bra L_join;", "setp.ne.u32 %p5, %r1, %r1;\nL_join:", "setp.eq.u32 %p5, %r1, 5;\nL_join:"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		// trap ends the thread like exit (PTX 9.7.19.4): a waiter
		// that traps on the initial value holds no barrier.
		{name: "wait_trap_on_initial", prod: prodP1, cons: edit(t, consC1, "@%p2 bra L_spin;", "@%p2 bra L_ret;", "ret;\n}", "ret;\nL_ret:\n\ttrap;\n}"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoWait}},
		// The memory model does not apply to ld.global.nc (PTX 8.1),
		// and CUDA caches it only for data read-only for the kernel's
		// lifetime: a tile another CTA writes is not.
		{name: "cons_nc_tile_load", prod: prodP1, cons: edit(t, consC1, load, "ld.global.nc.f32 %f1, [%rd1];"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoncoherentLoad}},
		{name: "cons_nc_tile_load_named", prod: prodP1, cons: edit(t, consC1, load, "ld.global.nc.L1::no_allocate.v2.f32 {%f1, %f2}, [%rd1];"), opt: named,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoncoherentLoad}},
		{name: "cons_cg_tile_load", prod: prodP1, cons: edit(t, consC1, load, "ld.global.cg.f32 %f1, [%rd1];"), opt: named, want: ptxdrf.Proved},
		// The semaphore is one object: the same symbol and offset on
		// both sides, accessed only by morally strong operations.
		{name: "sem_symbol_mismatch", prod: globalSem(t, prodP1, sig1, "atom.release.gpu.global.add.u32 %r2, [gsem], 1;"),
			cons: edit(t, globalSem(t, consC1, poll, "ld.acquire.gpu.global.u32 %r2, [gsem2];"), ".visible .entry", ".global .align 8 .b8 gsem2[16];\n.visible .entry"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingSemaphoreMismatch}},
		{name: "sem_symbol_via_mov", prod: globalSem(t, prodP1, sig1, "atom.release.gpu.global.add.u32 %r2, [gsem], 1;"),
			cons: edit(t, globalSem(t, consC1, poll, "ld.acquire.gpu.global.u32 %r2, [%rd3];"), ".visible .entry", ".global .align 8 .b8 gsem2[16];\n.visible .entry", "L_spin:", "mov.u64 %rd3, gsem2;\nL_spin:"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingSemaphoreMismatch}},
		{name: "sem_symbol_same", prod: globalSem(t, prodP1, sig1, "atom.release.gpu.global.add.u32 %r2, [gsem], 1;"),
			cons: globalSem(t, consC1, poll, "ld.acquire.gpu.global.u32 %r2, [gsem];"), want: ptxdrf.Proved},
		{name: "sem_weak_store", prod: edit(t, prodP1, "bar.sync 0;", "st.global.u32 [%rd2], 2;\n\tbar.sync 0;"), cons: consC1,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingSemaphoreRace}},
		{name: "sem_cta_store", prod: edit(t, prodP1, "bar.sync 0;", "st.relaxed.cta.global.u32 [%rd2], 2;\n\tbar.sync 0;"), cons: consC1,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingSemaphoreRace}},
		{name: "sem_weak_store_indexed", prod: edit(t, prodP1, "bar.sync 0;", "mul.wide.u32 %rd3, %r1, 4;\n\tadd.u64 %rd3, %rd2, %rd3;\n\tst.global.u32 [%rd3], 2;\n\tbar.sync 0;"), cons: consC1,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingSemaphoreRace}},
		{name: "sem_gpu_store", prod: edit(t, prodP1, "bar.sync 0;", "st.relaxed.gpu.global.u32 [%rd2], 0;\n\tbar.sync 0;"), cons: consC1, want: ptxdrf.Proved},
		{name: "sem_weak_cons_load", prod: prodP1, cons: edit(t, consC1, load, load+"\n\tld.global.u32 %r3, [%rd2];"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingSemaphoreRace}},
		{name: "data_pred_setp_tid", prod: prodP1, cons: lanes(t, "mov.u32 %r3, %clock;\n\tsetp.ne.u32 %p1, %r1, %r3;"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingLoadBeforeAcquire, ptxdrf.FindingNoWait}},
		// A non-bulk cp.async reads the tile too (PTX 9.7.9.25).
		{name: "cons_cp_async", prod: prodP1, cons: smem(edit(t, consC1, load, "cp.async.ca.shared.global [smem], [%rd1], 16;")), want: ptxdrf.Proved},
		{name: "cons_cp_async_first", prod: prodP1, cons: smem(edit(t, consC1, "mov.u32 %r1, %tid.x;", "cp.async.ca.shared.global [smem], [%rd1], 16;\n\tmov.u32 %r1, %tid.x;")),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingLoadBeforeAcquire, ptxdrf.FindingNoWait}},
		// A generic access through a parameter pointer is global.
		{name: "prod_generic_store", prod: edit(t, prodP1, store, "st.f32 [%rd1], %f1;"), cons: consC1, want: ptxdrf.Proved},
		{name: "prod_generic_store_after_signal", prod: edit(t, prodP1, "L_done:", "st.f32 [%rd1], %f1;\nL_done:"), cons: consC1,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingStoreAfterSignal}},
		// A generic st of unknown provenance after the signal may
		// write the tile; before the gather it is ordered.
		{name: "prod_gen_st_after_signal", prod: edit(t, prodP1, "ld.param.u64 %rd2, [sem];", "ld.param.u64 %rd2, [sem];\n\tmov.u64 %rd3, %clock64;", "L_done:", "st.f32 [%rd3], %f1;\nL_done:"), cons: consC1,
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingUnknownProvenance}, reason: "generic address of unknown provenance"},
		{name: "prod_gen_st_before_gather", prod: edit(t, prodP1, "ld.param.u64 %rd2, [sem];", "ld.param.u64 %rd2, [sem];\n\tmov.u64 %rd3, %clock64;", "bar.sync 0;", "st.f32 [%rd3], %f1;\n\tbar.sync 0;"), cons: consC1,
			want: ptxdrf.Proved},
		{name: "prod_gen_st_and_race", prod: edit(t, prodP1, "ld.param.u64 %rd2, [sem];", "ld.param.u64 %rd2, [sem];\n\tmov.u64 %rd3, %clock64;", "L_done:", "st.f32 [%rd3], %f1;\n\tst.f32 [%rd1], %f1;\nL_done:"), cons: consC1,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingStoreAfterSignal, ptxdrf.FindingUnknownProvenance}},
		// A semaphore in a .global variable, addressed by its symbol.
		{name: "sem_symbol_offset_mismatch", prod: globalSem(t, prodP1, sig1, "atom.release.gpu.global.add.u32 %r2, [gsem+4], 1;"),
			cons: globalSem(t, consC1, poll, "ld.acquire.gpu.global.u32 %r2, [gsem+8];"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingSemaphoreMismatch}},
		{name: "sem_symbol_offset", prod: globalSem(t, prodP1, sig1, "atom.release.gpu.global.add.u32 %r2, [gsem+8], 1;"),
			cons: globalSem(t, consC1, poll, "ld.acquire.gpu.global.u32 %r2, [gsem+8];"), want: ptxdrf.Proved},
		// A signal through a pointer of unknown origin has no known
		// offset to compare.
		{name: "sem_unknown_pointer", prod: semAt(t, prodP1, "ld.global.u64 %rd3, [%rd2];", sig1), cons: semAt(t, consC1, "add.u64 %rd3, %rd2, 8;", poll), want: ptxdrf.Proved},
		// Signals or polls at two offsets have no one offset.
		{name: "sem_two_signal_offsets", prod: edit(t, semAt(t, prodP1, "add.u64 %rd3, %rd2, 8;", sig1), "L_done:", "atom.release.gpu.global.add.u32 %r2, [%rd2], 1;\nL_done:"),
			cons: semAt(t, consC1, "add.u64 %rd3, %rd2, 8;", poll), opt: named, want: ptxdrf.Proved},
		{name: "sem_two_poll_offsets", prod: prodP1, cons: edit(t, semAt(t, consC1, "add.u64 %rd3, %rd2, 8;", poll), "@%p2 bra L_spin;", "@%p2 bra L_spin;\n\tld.acquire.gpu.global.u32 %r2, [%rd2];"),
			opt: named, want: ptxdrf.Proved},
		// The semaphore pointer advances each iteration: no constant
		// offset after the loop head.
		{name: "sem_offset_loop", prod: edit(t, prodPersistentLoop, "L_next:", "L_next:\n\tadd.u64 %rd2, %rd2, 8;"),
			cons: semAt(t, consC1, "add.u64 %rd3, %rd2, 8;", poll), opt: named, want: ptxdrf.Proved},
		{name: "prod_red_signal_named", prod: edit(t, prodP2, "atom.relaxed.gpu.global.add.u32 %r2, [%rd2], 1;", "red.relaxed.gpu.global.add.u32 [%rd2], 1;"), cons: consC2, opt: named, want: ptxdrf.Proved},
		{name: "cons_atom_poll_named", prod: prodP2, cons: edit(t, consC2, "ld.relaxed.gpu.global.u32 %r2, [%rd2];", "atom.global.add.u32 %r2, [%rd2], 0;"), opt: named, want: ptxdrf.Proved},
		{name: "prod_no_signal_named", prod: edit(t, prodP1, "[%rd2], 1;", "[%rd1+64], 1;"), cons: consC1, opt: named,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingSemaphoreMismatch}, reason: `on parameter "sem"`},
		{name: "cons_no_poll_named", prod: prodP1, cons: edit(t, consC1, "[%rd2];", "[%rd1+64];"), opt: named,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingSemaphoreMismatch}, reason: `on parameter "sem"`},
		{name: "prod_no_store_named", prod: edit(t, prodP1, "[%rd1], %f1;", "[%rd1+64], %f1;", "ld.param.u64 %rd1, [data];", "ld.param.u64 %rd1, [sem];"), cons: consC1, opt: named,
			want: ptxdrf.Vacuous, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoTileAccess}, reason: `on parameter "data"`},
		{name: "cons_no_load_named", prod: prodP1, cons: edit(t, consC1, "ld.param.u64 %rd1, [data];", "ld.param.u64 %rd1, [sem];", load, "ld.global.f32 %f1, [%rd1+64];"), opt: named,
			want: ptxdrf.Vacuous, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoTileAccess}, reason: `on parameter "data"`},
		{name: "cons_volatile_poll_no_fence", prod: prodP1, cons: edit(t, consC1, poll, "ld.volatile.global.u32 %r2, [%rd2];"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingWeakConsumerPoll}, reason: "volatile (relaxed) read"},
		// A relaxed .cta access with no fence is a missing release or
		// acquire; a release or acquire at .cta is under-scoped. The
		// report carries the scope each side achieves.
		{name: "prod_relaxed_cta_no_fence", prod: edit(t, prodP1, sig1, "atom.relaxed.cta.global.add.u32 %r2, [%rd2], 1;"), cons: consC1,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingRelease}, scopes: []ptxdrf.MemScope{ptxdrf.ScopeNone, ptxdrf.ScopeGPU}},
		{name: "cons_relaxed_cta_no_fence", prod: prodP1, cons: edit(t, consC1, poll, "ld.relaxed.cta.global.u32 %r2, [%rd2];"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingWeakConsumerPoll}, scopes: []ptxdrf.MemScope{ptxdrf.ScopeGPU, ptxdrf.ScopeNone}},
		{name: "prod_release_cta", prod: edit(t, prodP1, sig1, "atom.release.cta.global.add.u32 %r2, [%rd2], 1;"), cons: consC1,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingUnderscopedSync}, scopes: []ptxdrf.MemScope{ptxdrf.ScopeCTA, ptxdrf.ScopeGPU}},
		{name: "cons_acquire_cta", prod: prodP1, cons: edit(t, consC1, poll, "ld.acquire.cta.global.u32 %r2, [%rd2];"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingUnderscopedSync}, scopes: []ptxdrf.MemScope{ptxdrf.ScopeGPU, ptxdrf.ScopeCTA}},
		{name: "scopes_sys", prod: prodSys, cons: consSys, want: ptxdrf.Proved, scopes: []ptxdrf.MemScope{ptxdrf.ScopeSys, ptxdrf.ScopeSys}},
		{name: "scopes_fenced", prod: prodP2, cons: consC2, want: ptxdrf.Proved, scopes: []ptxdrf.MemScope{ptxdrf.ScopeGPU, ptxdrf.ScopeGPU}},
		{name: "scopes_membar_cta", prod: edit(t, prodP2, fence, "membar.cta;"), cons: edit(t, consC2, fence, "fence.acq_rel.cluster;"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingUnderscopedSync}, scopes: []ptxdrf.MemScope{ptxdrf.ScopeCTA, ptxdrf.ScopeCluster}},
		{name: "scopes_two_fences", prod: edit(t, prodP2, fence, "fence.acq_rel.cta;\n\tfence.acq_rel.cluster;"), cons: edit(t, consC2, fence, "fence.acq_rel.cluster;\n\tfence.acq_rel.cta;"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingUnderscopedSync}, scopes: []ptxdrf.MemScope{ptxdrf.ScopeCluster, ptxdrf.ScopeCluster}},
		// Proxy, mbarrier_init and restricted fences are no release
		// fence for a relaxed signal.
		{name: "prod_proxy_fence", prod: edit(t, prodP2, fence, "fence.proxy.async.global;"), cons: consC2,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingRelease}},
		{name: "prod_mbarrier_init_fence", prod: edit(t, prodP2, fence, "fence.mbarrier_init.release.cluster;"), cons: consC2,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingRelease}},
		{name: "prod_restricted_fence", prod: edit(t, prodP2, fence, "fence.release.sync_restrict::shared::cta.cluster;"), cons: consC2,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingRelease}},
		{name: "prod_no_fence", prod: edit(t, prodP2, fence, "mov.u32 %r3, 0;"), cons: consC2,
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingRelease}},
		// An atom or red with no .scope is .gpu (PTX 9.7.15.5, 9.7.15.6):
		// unscoped release and acquire meet MinScope gpu; an explicit
		// .cta does not.
		{name: "prod_atom_release_unscoped", prod: edit(t, prodP1, sig1, "atom.release.global.add.u32 %r2, [%rd2], 1;"), cons: consC1,
			want: ptxdrf.Proved, scopes: []ptxdrf.MemScope{ptxdrf.ScopeGPU, ptxdrf.ScopeGPU}},
		{name: "prod_red_release_unscoped", prod: edit(t, prodP1, sig1, "red.release.global.add.u32 [%rd2], 1;"), cons: consC1,
			want: ptxdrf.Proved},
		{name: "cons_atom_acquire_unscoped", prod: prodP1, cons: edit(t, consC1, poll, "atom.acquire.global.add.u32 %r2, [%rd2], 0;"),
			want: ptxdrf.Proved, scopes: []ptxdrf.MemScope{ptxdrf.ScopeGPU, ptxdrf.ScopeGPU}},
		{name: "prod_atom_release_cta_min_gpu", prod: edit(t, prodP1, sig1, "atom.release.cta.global.add.u32 %r2, [%rd2], 1;"), cons: consC1,
			opt:  ptxdrf.HandoffOptions{MultiThreadProducer: true, MultiThreadConsumer: true, MinScope: ptxdrf.ScopeGPU},
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingUnderscopedSync}},
		// A generic ld or st whose address is of unknown provenance
		// may access the tile: before the acquire, or in a peer lane
		// before the broadcast, it makes the verdict unknown.
		{name: "gen_ld_before_poll", prod: prodP1, cons: edit(t, consC1, "mov.u32 %r1, %tid.x;", "mov.u64 %rd3, %clock64;\n\tld.u32 %r3, [%rd3];\n\tmov.u32 %r1, %tid.x;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingUnknownProvenance}, reason: "generic address of unknown provenance"},
		{name: "gen_st_before_poll", prod: prodP1, cons: edit(t, consC1, "mov.u32 %r1, %tid.x;", "mov.u64 %rd3, %clock64;\n\tmov.u32 %r1, %tid.x;\n\tst.u32 [%rd3], %r1;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingUnknownProvenance}, reason: "st.u32 at line 18"},
		{name: "gen_ld_peer_before_bar", prod: prodP1, cons: edit(t, consC1, "mov.u32 %r1, %tid.x;", "mov.u64 %rd3, %clock64;\n\tmov.u32 %r1, %tid.x;", "L_after:", "L_after:\n\tld.u32 %r3, [%rd3];"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingUnknownProvenance}},
		{name: "gen_ld_after_bar", prod: prodP1, cons: edit(t, consC1, "mov.u32 %r1, %tid.x;", "mov.u64 %rd3, %clock64;\n\tmov.u32 %r1, %tid.x;", load, load+"\n\tld.u32 %r3, [%rd3];"),
			want: ptxdrf.Proved},
		{name: "shared_ld_before_poll", prod: prodP1, cons: edit(t, consC1, "mov.u32 %r1, %tid.x;", "mov.u64 %rd3, %clock64;\n\tld.shared.u32 %r3, [%rd3];\n\tmov.u32 %r1, %tid.x;"),
			want: ptxdrf.Proved},
		{name: "gen_ld_param_before_poll", prod: prodP1, cons: edit(t, consC1, "mov.u32 %r1, %tid.x;", "ld.u32 %r3, [%rd1+8];\n\tmov.u32 %r1, %tid.x;"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingLoadBeforeAcquire, ptxdrf.FindingNoWait}},
		{name: "gen_st_param_before_poll", prod: prodP1, cons: edit(t, consC1, ".param .u64 sem\n)", ".param .u64 sem,\n\t.param .u64 out\n)", "mov.u32 %r1, %tid.x;", "ld.param.u64 %rd3, [out];\n\tmov.u32 %r1, %tid.x;\n\tst.u32 [%rd3], %r1;"),
			want: ptxdrf.Proved},
		// A consumer whose only loads are generic is vacuous only when
		// none of them is before the acquire.
		{name: "gen_only_before_poll", prod: prodP1, cons: edit(t, consC1, "mov.u32 %r1, %tid.x;", "mov.u64 %rd3, %clock64;\n\tld.u32 %r3, [%rd3];\n\tmov.u32 %r1, %tid.x;", load, "ld.f32 %f1, [%rd3];"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoTileAccess, ptxdrf.FindingUnknownProvenance}},
		{name: "gen_only_after_bar", prod: prodP1, cons: edit(t, consC1, "mov.u32 %r1, %tid.x;", "mov.u64 %rd3, %clock64;\n\tmov.u32 %r1, %tid.x;", load, "ld.f32 %f1, [%rd3];"),
			want: ptxdrf.Vacuous, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoTileAccess}},
		{name: "gen_only_cta_poll", prod: prodP1, cons: edit(t, consC2, "ld.relaxed.gpu.global.u32", "ld.relaxed.cta.global.u32", "mov.u32 %r1, %tid.x;", "mov.u64 %rd3, %clock64;\n\tmov.u32 %r1, %tid.x;", load, "ld.f32 %f1, [%rd3];"),
			want: ptxdrf.Vacuous, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingNoTileAccess}},
		// In an all-thread consumer, between a relaxed poll and its
		// acquire fence is before the acquire too.
		{name: "gen_ld_before_fence", prod: prodP1, cons: edit(t, consC2, "@%p1 bra L_after;", "", "mov.u32 %r1, %tid.x;", "mov.u64 %rd3, %clock64;\n\tmov.u32 %r1, %tid.x;", "\tfence.acq_rel.gpu;", "\tld.u32 %r3, [%rd3];\n\tfence.acq_rel.gpu;"),
			want: ptxdrf.Unknown, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingUnknownProvenance}, reason: "before an acquire fence"},
		{name: "gen_ld_after_fence", prod: prodP1, cons: edit(t, consC2, "@%p1 bra L_after;", "", "mov.u32 %r1, %tid.x;", "mov.u64 %rd3, %clock64;\n\tmov.u32 %r1, %tid.x;", "\tfence.acq_rel.gpu;", "\tfence.acq_rel.gpu;\n\tld.u32 %r3, [%rd3];"),
			want: ptxdrf.Proved},
		{name: "gen_ld_and_race", prod: prodP1, cons: edit(t, consC1, "mov.u32 %r1, %tid.x;", "mov.u64 %rd3, %clock64;\n\tld.u32 %r3, [%rd3];\n\tmov.u32 %r1, %tid.x;", "L_after:\n\t"+bar, "L_after:"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingBroadcast, ptxdrf.FindingUnknownProvenance}},
		// One broadcast finding however many loads miss the barrier.
		{name: "cons_two_loads_no_bar", prod: prodP1, cons: edit(t, consC1, "L_after:\n\t"+bar, "L_after:", load, load+"\n\tld.global.f32 %f1, [%rd1+4];"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingMissingBroadcast}, nfind: 1},
		{name: "uniform_guard_load_bypasses", prod: prodP1, cons: edit(t, consC1, "mov.u32 %r1, %tid.x;", "ld.global.u32 %r1, [%rd2+8];", "L_after:\n\t"+bar, "L_after:"),
			want: ptxdrf.Racy, kinds: []ptxdrf.HandoffFindingKind{ptxdrf.FindingLoadBeforeAcquire, ptxdrf.FindingNoWait}},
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
			if tt.scopes != nil && (rep.ProducerScope != tt.scopes[0] || rep.ConsumerScope != tt.scopes[1]) {
				t.Errorf("scopes %v, %v; want %v", rep.ProducerScope, rep.ConsumerScope, tt.scopes)
			}
			if tt.reason != "" && !slices.ContainsFunc(rep.Findings, func(f ptxdrf.HandoffFinding) bool { return strings.Contains(f.Reason, tt.reason) }) {
				t.Errorf("no finding reason %q in %+v", tt.reason, rep.Findings)
			}
			if tt.nfind != 0 && len(rep.Findings) != tt.nfind {
				t.Errorf("%d findings, want %d: %+v", len(rep.Findings), tt.nfind, rep.Findings)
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

// globalSem declares a .global semaphore gsem in src and replaces op
// with op2, which addresses it.
// consAbort returns a single-lane consumer whose thread 0 spins at
// most 1000 times, sets %p5 on a timeout, and meets the other threads
// at bar.red.<op>.pred %p4, 0, <in>; skip guards the tile load. More
// arguments are edits applied after.
func consAbort(t *testing.T, op, in, skip string, oldnew ...string) string {
	t.Helper()
	src := `
.version 8.0
.target sm_90
.address_size 64
.visible .entry cons(
	.param .u64 data,
	.param .u64 sem
)
{
	.reg .pred %p<6>;
	.reg .b32 %r<6>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p5, %r1, %r1;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra L_join;
	mov.u32 %r3, 0;
L_spin:
	ld.acquire.gpu.global.u32 %r2, [%rd2];
	setp.ge.u32 %p2, %r2, 1;
	@%p2 bra L_join;
	add.u32 %r3, %r3, 1;
	setp.lt.u32 %p3, %r3, 1000;
	@%p3 bra L_spin;
	setp.eq.u32 %p5, %r1, %r1;
L_join:
	bar.red.` + op + `.pred %p4, 0, ` + in + `;
	` + skip + `
	ld.global.f32 %f1, [%rd1];
	ret;
L_abort:
	@!%p1 trap;
	ret;
}
`
	return edit(t, src, oldnew...)
}

// allRedOr returns a consumer in which every thread reads the semaphore
// once and skips the tile load when bar.red.or over tid != 0 is false;
// shape is the entry's thread-count directive.
func allRedOr(t *testing.T, shape string) string {
	t.Helper()
	return `
.version 8.0
.target sm_90
.address_size 64
.visible .entry cons(
	.param .u64 data,
	.param .u64 sem
)` + shape + `
{
	.reg .pred %p<6>;
	.reg .b32 %r<6>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	mov.u32 %r1, %tid.x;
	ld.acquire.gpu.global.u32 %r2, [%rd2];
	setp.ne.u32 %p3, %r1, 0;
	bar.red.or.pred %p4, 0, %p3;
	@!%p4 bra L_skip;
	ld.global.f32 %f1, [%rd1];
L_skip:
	ret;
}
`
}

// volAbort is consAbort with a volatile poll and an acquire fence on
// its success path only.
func volAbort(t *testing.T, skip string) string {
	t.Helper()
	return consAbort(t, "or", "%p5", skip,
		"ld.acquire.gpu.global.u32", "ld.volatile.global.u32",
		"@%p2 bra L_join;", "@%p2 bra L_ok;",
		"L_join:", "bra L_join;\nL_ok:\n\tfence.acq_rel.gpu;\nL_join:")
}

// consFlag returns a single-lane consumer shaped as nvcc lowers
// __syncthreads_or over an integer abort cause: thread 0 spins at most
// 1000 times and leaves the cause in %r4 (7 on a timeout, 4 when its
// spin count is spent, which a %clock test chooses), re-tests it
// before the acquire fence, and clears it there; the barrier's input
// and result each pass through selp and setp. More arguments are edits
// applied after.
func consFlag(t *testing.T, oldnew ...string) string {
	t.Helper()
	src := `
.version 8.0
.target sm_90
.address_size 64
.visible .entry cons(
	.param .u64 data,
	.param .u64 sem
)
{
	.reg .pred %p<9>;
	.reg .b32 %r<9>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	mov.u32 %r4, 0;
	@%p1 bra L_join;
	mov.u32 %r3, 0;
L_spin:
	ld.acquire.gpu.global.u32 %r2, [%rd2];
	setp.ge.u32 %p2, %r2, 1;
	mov.u32 %r4, 0;
	@%p2 bra L_check;
	mov.u32 %r6, %clock;
	setp.eq.u32 %p3, %r6, 0;
	mov.u32 %r4, 7;
	@%p3 bra L_check;
	add.u32 %r3, %r3, 1;
	setp.eq.u32 %p7, %r3, 1000;
	mov.u32 %r4, 4;
	@%p7 bra L_check;
	bra L_spin;
L_check:
	setp.ne.u32 %p6, %r4, 0;
	@%p6 bra L_join;
	fence.acq_rel.gpu;
	mov.u32 %r4, 0;
L_join:
	setp.ne.u32 %p7, %r4, 0;
	selp.u32 %r5, 1, 0, %p7;
	{
	.reg .pred %p1;
	.reg .pred %p2;
	setp.ne.u32 %p1, %r5, 0;
	bar.red.or.pred %p2, 0, %p1;
	selp.u32 %r7, 1, 0, %p2;
	}
	setp.ne.u32 %p8, %r7, 0;
	@%p8 bra L_abort;
	ld.global.f32 %f1, [%rd1];
L_abort:
	ret;
}
`
	return edit(t, src, oldnew...)
}

// flag64 is consFlag with the cause in the 64-bit %rd3, then edits.
func flag64(t *testing.T, oldnew ...string) string {
	t.Helper()
	src := strings.ReplaceAll(consFlag(t), "%r4", "%rd3")
	src = strings.ReplaceAll(src, "mov.u32 %rd3", "mov.u64 %rd3")
	src = strings.ReplaceAll(src, ".u32 %p6, %rd3", ".u64 %p6, %rd3")
	src = strings.ReplaceAll(src, ".u32 %p7, %rd3", ".u64 %p7, %rd3")
	return edit(t, src, oldnew...)
}

// inv returns consC1 with a spin that branches out to the load when
// setp sets %p2 and otherwise polls again.
func inv(t *testing.T, setp string) string {
	t.Helper()
	return edit(t, consC1, "setp.lt.u32 %p2, %r2, 1;\n\t@%p2 bra L_spin;", setp+"\n\t@%p2 bra L_after;\n\tbra L_spin;")
}

func globalSem(t *testing.T, src, op, op2 string) string {
	t.Helper()
	return edit(t, src, ".visible .entry", ".global .align 8 .b8 gsem[16];\n.visible .entry", op, op2)
}

// TestCheckTileHandoffEntries checks which entries CheckTileHandoff
// takes when none is named.
func TestCheckTileHandoffEntries(t *testing.T) {
	mt := ptxdrf.HandoffOptions{MultiThreadProducer: true, MultiThreadConsumer: true}
	// A consumer module with two entries: the first is the consumer.
	second := strings.Replace(consC1, ".visible .entry cons(", ".visible .entry other(", 1)
	second = second[strings.Index(second, ".visible"):]
	rep, err := ptxdrf.CheckTileHandoff([]byte(prodP1), []byte(consC1+second), mt)
	if err != nil {
		t.Fatal(err)
	}
	if rep.ConsumerEntry != "cons" {
		t.Errorf("consumer entry %q, want cons", rep.ConsumerEntry)
	}
	// A .func is not an entry.
	helper := strings.Replace(prodP1, ".visible .entry prod(", ".func helper(\n\t.param .u64 data\n)\n{\n\tret;\n}\n.visible .entry prod(", 1)
	rep, err = ptxdrf.CheckTileHandoff([]byte(helper), []byte(consC1), mt)
	if err != nil {
		t.Fatal(err)
	}
	if rep.ProducerEntry != "prod" || rep.Verdict != ptxdrf.Proved {
		t.Errorf("producer entry %q, verdict %v; want prod, proved", rep.ProducerEntry, rep.Verdict)
	}
	// One module with one entry: it is both producer and consumer.
	rep, err = ptxdrf.CheckTileHandoff([]byte(prodP1), nil, mt)
	if err != nil {
		t.Fatal(err)
	}
	if rep.ProducerEntry != "prod" || rep.ConsumerEntry != "prod" {
		t.Errorf("entries %q, %q; want prod, prod", rep.ProducerEntry, rep.ConsumerEntry)
	}
	// A module with no entry is an error.
	noEntry := strings.Replace(prodP1, ".visible .entry prod(", ".func prod(", 1)
	if _, err := ptxdrf.CheckTileHandoff([]byte(noEntry), []byte(consC1), mt); err == nil {
		t.Error("no error for a producer module with no entry")
	}
	// A missing function is unknown.
	m, err := ptxast.ParseString(prodP1)
	if err != nil {
		t.Fatal(err)
	}
	var prod *ptxast.Func
	for _, d := range m.Decls {
		if f, ok := d.(*ptxast.Func); ok {
			prod = f
		}
	}
	if rep := ptxdrf.CheckTileHandoffFuncs(prod, nil, mt); rep.Verdict != ptxdrf.Unknown {
		t.Errorf("nil consumer: verdict %v, want unknown", rep.Verdict)
	}
	if rep := ptxdrf.CheckTileHandoffFuncs(nil, prod, mt); rep.Verdict != ptxdrf.Unknown {
		t.Errorf("nil producer: verdict %v, want unknown", rep.Verdict)
	}
}

// reqntid gives the entry in src a .reqntid of n threads.
func reqntid(src string, n int) string {
	return strings.Replace(src, ")\n{", fmt.Sprintf(")\n.reqntid %d, 1, 1\n{", n), 1)
}

// lanes returns consC1 with its lane predicate computed by pred, which
// sets %p1.
func lanes(t *testing.T, pred string) string {
	t.Helper()
	return edit(t, consC1, "%p<3>", "%p<5>", "setp.ne.u32 %p1, %r1, 0;", pred)
}
