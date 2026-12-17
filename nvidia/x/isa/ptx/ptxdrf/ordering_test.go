// The kernels orderingRing and orderingStore in this file are adapted
// from litmus tests of Lachesis (https://github.com/builtin-pb/lachesis,
// commit bff6b9f7), Copyright 2026 the Lachesis authors, licensed under
// the Apache License, Version 2.0. Each names the litmus file it comes
// from. They were changed from the litmus format to PTX entry kernels
// and, where noted, widened to more threads.

package ptxdrf

import (
	"slices"
	"strings"
	"testing"
)

// orderingHead declares a 64-thread CTA with two mbarriers, a 16-byte
// tile and a word x. Thread 0 and thread 32 are in different warps.
const orderingHead = `
.version 8.6
.target sm_90a
.address_size 64
.visible .entry k(
	.param .u64 k_src
)
.reqntid 64, 1, 1
{
	.reg .pred %p<8>;
	.reg .b32 %r<8>;
	.reg .b64 %rd<8>;
	.shared .align 8 .b64 full;
	.shared .align 8 .b64 empty;
	.shared .align 16 .b8 tile[16];
	.shared .align 4 .b32 x;
	ld.param.u64 %rd5, [k_src];
	mov.u32 %r1, %tid.x;
`

// orderingPublish: thread 0 stores x and arrives on full; thread 32
// waits on full and loads x.
const orderingPublish = orderingHead + `
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra $L_noinit;
	mbarrier.init.shared::cta.b64 [full], 1;
$L_noinit:
	bar.sync 0;
	@%p1 bra $L_reader;
	st.shared.u32 [x], 1;
	mbarrier.arrive.shared::cta.b64 %rd0, [full];
	bra.uni $L_done;
$L_reader:
	setp.ne.u32 %p4, %r1, 32;
	@%p4 bra $L_done;
$L_wf:
	mbarrier.try_wait.parity.shared::cta.b64 %p3, [full], 0;
	@!%p3 bra $L_wf;
	ld.shared.u32 %r2, [x];
$L_done:
	ret;
}
`

// orderingCarry: thread 0 stores x, arrives with expect_tx on full and
// issues a bulk copy that completes on full; thread 32 waits on full and
// loads x.
const orderingCarry = orderingHead + `
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra $L_noinit;
	mbarrier.init.shared::cta.b64 [full], 1;
$L_noinit:
	bar.sync 0;
	@%p1 bra $L_reader;
	st.shared.u32 [x], 1;
	mbarrier.arrive.expect_tx.shared::cta.b64 %rd0, [full], 16;
	cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [tile], [%rd5], 16, [full];
	bra.uni $L_done;
$L_reader:
	setp.ne.u32 %p4, %r1, 32;
	@%p4 bra $L_done;
$L_wf:
	mbarrier.try_wait.parity.shared::cta.b64 %p3, [full], 0;
	@!%p3 bra $L_wf;
	ld.shared.u32 %r2, [x];
	ld.shared.u32 %r3, [tile];
$L_done:
	ret;
}
`

// orderingRing (Lachesis litmus proxies/ring-reader-proxy-fence-arrive-
// refill-not-read, one CTA): thread 32 reads the tile, fences the proxies
// and arrives on empty; thread 0 waits on empty and refills the tile with
// a bulk copy.
const orderingRing = orderingHead + `
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra $L_noinit;
	mov.u32 %r0, 3;
	st.shared.u32 [tile], %r0;
	fence.proxy.async.shared::cta;
	mbarrier.init.shared::cta.b64 [full], 1;
	mbarrier.init.shared::cta.b64 [empty], 1;
$L_noinit:
	bar.sync 0;
	@%p1 bra $L_reader;
$L_we:
	mbarrier.try_wait.parity.shared::cta.b64 %p2, [empty], 0;
	@!%p2 bra $L_we;
	mbarrier.arrive.expect_tx.shared::cta.b64 %rd0, [full], 16;
	cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [tile], [%rd5], 16, [full];
$L_wf:
	mbarrier.try_wait.parity.shared::cta.b64 %p3, [full], 0;
	@!%p3 bra $L_wf;
	bra.uni $L_done;
$L_reader:
	setp.ne.u32 %p4, %r1, 32;
	@%p4 bra $L_done;
	ld.shared.u32 %r2, [tile];
	fence.proxy.async.shared::cta;
	mbarrier.arrive.shared::cta.b64 %rd1, [empty];
$L_done:
	ret;
}
`

// orderingStore (Lachesis litmus async/bulk-store-wait-group-read-
// unfenced-overwrite-races, widened to two warps): thread 0 writes tile,
// stores it to global memory with a bulk copy and waits for the copy to
// read it; then thread 0 and, after a barrier, thread 32 overwrite tile.
const orderingStore = orderingHead + `
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra $L_sibling;
	st.shared.u32 [tile], 1;
	fence.proxy.async.shared::cta;
	cp.async.bulk.global.shared::cta.bulk_group [%rd5], [tile], 16;
	cp.async.bulk.commit_group;
	cp.async.bulk.wait_group.read 0;
	st.shared.u32 [tile], 2;
$L_sibling:
	bar.sync 0;
	setp.ne.u32 %p4, %r1, 32;
	@%p4 bra $L_done;
	st.shared.u32 [tile], 3;
$L_done:
	ret;
}
`

func TestCheckOrdering(t *testing.T) {
	tests := []struct {
		name     string
		src      string
		old, new string // an edit to src, if old is set
		want     Verdict
		race     [2]string // substrings of the two racing lines, in either order
		unknown  string    // for Unknown: a substring of some note
	}{
		{name: "publish", src: orderingPublish, want: Proved},
		{name: "publish_no_wait", src: orderingPublish,
			old: "mbarrier.try_wait.parity.shared::cta.b64 %p3, [full], 0;", new: "",
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},

		// PTX 9.7.15.16.16: an arrive is .release by default, and a
		// .relaxed one "does not provide any memory ordering semantics".
		// PTX 9.7.15.16.14: a standalone expect_tx takes only .relaxed.
		{name: "publish_release_arrive", src: orderingPublish,
			old: "mbarrier.arrive.shared::cta", new: "mbarrier.arrive.release.cta.shared::cta", want: Proved},
		{name: "publish_relaxed_arrive", src: orderingPublish,
			old: "mbarrier.arrive.shared::cta", new: "mbarrier.arrive.relaxed.cta.shared::cta",
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},
		{name: "carry_relaxed_arrive_expect_tx", src: orderingCarry,
			old: "mbarrier.arrive.expect_tx.shared::cta", new: "mbarrier.arrive.expect_tx.relaxed.cta.shared::cta",
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},
		{name: "carry_expect_tx_then_arrive", src: orderingCarry,
			old:  "mbarrier.arrive.expect_tx.shared::cta.b64 %rd0, [full], 16;",
			new:  "mbarrier.expect_tx.shared::cta.b64 [full], 16;\n\tmbarrier.arrive.shared::cta.b64 %rd0, [full];",
			want: Proved},
		{name: "carry_expect_tx_then_relaxed_arrive", src: orderingCarry,
			old:  "mbarrier.arrive.expect_tx.shared::cta.b64 %rd0, [full], 16;",
			new:  "mbarrier.expect_tx.shared::cta.b64 [full], 16;\n\tmbarrier.arrive.relaxed.cta.shared::cta.b64 %rd0, [full];",
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},

		// PTX 9.7.15.16.19: a wait is .acquire by default, and a .relaxed
		// one "does not provide any memory ordering semantics". A relaxed
		// wait followed by an acquire fence is an acquire pattern in PTX
		// 8.8, but the checker does not model fences: unknown, not proved.
		{name: "publish_acquire_wait", src: orderingPublish,
			old: "mbarrier.try_wait.parity.shared::cta", new: "mbarrier.try_wait.parity.acquire.cta.shared::cta", want: Proved},
		{name: "publish_relaxed_wait", src: orderingPublish,
			old: "mbarrier.try_wait.parity.shared::cta", new: "mbarrier.try_wait.parity.relaxed.cta.shared::cta",
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},
		// PTX 8.8: a strong read of the mbarrier followed by an acquire
		// fence is an acquire pattern, and a release fence followed by
		// a strong write of it (the arrive) is a release pattern. A
		// fence orders only across the pattern: a store after the
		// release fence, or a load before the acquire fence, is not.
		{name: "publish_relaxed_wait_fence", src: strings.Replace(orderingPublish,
			"mbarrier.try_wait.parity.shared::cta", "mbarrier.try_wait.parity.relaxed.cta.shared::cta", 1),
			old: "\tld.shared.u32 %r2, [x];", new: "\tfence.acq_rel.cta;\n\tld.shared.u32 %r2, [x];",
			want: Proved},
		{name: "publish_relaxed_wait_fence_sc", src: strings.Replace(orderingPublish,
			"mbarrier.try_wait.parity.shared::cta", "mbarrier.try_wait.parity.relaxed.cta.shared::cta", 1),
			old: "\tld.shared.u32 %r2, [x];", new: "\tfence.sc.cta;\n\tld.shared.u32 %r2, [x];",
			want: Proved},
		{name: "publish_relaxed_wait_membar", src: strings.Replace(orderingPublish,
			"mbarrier.try_wait.parity.shared::cta", "mbarrier.try_wait.parity.relaxed.cta.shared::cta", 1),
			old: "\tld.shared.u32 %r2, [x];", new: "\tmembar.cta;\n\tld.shared.u32 %r2, [x];",
			want: Proved},
		{name: "publish_relaxed_wait_release_fence", src: strings.Replace(orderingPublish,
			"mbarrier.try_wait.parity.shared::cta", "mbarrier.try_wait.parity.relaxed.cta.shared::cta", 1),
			old: "\tld.shared.u32 %r2, [x];", new: "\tfence.release.cta;\n\tld.shared.u32 %r2, [x];",
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},
		{name: "publish_relaxed_wait_fence_before_wait", src: strings.Replace(orderingPublish,
			"mbarrier.try_wait.parity.shared::cta", "mbarrier.try_wait.parity.relaxed.cta.shared::cta", 1),
			old: "$L_wf:\n", new: "\tfence.acq_rel.cta;\n$L_wf:\n",
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},
		{name: "publish_relaxed_arrive_fence", src: orderingPublish,
			old: "\tmbarrier.arrive.shared::cta", new: "\tfence.acq_rel.cta;\n\tmbarrier.arrive.relaxed.cta.shared::cta",
			want: Proved},
		{name: "publish_relaxed_arrive_acquire_fence", src: orderingPublish,
			old: "\tmbarrier.arrive.shared::cta", new: "\tfence.acquire.cta;\n\tmbarrier.arrive.relaxed.cta.shared::cta",
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},
		{name: "publish_relaxed_arrive_fence_before_store", src: orderingPublish,
			old: "\tst.shared.u32 [x], 1;\n\tmbarrier.arrive.shared::cta", new: "\tfence.acq_rel.cta;\n\tst.shared.u32 [x], 1;\n\tmbarrier.arrive.relaxed.cta.shared::cta",
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},
		{name: "publish_relaxed_both_fenced", src: strings.NewReplacer(
			"mbarrier.try_wait.parity.shared::cta", "mbarrier.try_wait.parity.relaxed.cta.shared::cta",
			"\tld.shared.u32 %r2, [x];", "\tfence.acq_rel.cta;\n\tld.shared.u32 %r2, [x];").Replace(orderingPublish),
			old: "\tmbarrier.arrive.shared::cta", new: "\tfence.acq_rel.cta;\n\tmbarrier.arrive.relaxed.cta.shared::cta",
			want: Proved},
		{name: "publish_relaxed_both_wait_unfenced", src: strings.Replace(orderingPublish,
			"mbarrier.try_wait.parity.shared::cta", "mbarrier.try_wait.parity.relaxed.cta.shared::cta", 1),
			old: "\tmbarrier.arrive.shared::cta", new: "\tfence.acq_rel.cta;\n\tmbarrier.arrive.relaxed.cta.shared::cta",
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},
		// PTX 8.8's form: the acquire fence guarded by the wait's result.
		{name: "publish_relaxed_wait_guarded_fence", src: strings.Replace(orderingPublish,
			"mbarrier.try_wait.parity.shared::cta", "mbarrier.try_wait.parity.relaxed.cta.shared::cta", 1),
			old: "\tld.shared.u32 %r2, [x];", new: "\t@%p3 fence.acquire.cta;\n\tld.shared.u32 %r2, [x];",
			want: Proved},
		// A fence orders only its own thread's pattern: here thread 0
		// fences, after the barrier, while thread 32 waits relaxed.
		{name: "publish_relaxed_wait_other_thread_fence", src: strings.Replace(orderingPublish,
			"mbarrier.try_wait.parity.shared::cta", "mbarrier.try_wait.parity.relaxed.cta.shared::cta", 1),
			old: "\tmbarrier.arrive.shared::cta.b64 %rd0, [full];", new: "\tmbarrier.arrive.shared::cta.b64 %rd0, [full];\n\tfence.acq_rel.cta;",
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},
		{name: "publish_relaxed_arrive_other_thread_fence", src: strings.Replace(orderingPublish,
			"\tmbarrier.arrive.shared::cta", "\tmbarrier.arrive.relaxed.cta.shared::cta", 1),
			old: "$L_wf:\n", new: "\tfence.acq_rel.cta;\n$L_wf:\n",
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},
		// One fence before the barrier, run by every thread, is in both
		// threads' program order but before the store: no pattern.
		{name: "publish_relaxed_arrive_fence_all_before_bar", src: strings.Replace(orderingPublish,
			"\tmbarrier.arrive.shared::cta", "\tmbarrier.arrive.relaxed.cta.shared::cta", 1),
			old: "\tbar.sync 0;", new: "\tfence.acq_rel.cta;\n\tbar.sync 0;",
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},
		// CUTLASS's inline-asm wait: a block-scoped predicate without
		// a % prefix, and the retry through an unconditional branch.
		{name: "publish_cutlass_wait", src: orderingPublish,
			old: "$L_wf:\n\tmbarrier.try_wait.parity.shared::cta.b64 %p3, [full], 0;\n\t@!%p3 bra $L_wf;\n",
			new: "\t{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\tmbarrier.try_wait.parity.shared::cta.b64 P1, [full], 0, 10000000;\n" +
				"\t@P1 bra DONE;\n\tbra LAB_WAIT;\n\tDONE:\n\t}\n",
			want: Proved},
		{name: "publish_cutlass_wait_no_retry", src: orderingPublish,
			old: "$L_wf:\n\tmbarrier.try_wait.parity.shared::cta.b64 %p3, [full], 0;\n\t@!%p3 bra $L_wf;\n",
			new: "\t{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\tmbarrier.try_wait.parity.shared::cta.b64 P1, [full], 0, 10000000;\n" +
				"\t@P1 bra DONE;\n\tbra DONE;\n\tDONE:\n\t}\n",
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},
		// CUTLASS's selp form: the wait's result reaches the retry
		// branch through selp and setp. Threads 32 to 63 all wait.
		{name: "publish_selp_wait_warp", src: strings.Replace(orderingPublish,
			"setp.ne.u32 %p4, %r1, 32;", "setp.lt.u32 %p4, %r1, 32;", 1),
			old: "$L_wf:\n\tmbarrier.try_wait.parity.shared::cta.b64 %p3, [full], 0;\n\t@!%p3 bra $L_wf;\n",
			new: "$L_wf:\n\t{\n\t.reg .pred P1;\n\tmbarrier.try_wait.parity.shared::cta.b64 P1, [full], 0;\n" +
				"\tselp.b32 %r5, 1, 0, P1;\n\t}\n\tsetp.eq.s32 %p5, %r5, 0;\n\t@%p5 bra $L_wf;\n",
			want: Proved},
		{name: "publish_selp_wait_warp_inverted", src: strings.Replace(orderingPublish,
			"setp.ne.u32 %p4, %r1, 32;", "setp.lt.u32 %p4, %r1, 32;", 1),
			old: "$L_wf:\n\tmbarrier.try_wait.parity.shared::cta.b64 %p3, [full], 0;\n\t@!%p3 bra $L_wf;\n",
			new: "$L_wf:\n\t{\n\t.reg .pred P1;\n\tmbarrier.try_wait.parity.shared::cta.b64 P1, [full], 0;\n" +
				"\tselp.b32 %r5, 1, 0, P1;\n\t}\n\tsetp.ne.s32 %p5, %r5, 0;\n\t@!%p5 bra $L_wf;\n",
			want: Proved},
		// Branching forward on the wrong polarity is no retry loop: a
		// one-shot test run by many threads stays unknown.
		{name: "publish_selp_wait_warp_wrong_polarity", src: strings.Replace(orderingPublish,
			"setp.ne.u32 %p4, %r1, 32;", "setp.lt.u32 %p4, %r1, 32;", 1),
			old: "$L_wf:\n\tmbarrier.try_wait.parity.shared::cta.b64 %p3, [full], 0;\n\t@!%p3 bra $L_wf;\n",
			new: "$L_wf:\n\t{\n\t.reg .pred P1;\n\tmbarrier.try_wait.parity.shared::cta.b64 P1, [full], 0;\n" +
				"\tselp.b32 %r5, 1, 0, P1;\n\t}\n\tsetp.ne.s32 %p5, %r5, 0;\n\t@%p5 bra $L_wf;\n",
			want: Unknown, unknown: "more than one thread"},
		{name: "publish_fence_no_barrier", src: strings.Replace(orderingPublish,
			"\tmbarrier.try_wait.parity.shared::cta.b64 %p3, [full], 0;\n\t@!%p3 bra $L_wf;\n", "\tfence.sc.cta;\n", 1),
			old: "\tmbarrier.arrive.shared::cta.b64 %rd0, [full];", new: "\tfence.sc.cta;",
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},

		// PTX 8.9.1.1: a bulk copy's complete-tx "does not transitively
		// establish ordering with respect to prior instructions from the
		// issuing thread"; it carries only the copy's own writes.
		{name: "carry", src: orderingCarry, want: Proved},
		{name: "carry_store_after_arrive", src: orderingCarry,
			old:  "\tst.shared.u32 [x], 1;\n\tmbarrier.arrive.expect_tx.shared::cta.b64 %rd0, [full], 16;",
			new:  "\tmbarrier.arrive.expect_tx.shared::cta.b64 %rd0, [full], 16;\n\tst.shared.u32 [x], 1;",
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},
		// PTX 8.8's own example: a relaxed try_wait that observes a bulk
		// copy's completion, then an acquire fence.
		{name: "carry_relaxed_wait_fence", src: strings.Replace(orderingCarry,
			"mbarrier.try_wait.parity.shared::cta", "mbarrier.try_wait.parity.relaxed.cta.shared::cta", 1),
			old: "\tld.shared.u32 %r2, [x];", new: "\tfence.acquire.cta;\n\tld.shared.u32 %r2, [x];",
			want: Proved},
		{name: "carry_relaxed_wait", src: strings.Replace(orderingCarry,
			"mbarrier.try_wait.parity.shared::cta", "mbarrier.try_wait.parity.relaxed.cta.shared::cta", 1),
			want: Racy, race: [2]string{"cp.async.bulk", "ld.shared.u32 %r3, [tile]"}},
		// A release fence before a weak bulk copy releases nothing: the
		// copy performs no strong write, so they make no pattern (PTX 8.8).
		{name: "carry_fence_before_weak_copy", src: orderingCarry,
			old:  "\tmbarrier.arrive.expect_tx.shared::cta.b64 %rd0, [full], 16;\n",
			new:  "\tmbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 %rd0, [full], 16;\n\tfence.release.cta;\n",
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},
		{name: "carry_fence_before_strong_copy", src: strings.Replace(orderingCarry,
			"complete_tx::bytes [tile]", "complete_tx::bytes.relaxed.cta [tile]", 1),
			old:  "\tmbarrier.arrive.expect_tx.shared::cta.b64 %rd0, [full], 16;\n",
			new:  "\tmbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 %rd0, [full], 16;\n\tfence.release.cta;\n",
			want: Unknown},
		// A tensor copy's box is in the tensor map, which the PTX does
		// not hold, so its extent is unknown; it surely writes its first
		// byte. The reader skips the wait.
		{name: "carry_tensor_no_wait_first_byte", src: carryTensor(orderingCarry),
			old: "\tmbarrier.try_wait.parity.shared::cta.b64 %p3, [full], 0;\n\t@!%p3 bra $L_wf;\n", new: "",
			want: Racy, race: [2]string{"cp.async.bulk.tensor", "ld.shared.u32 %r3, [tile]"}},
		{name: "carry_tensor_no_wait_later_byte", src: carryTensor(orderingCarry),
			old:  "\tmbarrier.try_wait.parity.shared::cta.b64 %p3, [full], 0;\n\t@!%p3 bra $L_wf;\n\tld.shared.u32 %r2, [x];\n\tld.shared.u32 %r3, [tile];",
			new:  "\tld.shared.u32 %r3, [tile+8];",
			want: Unknown, unknown: "tensor map"},
		{name: "carry_tensor", src: carryTensor(orderingCarry), want: Proved},
		// The wait completes on its arrivals although the copy's
		// transaction bytes are unknown, so the reader's accesses after
		// it are checked.
		{name: "carry_tensor_store_after_arrive", src: carryTensor(orderingCarry),
			old: "\tbra.uni $L_done;\n$L_reader:", new: "\tst.shared.u32 [x], 2;\n\tbra.uni $L_done;\n$L_reader:",
			want: Racy, race: [2]string{"st.shared.u32 [x], 2", "ld.shared.u32 %r2, [x]"}},
		{name: "carry_no_wait", src: orderingCarry,
			old: "mbarrier.try_wait.parity.shared::cta.b64 %p3, [full], 0;", new: "",
			want: Racy, race: [2]string{"cp.async.bulk", "ld.shared.u32 %r3, [tile]"}},

		// PTX 8.6: "A proxy fence is required to synchronize memory
		// operations across different proxies", a generic read before an
		// async-proxy write included. Lachesis records the unfenced ring
		// overtaking the read on hardware (T520).
		{name: "ring", src: orderingRing, want: Proved},
		{name: "ring_reader_unfenced", src: orderingRing,
			old: "\tfence.proxy.async.shared::cta;\n\tmbarrier.arrive.shared::cta.b64 %rd1", new: "\tmbarrier.arrive.shared::cta.b64 %rd1",
			want: Racy, race: [2]string{"ld.shared.u32 %r2, [tile]", "cp.async.bulk"}},
		{name: "ring_reader_fence_after_arrive", src: orderingRing,
			old:  "\tfence.proxy.async.shared::cta;\n\tmbarrier.arrive.shared::cta.b64 %rd1, [empty];",
			new:  "\tmbarrier.arrive.shared::cta.b64 %rd1, [empty];\n\tfence.proxy.async.shared::cta;",
			want: Racy, race: [2]string{"ld.shared.u32 %r2, [tile]", "cp.async.bulk"}},
		// PTX 9.7.10.28.6.2: wait_group.read waits only for the source
		// reads; the implicit proxy fence comes with a copy's completion
		// (9.7.10.28.1.2). Read literally, a generic overwrite after
		// wait_group.read needs a fence.proxy.async (8.6). Lachesis
		// reads the .read completion as the crossing (D-RDF, disputed).
		{name: "store_read_wait_overwrite", src: orderingStore,
			want: Racy, race: [2]string{"cp.async.bulk.global", "st.shared.u32 [tile], 2"}},
		{name: "store_read_wait_sibling_overwrite", src: orderingStore,
			old: "\tst.shared.u32 [tile], 2;\n", new: "",
			want: Racy, race: [2]string{"cp.async.bulk.global", "st.shared.u32 [tile], 3"}},
		{name: "store_read_wait_fence_overwrite", src: orderingStore,
			old: "wait_group.read 0;", new: "wait_group.read 0;\n\tfence.proxy.async.shared::cta;", want: Proved},
		{name: "store_fence_before_read_wait_overwrite", src: orderingStore,
			old: "\tcp.async.bulk.wait_group.read 0;", new: "\tfence.proxy.async.shared::cta;\n\tcp.async.bulk.wait_group.read 0;",
			want: Racy, race: [2]string{"cp.async.bulk.global", "st.shared.u32 [tile], 2"}},
		{name: "store_full_wait_overwrite", src: orderingStore,
			old: "wait_group.read 0;", new: "wait_group 0;", want: Proved},
		{name: "ring_no_empty_wait", src: orderingRing,
			old: "mbarrier.try_wait.parity.shared::cta.b64 %p2, [empty], 0;", new: "",
			want: Racy, race: [2]string{"ld.shared.u32 %r2, [tile]", "cp.async.bulk"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			src := tt.src
			if tt.old != "" {
				src = strings.Replace(src, tt.old, tt.new, 1)
				if src == tt.src {
					t.Fatal("edit changed nothing")
				}
			}
			checkOrdering(t, src, Options{Solver: solver(t)}, tt.want, tt.race)
			if tt.unknown != "" {
				rs, _ := Check([]byte(src), Options{Solver: solver(t)})
				if !slices.ContainsFunc(rs[0].Unknown, func(n Note) bool { return strings.Contains(n.Reason, tt.unknown) }) {
					t.Errorf("no unknown note %q in %v", tt.unknown, rs[0].Unknown)
				}
			}
		})
	}
}

func checkOrdering(t *testing.T, src string, opt Options, want Verdict, race [2]string) {
	t.Helper()
	rs, err := Check([]byte(src), opt)
	if err != nil {
		t.Fatal(err)
	}
	if len(rs) != 1 {
		t.Fatalf("got %d reports, want 1", len(rs))
	}
	r := rs[0]
	if r.Verdict != want {
		t.Fatalf("verdict %v, want %v; races %+v; unknown %v", r.Verdict, want, r.Races, r.Unknown)
	}
	if r.Pairs == 0 && want != Unknown {
		t.Errorf("checked 0 pairs")
	}
	if want != Racy {
		return
	}
	l1, l2 := lineOf(t, src, race[0]), lineOf(t, src, race[1])
	for _, x := range r.Races {
		if x.First.Line == l1 && x.Second.Line == l2 || x.First.Line == l2 && x.Second.Line == l1 {
			return
		}
	}
	t.Errorf("no race between lines %d and %d in %+v", l1, l2, r.Races)
}

// lineOf returns the 1-based line of the only line of src containing s.
func lineOf(t *testing.T, src, s string) int {
	t.Helper()
	n := 0
	for i, l := range strings.Split(src, "\n") {
		if strings.Contains(l, s) {
			if n != 0 {
				t.Fatalf("%q is on lines %d and %d", s, n, i+1)
			}
			n = i + 1
		}
	}
	if n == 0 {
		t.Fatalf("%q not found", s)
	}
	return n
}

// carryTensor makes the carry kernel's bulk copy a 1-D tensor copy.
func carryTensor(src string) string {
	return strings.Replace(src,
		"cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [tile], [%rd5], 16, [full];",
		"cp.async.bulk.tensor.1d.shared::cta.global.mbarrier::complete_tx::bytes [tile], [%rd5, {%r1}], [full];", 1)
}
