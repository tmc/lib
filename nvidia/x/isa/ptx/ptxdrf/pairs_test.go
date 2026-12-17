package ptxdrf

import (
	"slices"
	"strings"
	"testing"
)

// twoThreads returns a kernel in which thread 0 runs a and thread 32
// runs b.
func twoThreads(a, b string) string {
	return orderingHead + `
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra $L_b;
` + a + `	bra.uni $L_done;
$L_b:
	setp.ne.u32 %p4, %r1, 32;
	@%p4 bra $L_done;
` + b + `$L_done:
	ret;
}
`
}

// unknownStore stores through an address loaded from tile, which no
// thread writes.
const unknownStore = `	ld.shared.u32 %r3, [tile];
	cvt.u64.u32 %rd2, %r3;
	st.shared.u32 [%rd2], 2;
`

// TestCheckPairs checks how conflicting pairs are found and classified.
// Each case kills mutants of race.go and order.go that survived the
// rest of the tests.
func TestCheckPairs(t *testing.T) {
	tests := []struct {
		name    string
		src     string
		want    Verdict
		race    [2]string // for Racy: substrings of the two lines
		unknown string    // for Unknown: a substring of some note
	}{
		// An atomic and a plain access conflict; two atomics do not.
		{name: "atomic_plain",
			src:  twoThreads("\tatom.shared.add.u32 %r2, [x], 1;\n", "\tst.shared.u32 [x], 2;\n"),
			want: Unknown, unknown: "synchronizes through memory"},
		{name: "atomic_atomic",
			src:  twoThreads("\tatom.shared.add.u32 %r2, [x], 1;\n", "\tatom.shared.add.u32 %r3, [x], 1;\n"),
			want: Vacuous},
		{name: "atomic_load",
			src:  twoThreads("\tatom.shared.add.u32 %r2, [x], 1;\n", "\tld.shared.u32 %r3, [x];\n"),
			want: Unknown, unknown: "synchronizes through memory"},
		{name: "reduction_load",
			src:  twoThreads("\tred.shared.add.u32 [x], 1;\n", "\tld.shared.u32 %r3, [x];\n"),
			want: Unknown, unknown: "synchronizes through memory"},
		{name: "reduction_reduction",
			src:  twoThreads("\tred.shared.add.u32 [x], 1;\n", "\tred.shared.add.u32 [x], 1;\n"),
			want: Vacuous},
		// A generic access through a pointer parameter is global; one
		// through a shared variable is shared; one through any other
		// address may be shared.
		{name: "generic_global",
			src:  twoThreads("\tst.u32 [%rd5], 1;\n", "\tst.u32 [%rd5], 2;\n"),
			want: Vacuous},
		{name: "generic_shared",
			src:  twoThreads("\tst.u32 [x], 1;\n", "\tld.shared.u32 %r3, [x];\n"),
			want: Racy, race: [2]string{"st.u32 [x]", "ld.shared.u32 %r3, [x]"}},
		{name: "generic_unknown",
			src:  twoThreads("\tst.shared.u32 [x], 1;\n", "\tld.shared.u32 %r3, [tile];\n\tcvt.u64.u32 %rd2, %r3;\n\tst.u32 [%rd2], 2;\n"),
			want: Unknown, unknown: "may overlap: unknown address"},
		// bar.red is a barrier; its first operand is the result.
		{name: "barrier_reduction",
			src: strings.Replace(twoThreads("", "\tld.shared.u32 %r2, [x];\n"),
				"\tsetp.ne.u32 %p1, %r1, 0;\n",
				"\tsetp.ne.u32 %p1, %r1, 0;\n\t@!%p1 st.shared.u32 [x], 1;\n\tbar.red.popc.u32 %r4, 0, %p1;\n", 1),
			want: Proved},
		{name: "barrier_reduction_count",
			src: strings.Replace(twoThreads("", "\tld.shared.u32 %r2, [x];\n"),
				"\tsetp.ne.u32 %p1, %r1, 0;\n",
				"\tsetp.ne.u32 %p1, %r1, 0;\n\t@!%p1 st.shared.u32 [x], 1;\n\tbar.red.popc.u32 %r4, 0, 64, %p1;\n", 1),
			want: Proved},
		// membar is a fence.sc: it acquires what a relaxed wait
		// observed (PTX 9.7.15.4).
		// bar.red and mbarrier.arrive write their result register:
		// its earlier value no longer holds.
		{name: "barrier_reduction_result",
			src: orderingHead + `
	mov.u32 %r4, 0;
	setp.ne.u32 %p1, %r1, 0;
	bar.red.popc.u32 %r4, 0, %p1;
	setp.ne.u32 %p5, %r4, 0;
	@%p5 st.shared.u32 [x], %r1;
	ret;
}
`, want: Unknown, unknown: "may overlap: 1*&x"},
		{name: "arrive_state",
			src: orderingHead + `
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra $L_noinit;
	mbarrier.init.shared::cta.b64 [full], 64;
$L_noinit:
	bar.sync 0;
	mov.u64 %rd2, 0;
	mbarrier.arrive.shared::cta.b64 %rd2, [full];
	setp.ne.u64 %p5, %rd2, 0;
	@%p5 st.shared.u32 [x], %r1;
	ret;
}
`, want: Unknown, unknown: "may overlap: 1*&x"},
		// Global, local and constant accesses are not shared, through
		// whatever pointer.
		{name: "global_loaded_pointer",
			src:  twoThreads("\tld.global.u64 %rd2, [%rd5];\n\tst.global.u32 [%rd2], 1;\n", "\tst.shared.u32 [x], 2;\n"),
			want: Vacuous},
		{name: "local_loaded_pointer",
			src:  twoThreads("\tld.global.u64 %rd2, [%rd5];\n\tst.local.u32 [%rd2], 1;\n", "\tst.shared.u32 [x], 2;\n"),
			want: Vacuous},
		{name: "const_loaded_pointer",
			src:  twoThreads("\tld.global.u64 %rd2, [%rd5];\n\tld.const.u32 %r3, [%rd2];\n", "\tst.shared.u32 [x], 2;\n"),
			want: Vacuous},
		// .shared::cta and .shared::cluster name shared memory: a
		// constant address is a shared address.
		{name: "shared_cta_constant",
			src:  twoThreads("\tmov.u64 %rd2, 4;\n\tst.shared::cta.u32 [%rd2], 1;\n", "\tmov.u64 %rd2, 8;\n\tst.shared::cta.u32 [%rd2], 2;\n"),
			want: Vacuous},
		{name: "shared_cluster_constant",
			src:  twoThreads("\tmov.u64 %rd2, 4;\n\tst.shared::cluster.u32 [%rd2], 1;\n", "\tmov.u64 %rd2, 8;\n\tst.shared::cluster.u32 [%rd2], 2;\n"),
			want: Vacuous},
		// A generic constant address may be shared.
		{name: "generic_constant",
			src:  twoThreads("\tmov.u64 %rd2, 4;\n\tst.u32 [%rd2], 1;\n", "\tst.shared.u32 [x], 2;\n"),
			want: Unknown, unknown: "may overlap: unknown address"},
		// Shared variables of any name length.
		{name: "generic_short_name",
			src: strings.Replace(twoThreads("\tst.u32 [s], 1;\n", "\tld.shared.u32 %r3, [s];\n"),
				"\t.shared .align 4 .b32 x;\n", "\t.shared .align 4 .b32 x;\n\t.shared .align 4 .b32 s;\n", 1),
			want: Racy, race: [2]string{"st.u32 [s]", "ld.shared.u32 %r3, [s]"}},
		{name: "generic_long_name",
			src: strings.Replace(twoThreads("\tst.u32 [buffer01], 1;\n", "\tld.shared.u32 %r3, [buffer01];\n"),
				"\t.shared .align 4 .b32 x;\n", "\t.shared .align 4 .b32 x;\n\t.shared .align 4 .b32 buffer01;\n", 1),
			want: Racy, race: [2]string{"st.u32 [buffer01]", "ld.shared.u32 %r3, [buffer01]"}},
		// Operations the checker does not model.
		{name: "arrive_drop_expect_tx",
			src:  twoThreads("\tmbarrier.arrive_drop.expect_tx.shared::cta.b64 %rd2, [full], 16;\n", ""),
			want: Unknown, unknown: "mbarrier.arrive_drop is not modeled"},
		{name: "remote_arrive",
			src:  twoThreads("\tmbarrier.arrive.release.cluster.shared::cluster.b64 _, [full];\n", ""),
			want: Unknown, unknown: "remote mbarrier arrive"},
		// A bulk copy writes its shared destination, of the given
		// size when it is a constant.
		{name: "copy_shared_cta",
			src:  twoThreads("\tcp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [tile], [%rd5], 16, [full];\n", "\tld.shared.u32 %r3, [tile];\n"),
			want: Racy, race: [2]string{"cp.async.bulk", "ld.shared.u32 %r3, [tile]"}},
		{name: "copy_size_symbolic",
			src:  twoThreads("\tld.param.u32 %r3, [k_src];\n\tcp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [tile], [%rd5], %r3, [full];\n", "\tld.shared.u32 %r3, [tile+8];\n"),
			want: Unknown, unknown: "may overlap: 1*&tile + 8"},
		{name: "bulk_read_disjoint",
			src:  twoThreads("\tcp.async.bulk.global.shared::cta.bulk_group [%rd5], [tile], 8;\n", "\tst.shared.u32 [tile+8], 2;\n"),
			want: Vacuous},
		{name: "bulk_read_overlap",
			src:  twoThreads("\tcp.async.bulk.global.shared::cta.bulk_group [%rd5], [tile], 12;\n", "\tst.shared.u32 [tile+8], 2;\n"),
			want: Racy, race: [2]string{"cp.async.bulk", "st.shared.u32 [tile+8]"}},
		// Barrier operands must be constants.
		{name: "barrier_id_symbolic",
			src:  orderingHead + "\tld.param.u32 %r3, [k_src];\n\tbar.sync %r3;\n\tret;\n}\n",
			want: Unknown, unknown: "barrier id unknown"},
		{name: "barrier_count_symbolic",
			src:  orderingHead + "\tld.param.u32 %r3, [k_src];\n\tbar.sync 0, %r3;\n\tret;\n}\n",
			want: Unknown, unknown: "barrier thread count unknown"},
		{name: "barrier_part_of_group",
			src:  orderingHead + "\tsetp.ne.u32 %p1, %r1, 0;\n\t@%p1 bar.sync 0;\n\tret;\n}\n",
			want: Unknown, unknown: "barrier run by part of a group"},
		{name: "membar_acquire",
			src: strings.Replace(oneshot, "test_wait.parity.shared::cta.b64 %p3, [full], 0;\n",
				"test_wait.parity.relaxed.cta.shared::cta.b64 %p3, [full], 0;\n\t@%p3 membar.cta;\n", 1),
			want: Proved},
		{name: "membar_release",
			src: strings.Replace(orderingPublish, "\tmbarrier.arrive.shared::cta.b64 %rd0, [full];",
				"\tmembar.cta;\n\tmbarrier.arrive.relaxed.cta.shared::cta.b64 %rd0, [full];", 1),
			want: Proved},
		{name: "relaxed_arrive_no_fence",
			src: strings.Replace(orderingPublish, "\tmbarrier.arrive.shared::cta.b64 %rd0, [full];",
				"\tmbarrier.arrive.relaxed.cta.shared::cta.b64 %rd0, [full];", 1),
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},
		// fence.mbarrier_init orders only mbarrier inits for the
		// cluster: it is no release fence.
		{name: "relaxed_arrive_mbarrier_init_fence",
			src: strings.Replace(orderingPublish, "\tmbarrier.arrive.shared::cta.b64 %rd0, [full];",
				"\tfence.mbarrier_init.release.cluster;\n\tmbarrier.arrive.relaxed.cta.shared::cta.b64 %rd0, [full];", 1),
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},
		// A fence restricted to .shared::cluster orders nothing the
		// checker models; one restricted to .shared::cta does.
		{name: "relaxed_arrive_cluster_restricted_fence",
			src: strings.Replace(orderingPublish, "\tmbarrier.arrive.shared::cta.b64 %rd0, [full];",
				"\tfence.acq_rel.sync_restrict::shared::cluster.cluster;\n\tmbarrier.arrive.relaxed.cta.shared::cta.b64 %rd0, [full];", 1),
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},
		{name: "relaxed_wait_cluster_restricted_fence",
			src: strings.NewReplacer("mbarrier.try_wait.parity.shared::cta.b64", "mbarrier.try_wait.parity.relaxed.cta.shared::cta.b64",
				"\tld.shared.u32 %r2, [x];", "\tfence.acq_rel.sync_restrict::shared::cluster.cluster;\n\tld.shared.u32 %r2, [x];").Replace(orderingPublish),
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},
		{name: "relaxed_wait_cta_restricted_fence",
			src: strings.NewReplacer("mbarrier.try_wait.parity.shared::cta.b64", "mbarrier.try_wait.parity.relaxed.cta.shared::cta.b64",
				"\tld.shared.u32 %r2, [x];", "\tfence.acquire.sync_restrict::shared::cta.cluster;\n\tld.shared.u32 %r2, [x];").Replace(orderingPublish),
			want: Proved},
		// An arrive may count for several arrivals.
		{name: "arrive_count",
			src: strings.NewReplacer("[full], 1;", "[full], 2;",
				"mbarrier.arrive.shared::cta.b64 %rd0, [full];", "mbarrier.arrive.shared::cta.b64 %rd0, [full], 2;").Replace(orderingPublish),
			want: Proved},
		// A wait whose false result does not lead back to it is a
		// one-shot test: when it returns false, nothing orders the
		// load.
		{name: "oneshot_no_branch", src: oneShot("\tmbarrier.test_wait.parity.shared::cta.b64 %p3, [full], 0;\n"),
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},
		{name: "oneshot_other_predicate", src: oneShot("$L_wf:\n\tmbarrier.test_wait.parity.shared::cta.b64 %p3, [full], 0;\n\t@%p4 bra $L_wf;\n"),
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},
		{name: "oneshot_forward", src: oneShot("\tmbarrier.test_wait.parity.shared::cta.b64 %p3, [full], 0;\n\t@!%p3 bra $L_fw;\n$L_fw:\n"),
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},
		{name: "oneshot_overwritten", src: oneShot("$L_wf:\n\tmbarrier.test_wait.parity.shared::cta.b64 %p3, [full], 0;\n\tsetp.eq.u32 %p3, %r1, 32;\n\t@!%p3 bra $L_wf;\n"),
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},
		{name: "retry_loop", src: oneShot("$L_wf:\n\tmbarrier.test_wait.parity.shared::cta.b64 %p3, [full], 0;\n\t@!%p3 bra $L_wf;\n"),
			want: Proved},
		{name: "return_part_of_group",
			src:  orderingHead + "\tsetp.ne.u32 %p1, %r1, 0;\n\t@%p1 ret;\n\tst.shared.u32 [x], %r1;\n\tret;\n}\n",
			want: Unknown, unknown: "ret under a guard that does not hold for every thread"},
		// mbarrier operands the checker cannot pin down.
		{name: "init_count_symbolic",
			src:  strings.Replace(orderingPublish, "mbarrier.init.shared::cta.b64 [full], 1;", "ld.param.u32 %r6, [k_src];\n\tmbarrier.init.shared::cta.b64 [full], %r6;", 1),
			want: Unknown, unknown: "mbarrier.init: object or count unknown"},
		{name: "init_two_threads",
			src:  strings.Replace(orderingPublish, "\tsetp.ne.u32 %p1, %r1, 0;\n\t@%p1 bra $L_noinit;", "\tsetp.gt.u32 %p1, %r1, 1;\n\t@%p1 bra $L_noinit;", 1),
			want: Unknown, unknown: "not one thread"},
		{name: "wait_without_parity",
			src:  twoThreads("", "\tmbarrier.try_wait.shared::cta.b64 %p2, [full], %rd5;\n"),
			want: Unknown, unknown: "try_wait without .parity is not modeled"},
		{name: "wait_parity_symbolic",
			src:  twoThreads("", "\tld.param.u32 %r6, [k_src];\n$L_w:\n\tmbarrier.try_wait.parity.shared::cta.b64 %p2, [full], %r6;\n\t@!%p2 bra $L_w;\n"),
			want: Unknown, unknown: "wait parity unknown"},
		{name: "warp_sync_mask_symbolic",
			src:  orderingHead + "\tld.param.u32 %r6, [k_src];\n\tbar.warp.sync %r6;\n\tret;\n}\n",
			want: Unknown, unknown: "bar.warp.sync mask unknown"},
		// An atomic's address is its second operand.
		{name: "atomic_other_variable",
			src:  twoThreads("\tatom.shared.add.u32 %r2, [x], 1;\n", "\tst.shared.u32 [tile], 2;\n"),
			want: Vacuous},
		// st.bulk is not modeled.
		{name: "store_bulk",
			src:  twoThreads("\tst.bulk.weak.shared::cta [tile], 16, 0;\n", ""),
			want: Unknown, unknown: "st.bulk"},
		// A shared variable's address in a register is shared, for
		// any name length.
		{name: "register_short_name",
			src: strings.Replace(twoThreads("\tmov.u64 %rd2, s;\n\tst.u32 [%rd2], 1;\n", "\tld.shared.u32 %r3, [s];\n"),
				"\t.shared .align 4 .b32 x;\n", "\t.shared .align 4 .b32 x;\n\t.shared .align 4 .b32 s;\n", 1),
			want: Racy, race: [2]string{"st.u32 [%rd2]", "ld.shared.u32 %r3, [s]"}},
		{name: "register_long_name",
			src: strings.Replace(twoThreads("\tmov.u64 %rd2, buffer01;\n\tst.u32 [%rd2], 1;\n", "\tld.shared.u32 %r3, [buffer01];\n"),
				"\t.shared .align 4 .b32 x;\n", "\t.shared .align 4 .b32 x;\n\t.shared .align 4 .b32 buffer01;\n", 1),
			want: Racy, race: [2]string{"st.u32 [%rd2]", "ld.shared.u32 %r3, [buffer01]"}},
		// neg.f32 flips the sign bit: its result is no integer
		// negation.
		{name: "neg_float",
			src: twoThreads("\tst.shared.u32 [tile+8], 1;\n",
				"\tmov.u32 %r3, -8;\n\tneg.f32 %r3, %r3;\n\tcvt.u64.u32 %rd2, %r3;\n\tmov.u64 %rd3, tile;\n\tadd.u64 %rd2, %rd2, %rd3;\n\tst.shared.u32 [%rd2], 2;\n"),
			want: Unknown, unknown: "neg.f32(-8)"},
		{name: "div_float",
			src: twoThreads("\tst.shared.u32 [tile+8], 1;\n",
				"\tmov.u32 %r3, 16;\n\tmov.u32 %r4, 2;\n\tdiv.rn.f32 %r3, %r3, %r4;\n\tcvt.u64.u32 %rd2, %r3;\n\tmov.u64 %rd3, tile;\n\tadd.u64 %rd2, %rd2, %rd3;\n\tst.shared.u32 [%rd2], 2;\n"),
			want: Unknown, unknown: "div.rn.f32(+16, +2)"},
		{name: "neg_integer",
			src: twoThreads("\tst.shared.u32 [tile+8], 1;\n",
				"\tmov.u32 %r3, -8;\n\tneg.s32 %r3, %r3;\n\tcvt.u64.u32 %rd2, %r3;\n\tmov.u64 %rd3, tile;\n\tadd.u64 %rd2, %rd2, %rd3;\n\tst.shared.u32 [%rd2], 2;\n"),
			want: Racy, race: [2]string{"st.shared.u32 [tile+8]", "st.shared.u32 [%rd2], 2"}},
		// An access at an unknown address may overlap any other.
		{name: "unknown_address",
			src:  twoThreads("\tst.shared.u32 [x], 1;\n", unknownStore),
			want: Unknown, unknown: "may overlap: unknown address"},
		{name: "unknown_addresses",
			src:  twoThreads(unknownStore, unknownStore),
			want: Unknown, unknown: "may overlap: unknown address"},
		{name: "unknown_address_ordered",
			src: strings.Replace(twoThreads("\tst.shared.u32 [x], 1;\n", unknownStore),
				"\tsetp.ne.u32 %p1, %r1, 0;\n\t@%p1 bra $L_b;\n\tst.shared.u32 [x], 1;\n",
				"\tsetp.ne.u32 %p1, %r1, 0;\n\t@!%p1 st.shared.u32 [x], 1;\n\tbar.sync 0;\n\t@%p1 bra $L_b;\n", 1),
			want: Proved},
		// An access some threads may skip is unknown, not racy.
		{name: "maybe",
			src:  twoThreads("\tld.shared.u32 %r3, [tile];\n\tsetp.eq.u32 %p5, %r3, 0;\n\t@%p5 st.shared.u32 [x], 1;\n", "\tld.shared.u32 %r2, [x];\n"),
			want: Unknown, unknown: "may overlap: 1*&x"},
		{name: "maybe_ordered",
			src: strings.Replace(twoThreads("", "\tld.shared.u32 %r2, [x];\n"),
				"\tsetp.ne.u32 %p1, %r1, 0;\n",
				"\tsetp.ne.u32 %p1, %r1, 0;\n\tld.shared.u32 %r3, [tile];\n\tsetp.eq.u32 %p5, %r3, 0;\n\t@%p1 bra $L_m;\n\t@%p5 st.shared.u32 [x], 1;\n$L_m:\n\tbar.sync 0;\n", 1),
			want: Proved},
		// bar.warp.sync orders the lanes of a warp.
		{name: "warp_sync",
			src: strings.Replace(twoThreads("", ""), "\tsetp.ne.u32 %p1, %r1, 0;\n",
				"\tsetp.ne.u32 %p6, %r1, 0;\n\t@!%p6 st.shared.u32 [x], 1;\n\tbar.warp.sync -1;\n\tsetp.ne.u32 %p7, %r1, 1;\n\t@!%p7 ld.shared.u32 %r5, [x];\n\tsetp.ne.u32 %p1, %r1, 0;\n", 1),
			want: Proved},
		// A named barrier for 64 of 96 threads completes when the 64
		// arrive.
		{name: "named_barrier", src: namedBarrier, want: Proved},
		{name: "named_barrier_no_wait", src: strings.Replace(namedBarrier, "\tbar.sync 1, 64;\n\tsetp", "\tsetp", 1),
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},
		// wait_group 1 waits for all but the most recent group: the
		// second copy may still read tile.
		{name: "wait_group_1",
			src:  twoThreads(waitGroup("cp.async.bulk.wait_group 1;"), ""),
			want: Racy, race: [2]string{"[%rd5+16], [tile]", "st.shared.u32 [tile], 2"}},
		{name: "wait_group_0",
			src:  twoThreads(waitGroup("cp.async.bulk.wait_group 0;"), ""),
			want: Proved},
		{name: "wait_group_read_1",
			src:  twoThreads(waitGroup("cp.async.bulk.wait_group.read 1;\n\tfence.proxy.async.shared::cta;"), ""),
			want: Racy, race: [2]string{"[%rd5+16], [tile]", "st.shared.u32 [tile], 2"}},
		// wait_group 1 completes the first copy; the second copy's
		// read completes only at wait_group.read 0, which needs a
		// fence before the overwrite (rule 5).
		{name: "wait_group_1_then_read_0",
			src:  twoThreads(waitGroup("cp.async.bulk.wait_group 1;\n\tcp.async.bulk.wait_group.read 0;"), ""),
			want: Racy, race: [2]string{"[%rd5+16], [tile]", "st.shared.u32 [tile], 2"}},
		{name: "wait_group_1_then_read_0_fence",
			src:  twoThreads(waitGroup("cp.async.bulk.wait_group 1;\n\tcp.async.bulk.wait_group.read 0;\n\tfence.proxy.async.shared::cta;"), ""),
			want: Proved},
		{name: "wait_group_read_0",
			src:  twoThreads(waitGroup("cp.async.bulk.wait_group.read 0;\n\tfence.proxy.async.shared::cta;"), ""),
			want: Proved},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			opt := Options{Solver: solver(t)}
			if tt.want != Vacuous {
				checkOrdering(t, tt.src, opt, tt.want, tt.race)
			}
			rs, err := Check([]byte(tt.src), opt)
			if err != nil {
				t.Fatal(err)
			}
			r := rs[0]
			if r.Verdict != tt.want {
				t.Fatalf("verdict %v, want %v", r.Verdict, tt.want)
			}
			if tt.unknown != "" && !slices.ContainsFunc(r.Unknown, func(n Note) bool { return strings.Contains(n.Reason, tt.unknown) }) {
				t.Errorf("no unknown note %q in %v", tt.unknown, r.Unknown)
			}
		})
	}
}

// namedBarrier: of 96 threads, the first 64 meet at barrier 1;
// thread 0 stores x before it and thread 32 loads x after it.
var namedBarrier = strings.Replace(orderingHead, ".reqntid 64", ".reqntid 96", 1) + `
	setp.ge.u32 %p6, %r1, 64;
	@%p6 bra $L_done;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra $L_skip;
	st.shared.u32 [x], 1;
$L_skip:
	bar.sync 1, 64;
	setp.ne.u32 %p4, %r1, 32;
	@%p4 bra $L_done;
	ld.shared.u32 %r2, [x];
$L_done:
	ret;
}
`

// waitGroup: two bulk copies of tile in two groups, then wait, then an
// overwrite of tile.
func waitGroup(wait string) string {
	return `	st.shared.u32 [tile], 1;
	fence.proxy.async.shared::cta;
	cp.async.bulk.global.shared::cta.bulk_group [%rd5], [tile], 16;
	cp.async.bulk.commit_group;
	cp.async.bulk.global.shared::cta.bulk_group [%rd5+16], [tile], 16;
	cp.async.bulk.commit_group;
	` + wait + `
	st.shared.u32 [tile], 2;
`
}

// warpSync: lanes 0 to last run bar.warp.sync with mask; lane 0 stores
// x before it and lane 1, if it runs, loads x after it.
func warpSync(mask, last string) string {
	return strings.Replace(twoThreads("", ""), "\tsetp.ne.u32 %p1, %r1, 0;\n", `	setp.gt.u32 %p6, %r1, `+last+`;
	@%p6 bra $L_skip;
	setp.ne.u32 %p7, %r1, 0;
	@!%p7 st.shared.u32 [x], 1;
	bar.warp.sync `+mask+`;
	setp.ne.u32 %p7, %r1, 1;
	@!%p7 ld.shared.u32 %r5, [x];
$L_skip:
	setp.ne.u32 %p1, %r1, 0;
`, 1)
}

// loopProducer: thread 0 stores x and arrives on full eight times;
// thread 32 runs WAIT.
const loopProducer = orderingHead + `
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra $L_noinit;
	mbarrier.init.shared::cta.b64 [full], 1;
$L_noinit:
	bar.sync 0;
	@%p1 bra $L_reader;
	mov.u32 %r7, 0;
$L_loop:
	st.shared.u32 [x], %r7;
	mbarrier.arrive.shared::cta.b64 %rd0, [full];
	add.u32 %r7, %r7, 1;
	setp.lt.u32 %p2, %r7, 8;
	@%p2 bra $L_loop;
	bra.uni $L_done;
$L_reader:
	setp.ne.u32 %p4, %r1, 32;
	@%p4 bra $L_done;
WAIT
$L_done:
	ret;
}
`

// TestCheckBarrierDeadlock checks barriers and waits that never
// complete. When every thread finishes its path in the unit, they are
// deadlock faults; when the unit truncates a thread, a later iteration
// may complete them, and they are not.
func TestCheckBarrierDeadlock(t *testing.T) {
	// Thread 32 waits for phases 0 and 1, then for phase 2.
	const waits = "$L_wf0:\n\tmbarrier.try_wait.parity.shared::cta.b64 %p5, [full], 0;\n\t@!%p5 bra $L_wf0;\n" +
		"$L_wf1:\n\tmbarrier.try_wait.parity.shared::cta.b64 %p5, [full], 1;\n\t@!%p5 bra $L_wf1;\n"
	const waitP2 = waits + "$L_wf:\n\tmbarrier.try_wait.parity.shared::cta.b64 %p3, [full], 0;\n\t@!%p3 bra $L_wf;\n\tld.shared.u32 %r2, [x];"
	const oneshotP2 = waits + "\tmbarrier.test_wait.parity.shared::cta.b64 %p3, [full], 0;\n\t@%p3 ld.shared.u32 %r2, [x];"
	tests := []struct {
		name    string
		src     string
		unroll  int
		want    Verdict
		fault   string // a substring of some fault
		unknown string // a substring of some note
	}{
		{name: "warp_sync", src: warpSync("0x3", "1"), want: Proved},
		// A lane of the mask that exits, or that the CTA does not
		// have, does not hold the others.
		{name: "warp_sync_lane_exits", src: warpSync("0x3", "0"), want: Vacuous},
		{name: "warp_sync_partial_warp", src: strings.Replace(warpSync("-1", "1"), ".reqntid 64", ".reqntid 48", 1), want: Proved},
		// Lanes that wait on one another with different masks
		// (PTX 9.7.15.2).
		{name: "warp_sync_masks_differ", src: strings.Replace(warpSync("0x3", "1"), "\tbar.warp.sync 0x3;\n",
			"\t@!%p7 bar.warp.sync 0x3;\n\t@%p7 bar.warp.sync 0x7;\n", 1), want: Racy, fault: "different masks 0x3, 0x7"},
		// Of 96 threads, barrier 1 expects 64; only warp 0 arrives.
		{name: "named_barrier_short", src: strings.Replace(namedBarrier, "setp.ge.u32 %p6, %r1, 64;", "setp.ge.u32 %p6, %r1, 32;", 1),
			want: Racy, fault: "deadlock: barrier 1"},
		// Threads 0 and 32 arrive for warps 0 and 1. Counted per
		// thread, 2 of 64 arrive; PTX executes the barrier per warp
		// (9.7.15.1), so 2 warps are 64 threads and the instance
		// completes: thread 0's store happens before thread 32's load.
		{name: "named_barrier_two_lanes", src: strings.Replace(namedBarrier, "setp.ge.u32 %p6, %r1, 64;", "setp.ne.u32 %p6, %r1, 0;\n\tsetp.ne.u32 %p7, %r1, 32;\n\tand.pred %p6, %p6, %p7;", 1),
			want: Proved},
		// Warp 0 meets barrier 1 then 2, warp 1 barrier 2 then 1:
		// each waits for the other, a cycle, which is unknown. (A unit
		// with no live event is an empty order, not a cycle:
		// barrier_implicit_48 and the vacuous cases.)
		{name: "barrier_cycle", src: orderingHead + `
	setp.ge.u32 %p1, %r1, 32;
	@%p1 bra $L_w1;
	bar.sync 1;
	bar.sync 2;
	bra.uni $L_done;
$L_w1:
	bar.sync 2;
	bar.sync 1;
$L_done:
	ret;
}
`, want: Unknown, unknown: "synchronization cycle"},
		// The thread count must be a multiple of the warp size
		// (PTX 9.7.15.1).
		{name: "named_barrier_count_48", src: strings.Replace(namedBarrier, "bar.sync 1, 64;", "bar.sync 1, 48;", 1),
			want: Racy, fault: "barrier 1 thread count 48 is not a multiple of 32"},
		{name: "barrier_count_full_48", src: strings.Replace(strings.Replace(orderingPublish, ".reqntid 64", ".reqntid 48", 1), "bar.sync 0;", "bar.sync 0, 48;", 1),
			want: Racy, fault: "barrier 0 thread count 48 is not a multiple of 32"},
		{name: "barrier_implicit_48", src: strings.Replace(orderingPublish, ".reqntid 64", ".reqntid 48", 1), want: Proved},
		// Thread 0 arrives eight times, so phase 2 completes. With
		// unroll 1 the unit truncates thread 0 after two arrivals:
		// phase 2 does not complete in the unit, which is no
		// deadlock.
		{name: "loop_wait", src: strings.Replace(loopProducer, "WAIT", waitP2, 1), unroll: 3, want: Racy},
		{name: "loop_wait_truncated", src: strings.Replace(loopProducer, "WAIT", waitP2, 1), unroll: 1,
			want: Unknown, unknown: "unroll bound reached"},
		{name: "loop_oneshot_truncated", src: strings.Replace(loopProducer, "WAIT", oneshotP2, 1), unroll: 1,
			want: Unknown, unknown: "one-shot wait assumed true observes a phase the unit does not complete"},
		// Found by independent review: a thread stopped at the
		// unroll bound before a reachable access hides it, so the
		// unit is unknown; a race before the bound stands. The
		// loops synchronize, through a barrier induction does not
		// cover, so they are not skipped.
		{name: "loop_bound_store_after", src: boundLoop(arrive, "\tst.shared.u32 [x], 1;\n"), unroll: 1,
			want: Unknown, unknown: "unroll bound reached"},
		{name: "loop_bound_store_after_unroll3", src: boundLoop(arrive, "\tst.shared.u32 [x], 1;\n"), unroll: 3, want: Racy},
		{name: "loop_bound_store_in_body", src: boundLoop("\tst.shared.u32 [x], %r2;\n", ""), unroll: 1, want: Racy},
		{name: "loop_bound_global_after", src: boundLoop(arrive, "\tst.global.u32 [%rd5], 1;\n"), unroll: 1,
			want: Unknown, unknown: "unroll bound reached"},
		{name: "loop_bound_barrier_after", src: boundLoop(arrive, "\tbar.sync 0;\n"), unroll: 1,
			want: Unknown, unknown: "unroll bound reached"},
		// A loop that neither touches shared memory nor synchronizes
		// is skipped at the bound, so what follows it is explored.
		{name: "loop_skipped_store_after", src: boundLoop("", "\tst.shared.u32 [x], 1;\n"), unroll: 1, want: Racy},
		{name: "loop_skipped_global_after", src: boundLoop("", "\tst.global.u32 [%rd5], 1;\n"), unroll: 1, want: Vacuous},
		{name: "loop_skipped_barrier_after", src: boundLoop("", "\tbar.sync 0;\n"), unroll: 1, want: Vacuous},
		// The review's bar.red case: the result is not written exactly,
		// so the guarded store is unknown, never vacuous.
		{name: "bar_red_result", src: orderingHead + "\tmov.u32 %r2, 0;\n\tsetp.lt.u32 %p2, %r1, 64;\n\tbar.red.popc.u32 %r2, 0, %p2;\n\tsetp.eq.u32 %p5, %r2, 64;\n\t@%p5 st.shared.u32 [x], 2;\n\tret;\n}\n",
			want: Unknown},
		{name: "loop_bound_registers_after", src: boundLoop("", "\tadd.u32 %r3, %r2, 1;\n"), unroll: 1, want: Vacuous},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rs, err := Check([]byte(tt.src), Options{Solver: solver(t), Unroll: tt.unroll})
			if err != nil {
				t.Fatal(err)
			}
			r := rs[0]
			if r.Verdict != tt.want {
				t.Fatalf("verdict %v, want %v; races %+v; faults %v; unknown %v", r.Verdict, tt.want, r.Races, r.Faults, r.Unknown)
			}
			if tt.fault == "" && len(r.Faults) > 0 {
				t.Errorf("faults %v, want none", r.Faults)
			}
			if tt.fault != "" && !slices.ContainsFunc(r.Faults, func(n Note) bool { return strings.Contains(n.Reason, tt.fault) }) {
				t.Errorf("no fault %q in %v", tt.fault, r.Faults)
			}
			if tt.unknown != "" && !slices.ContainsFunc(r.Unknown, func(n Note) bool { return strings.Contains(n.Reason, tt.unknown) }) {
				t.Errorf("no unknown note %q in %v", tt.unknown, r.Unknown)
			}
		})
	}
}

// arrive is a loop body that synchronizes through a barrier arrival,
// which barrier induction does not cover.
const arrive = "\tbar.arrive 1, 64;\n"

// boundLoop returns a unit in which every thread runs a three-iteration
// loop with body in it, then after.
func boundLoop(body, after string) string {
	return orderingHead + "\tmov.u32 %r2, 0;\n$L_loop:\n" + body + "\tadd.u32 %r2, %r2, 1;\n\tsetp.lt.u32 %p2, %r2, 3;\n\t@%p2 bra $L_loop;\n" + after + "\tret;\n}\n"
}

// oneShot returns orderingPublish with the reader's wait loop replaced
// by wait.
func oneShot(wait string) string {
	const loop = "$L_wf:\n\tmbarrier.try_wait.parity.shared::cta.b64 %p3, [full], 0;\n\t@!%p3 bra $L_wf;\n"
	if !strings.Contains(orderingPublish, loop) {
		panic("oneShot: no wait loop")
	}
	return strings.Replace(orderingPublish, loop, wait, 1)
}
