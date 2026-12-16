// The kernels in this file transcribe litmus tests from Lachesis
// (https://github.com/builtin-pb/lachesis, commit bff6b9f7), Copyright
// 2026 the Lachesis authors, licensed under the Apache License, Version
// 2.0. Each kernel names the litmus file it comes from. They were
// changed from the litmus format to PTX entry kernels: each listed
// thread becomes a branch on %tid.x, unlisted threads exit at once, and
// global declarations become pointer parameters.

package ptxdrf

import (
	"fmt"
	"strings"
	"testing"
)

// litmusKernel returns an entry kernel of n threads with the given
// shared declarations and body. The parameters k_src and k_dst are
// loaded into %rd1 and %rd2, and %r30 holds %tid.x.
func litmusKernel(n int, decls, body string) string {
	return fmt.Sprintf(`
.version 8.6
.target sm_90a
.address_size 64
.visible .entry k(
	.param .u64 k_src,
	.param .u64 k_dst
)
.reqntid %d, 1, 1
{
	.reg .pred %%p<16>;
	.reg .b32 %%r<32>;
	.reg .b64 %%rd<16>;
%s
	ld.param.u64 %%rd1, [k_src];
	ld.param.u64 %%rd2, [k_dst];
	mov.u32 %%r30, %%tid.x;
%s
}
`, n, decls, body)
}

// roles dispatches each listed thread to its label; the rest exit.
func roles(tids ...int) string {
	var b strings.Builder
	for i, t := range tids {
		fmt.Fprintf(&b, "\tsetp.eq.u32 %%p%d, %%r30, %d;\n\t@%%p%d bra $T%d;\n", 10+i, t, 10+i, t)
	}
	b.WriteString("\tret;\n")
	return b.String()
}

// Each race-bad litmus test that is one CTA, touches shared memory and
// uses only instructions ptxdrf models (the study's strict filter), with
// its clean twin as a control. A bad test passes when ptxdrf reports a
// race, or another verdict when the test is a known gap (gap says why).
// The one bad test expected to be proved is not a data race: the filter
// misclassified it.
var litmusTests = []struct {
	name   string
	file   string // Lachesis litmus file, under litmus/
	expect string // the file's expect and program lines
	src    string
	want   Verdict
	race   [2]string // substrings of the racing lines; "" matches any
	gap    string    // why ptxdrf cannot report the race
}{
	{
		name:   "bulk_store_reads_initialized_mbarrier",
		file:   "async/bulk-store-reads-initialized-mbarrier-invalid.litmus",
		expect: "expect bad",
		src: litmusKernel(1, `	.shared .align 16 .b64 bar[2];`, `
	mbarrier.init.shared::cta.b64 [bar], 1;
	mov.u64 %rd0, 0;
	st.shared.u64 [bar+8], %rd0;
	fence.proxy.async.shared::cta;
	cp.async.bulk.global.shared::cta.bulk_group [%rd2], [bar], 16;
	cp.async.bulk.commit_group;
	cp.async.bulk.wait_group 0;
	ret;`),
		want: Proved,
		gap: "not a race: the bulk copy reads an initialized mbarrier object, which PTX makes undefined; " +
			"ptxdrf does not treat mbarrier operations as memory accesses, so it has no conflicting pair",
	},
	{
		name:   "exit_issuer_pending_bulk_store",
		file:   "async/exit-issuer-pending-bulk-store-read-before-sibling-overwrite.litmus",
		expect: "expect unseen, program bad",
		src: litmusKernel(64, `	.shared .align 16 .b8 stage[16];`, roles(0, 32)+`
$T0:
	mov.u32 %r0, 1;
	st.shared.v4.u32 [stage], {%r0, %r0, %r0, %r0};
	fence.proxy.async.shared::cta;
	cp.async.bulk.global.shared::cta.bulk_group [%rd1], [stage], 16;
	cp.async.bulk.global.shared::cta.bulk_group [%rd2], [stage], 16;
	cp.async.bulk.commit_group;
	exit;
$T32:
	barrier.sync 0;
	mov.u32 %r1, 2;
	st.shared.v4.u32 [stage], {%r1, %r1, %r1, %r1};
	ret;`),
		want: Racy,
		race: [2]string{"bulk_group [%rd2]", "{%r1, %r1, %r1, %r1}"},
	},
	{
		// Our control: the issuer waits for the reads, fences the
		// proxies (rule 5: wait_group.read alone does not) and joins the
		// barrier before the sibling overwrites the stage.
		name:   "exit_issuer_pending_bulk_store_control",
		file:   "async/exit-issuer-pending-bulk-store-read-before-sibling-overwrite.litmus (control)",
		expect: "control, not a Lachesis file",
		src: litmusKernel(64, `	.shared .align 16 .b8 stage[16];`, roles(0, 32)+`
$T0:
	mov.u32 %r0, 1;
	st.shared.v4.u32 [stage], {%r0, %r0, %r0, %r0};
	fence.proxy.async.shared::cta;
	cp.async.bulk.global.shared::cta.bulk_group [%rd1], [stage], 16;
	cp.async.bulk.global.shared::cta.bulk_group [%rd2], [stage], 16;
	cp.async.bulk.commit_group;
	cp.async.bulk.wait_group.read 0;
	fence.proxy.async.shared::cta;
	barrier.sync 0;
	exit;
$T32:
	barrier.sync 0;
	mov.u32 %r1, 2;
	st.shared.v4.u32 [stage], {%r1, %r1, %r1, %r1};
	ret;`),
		want: Proved,
	},
	{
		name:   "fill_other_warp_read_before_wait",
		file:   "async/fill-other-warp-read-before-wait-races.litmus",
		expect: "expect bad",
		src:    litmusFill(false),
		want:   Racy,
		race:   [2]string{"cp.async.bulk", "ld.shared.u32 %r1, [tile]"},
	},
	{
		name:   "fill_other_warp_default_wait_loop",
		file:   "async/fill-other-warp-default-wait-loop-reads-fill.litmus",
		expect: "expect forbidden, program clean",
		src:    litmusFill(true),
		want:   Proved,
	},
	{
		name:   "tensor_store_own_shared_write_no_proxy_fence",
		file:   "async/tensor-store-own-shared-write-no-proxy-fence-races.litmus",
		expect: "expect bad",
		src:    litmusTensorStore(""),
		want:   Racy,
		race:   [2]string{"st.shared.v4.u32 [stage]", "cp.async.bulk.tensor.1d.global"},
	},
	{
		// Our control: the proxy fence the bad test lacks.
		name:   "tensor_store_own_shared_write_proxy_fence",
		file:   "async/tensor-store-own-shared-write-no-proxy-fence-races.litmus (control)",
		expect: "control, not a Lachesis file",
		src:    litmusTensorStore("\tfence.proxy.async.shared::cta;\n"),
		want:   Proved,
	},
	{
		name:   "proxy_fence_global_misses_st_shared",
		file:   "proxies/proxy-fence-global-misses-st-shared-to-bulk-store-races-bad.litmus",
		expect: "expect bad",
		src: litmusKernel(1, `	.shared .align 16 .u32 stage[4];`, `
	mov.u32 %r2, 0;
	st.shared.v4.u32 [stage], {%r2, %r2, %r2, %r2};
	fence.proxy.async.shared::cta;
	st.shared.u32 [stage], 1;
	fence.proxy.async.global;
	cp.async.bulk.global.shared::cta.bulk_group [%rd2], [stage], 16;
	cp.async.bulk.commit_group;
	cp.async.bulk.wait_group 0;
	ld.global.u32 %r0, [%rd2];
	ret;`),
		want: Racy,
		race: [2]string{"st.shared.u32 [stage], 1;", "cp.async.bulk.global.shared::cta"},
	},
	{
		// Our control: the shared-memory fence the bad test lacks.
		name:   "proxy_fence_shared_covers_st_shared",
		file:   "proxies/proxy-fence-global-misses-st-shared-to-bulk-store-races-bad.litmus (control)",
		expect: "control, not a Lachesis file",
		src: litmusKernel(1, `	.shared .align 16 .u32 stage[4];`, `
	mov.u32 %r2, 0;
	st.shared.v4.u32 [stage], {%r2, %r2, %r2, %r2};
	fence.proxy.async.shared::cta;
	st.shared.u32 [stage], 1;
	fence.proxy.async.shared::cta;
	cp.async.bulk.global.shared::cta.bulk_group [%rd2], [stage], 16;
	cp.async.bulk.commit_group;
	cp.async.bulk.wait_group 0;
	ld.global.u32 %r0, [%rd2];
	ret;`),
		want: Proved,
	},
	{
		name:   "ring_issuer_proxy_fence_after_bar_sync",
		file:   "proxies/ring-issuer-proxy-fence-after-bar-sync-holds-other-warp-reads.litmus",
		expect: "expect forbidden, program clean",
		src:    litmusIssuerFence("\tbarrier.sync 1, 64;\n\tfence.proxy.async.shared::cta;\n", "\tbarrier.sync 1, 64;\n"),
		want:   Proved,
	},
	{
		// Our negative: the issuer fences before the barrier that
		// orders the read, so no fence is on the path from the read.
		name:   "ring_issuer_proxy_fence_before_bar_sync",
		file:   "proxies/ring-issuer-proxy-fence-after-bar-sync-holds-other-warp-reads.litmus (negative)",
		expect: "negative, not a Lachesis file",
		src:    litmusIssuerFence("\tfence.proxy.async.shared::cta;\n\tbarrier.sync 1, 64;\n", "\tbarrier.sync 1, 64;\n"),
		want:   Racy,
		race:   [2]string{"ld.shared.u32 %r1, [tile];", "cp.async.bulk.shared::cluster"},
	},
	{
		// Our control: the reader's own fence after its read.
		name:   "ring_reader_proxy_fence_after_read",
		file:   "proxies/ring-issuer-proxy-fence-after-bar-sync-holds-other-warp-reads.litmus (control)",
		expect: "control, not a Lachesis file",
		src:    litmusIssuerFence("\tbarrier.sync 1, 64;\n", "\tfence.proxy.async.shared::cta;\n\tbarrier.sync 1, 64;\n"),
		want:   Proved,
	},
	{
		// Our negative: the reader's warp fences, but before its read.
		name:   "ring_reader_proxy_fence_before_read",
		file:   "proxies/ring-issuer-proxy-fence-after-bar-sync-holds-other-warp-reads.litmus (negative)",
		expect: "negative, not a Lachesis file",
		src: strings.Replace(litmusIssuerFence("\tbarrier.sync 1, 64;\n", "\tbarrier.sync 1, 64;\n"),
			"\tld.shared.u32 %r1, [tile];", "\tfence.proxy.async.shared::cta;\n\tld.shared.u32 %r1, [tile];", 1),
		want: Racy,
		race: [2]string{"ld.shared.u32 %r1, [tile];", "cp.async.bulk.shared::cluster"},
	},
	{
		name:   "warp_restore_lane0_bulk_store_no_proxy_fence",
		file:   "async/warp-restore-then-lane-0-bulk-store-no-proxy-fence.litmus",
		expect: "expect bad",
		src:    litmusWarpRestore(""),
		want:   Racy,
		race:   [2]string{"st.shared.u32 [%r4], %r5;", "bulk_group [%rd2], [buf]"},
	},
	{
		name:   "warp_restore_lane0_bulk_store_each_lane_proxy_fence",
		file:   "async/warp-restore-then-lane-0-bulk-store-each-lane-proxy-fence.litmus",
		expect: "expect unseen, program clean",
		src:    litmusWarpRestore("\tfence.proxy.async.shared::cta;\n"),
		want:   Proved,
	},
	{
		name:   "bar_sync_copy_after_barrier_read_by_other_warp",
		file:   "collectives/bar-sync-0-copy-after-barrier-read-by-other-warp-races.litmus",
		expect: "expect bad",
		src:    litmusScanCopy(""),
		want:   Racy,
		race:   [2]string{"@%p0 st.shared.u32 [prefix], %r1;", "@%p1 ld.shared.u32 %r2, [prefix];"},
	},
	{
		name:   "bar_sync_copy_after_barrier_second_barrier",
		file:   "collectives/bar-sync-0-copy-after-barrier-second-barrier-publishes.litmus",
		expect: "expect forbidden, program clean",
		src:    litmusScanCopy("\tbar.sync 0;\n"),
		want:   Proved,
	},
	{
		name:   "bar_sync_two_iterations_without_second_head_barrier",
		file:   "collectives/bar-sync-0-two-iterations-unrolled-without-second-head-barrier-races.litmus",
		expect: "expect bad",
		src:    litmusTwoIterations(""),
		want:   Racy,
		race:   [2]string{"@%p1 ld.shared.u32 %r1, [d];", "@%p0 st.shared.u32 [d], 2;"},
	},
	{
		name:   "bar_sync_two_iterations_second_read",
		file:   "collectives/bar-sync-0-two-iterations-unrolled-second-read-not-first-value.litmus",
		expect: "expect forbidden, program clean",
		src:    litmusTwoIterations("\tbar.sync 0;\n"),
		want:   Proved,
	},
	{
		name:   "bar_sync_two_phases_then_race_before_hang",
		file:   "collectives/bar-sync-two-phases-then-race-before-hang-bad.litmus",
		expect: "expect bad",
		src:    litmusTwoPhases(""),
		want:   Racy,
		race:   [2]string{"st.shared.u32 [x], 1;", "ld.shared.u32 %r1, [x];"},
	},
	{
		// Our control: a third bar.sync 0 between the store and the
		// load.
		name:   "bar_sync_two_phases_then_ordered_before_hang",
		file:   "collectives/bar-sync-two-phases-then-race-before-hang-bad.litmus (control)",
		expect: "control, not a Lachesis file",
		src:    litmusTwoPhases("\tbar.sync 0;\n"),
		want:   Proved,
	},
	{
		name:   "bar_warp_sync_read_before_barrier",
		file:   "collectives/bar-warp-sync-read-before-barrier-other-lane-store-races.litmus",
		expect: "expect bad",
		src: litmusKernel(2, `	.shared .align 4 .u32 w[2];`, roles(0, 1)+`
$T0:
	st.shared.u32 [w], 0;
	bar.warp.sync 0x3;
	st.shared.u32 [w], 1;
	bar.warp.sync 0x3;
	ld.shared.u32 %r1, [w+4];
	ret;
$T1:
	st.shared.u32 [w+4], 0;
	bar.warp.sync 0x3;
	st.shared.u32 [w+4], 1;
	ld.shared.u32 %r2, [w];
	bar.warp.sync 0x3;
	ret;`),
		want: Racy,
		race: [2]string{"st.shared.u32 [w], 1;", "ld.shared.u32 %r2, [w];"},
	},
	{
		name:   "bar_warp_sync_other_lane_store_seen",
		file:   "collectives/bar-warp-sync-other-lane-store-seen.litmus",
		expect: "expect forbidden, program clean",
		src: litmusKernel(2, `	.shared .align 4 .u32 w[2];`, roles(0, 1)+`
$T0:
	st.shared.u32 [w], 0;
	st.shared.u32 [w], 1;
	bar.warp.sync 0x3;
	ld.shared.u32 %r1, [w+4];
	ret;
$T1:
	st.shared.u32 [w+4], 0;
	st.shared.u32 [w+4], 1;
	bar.warp.sync 0x3;
	ld.shared.u32 %r2, [w];
	ret;`),
		want: Proved,
	},
	{
		name:   "no_barrier_neighbour_store",
		file:   "collectives/no-barrier-neighbour-store-stale.litmus",
		expect: "expect allowed, program bad",
		src:    litmusNeighbour(""),
		want:   Racy,
		race:   [2]string{"st.shared.u32 [w+4], 1;", "ld.shared.u32 %r1, [w+4];"},
	},
	{
		// Our control: a bar.warp.sync between each lane's second store
		// and its load.
		name:   "no_barrier_neighbour_store_control",
		file:   "collectives/no-barrier-neighbour-store-stale.litmus (control)",
		expect: "control, not a Lachesis file",
		src:    litmusNeighbour("\tbar.warp.sync 0x3;\n"),
		want:   Proved,
	},
	{
		name:   "ring_empty_count_misses_one_consumer",
		file:   "mbarrier/ring-empty-count-misses-one-consumer-warp-refill-overtakes-read.litmus",
		expect: "expect bad",
		src:    litmusResponseRing(1),
		want:   Racy,
		race:   [2]string{"st.shared.v4.u32 [resp], {%r2, %r0, %r0, %r0};", ""},
	},
	{
		name:   "ring_empty_count_every_consumer",
		file:   "mbarrier/ring-empty-count-misses-one-consumer-warp-refill-overtakes-read-twin-count-every-consumer.litmus",
		expect: "expect forbidden, program clean",
		src:    litmusResponseRing(2),
		want:   Proved,
	},
	{
		name:   "mbarrier_inval_after_oneshot_test_wait",
		file:   "open-faults/mbarrier-inval-after-oneshot-test-wait-races.litmus",
		expect: "expect bad",
		src: litmusKernel(64, `	.shared .align 8 .b64 mb;`, roles(0, 32)+`
$T0:
	mbarrier.init.shared::cta.b64 [mb], 1;
	bar.sync 0;
	mbarrier.test_wait.parity.shared::cta.b64 %p0, [mb], 0;
	@%p0 mbarrier.inval.shared::cta.b64 [mb];
	ret;
$T32:
	bar.sync 0;
	mbarrier.arrive.shared::cta.b64 _, [mb];
	ret;`),
		want: Proved,
		gap: "disputed: the litmus follows the project rule that a one-shot test_wait orders nothing; " +
			"PTX 9.7.15.16.19 makes an acquire test_wait that returns true an acquire pattern, so the " +
			"arrive happens before the guarded inval, as Lachesis's own D-Q1 also certifies; ptxdrf follows PTX",
	},
	{
		name:   "mbarrier_inval_after_oneshot_relaxed_test_wait",
		file:   "open-faults/mbarrier-inval-after-oneshot-test-wait-races.litmus",
		expect: "expect bad",
		src: litmusKernel(64, `	.shared .align 8 .b64 mb;`, roles(0, 32)+`
$T0:
	mbarrier.init.shared::cta.b64 [mb], 1;
	bar.sync 0;
	mbarrier.test_wait.parity.relaxed.cta.shared::cta.b64 %p0, [mb], 0;
	@%p0 mbarrier.inval.shared::cta.b64 [mb];
	ret;
$T32:
	bar.sync 0;
	mbarrier.arrive.shared::cta.b64 _, [mb];
	ret;`),
		want: Racy,
		race: [2]string{"mbarrier.arrive.shared::cta.b64 _, [mb];", "@%p0 mbarrier.inval.shared::cta.b64 [mb];"},
		gap:  "variant: a relaxed test_wait acquires nothing, so the inval races with the arrive under PTX too",
	},
	{
		name:   "ring_reader_unfenced_arrive_refill",
		file:   "proxies/ring-reader-unfenced-arrive-refill-read.litmus",
		expect: "expect allowed, program bad",
		src:    litmusReaderRing(""),
		want:   Racy,
		race:   [2]string{"ld.shared.u32 %r1, [tile];", "cp.async.bulk.shared::cta"},
	},
	{
		name:   "ring_reader_proxy_fence_arrive_refill",
		file:   "proxies/ring-reader-proxy-fence-arrive-refill-not-read.litmus",
		expect: "expect forbidden, program clean",
		src:    litmusReaderRing("\tfence.proxy.async.shared::cta;\n"),
		want:   Proved,
	},
	{
		name:   "try_wait_braced_selp_no_retry_loop",
		file:   "queries/try-wait-braced-selp-setp-no-retry-loop-bulk-read-bad.litmus",
		expect: "expect bad",
		src:    litmusBracedWait("DONE"),
		want:   Proved,
		gap: "disputed: the litmus follows the project rule that a query outside a retry loop orders nothing; " +
			"the bulk read runs only when the acquire try_wait returned true, which PTX 9.7.15.16.19 makes an " +
			"acquire pattern, so ptxdrf proves it",
	},
	{
		name:   "try_wait_braced_selp_retry_loop",
		file:   "queries/try-wait-braced-selp-setp-retry-loop-bulk-read-clean.litmus",
		expect: "expect allowed, program clean",
		src:    litmusBracedWait("L_WAIT"),
		want:   Proved,
	},
}

func litmusFill(waitFirst bool) string {
	read := "\tld.shared.u32 %r1, [tile];\n"
	before, after := read, ""
	if waitFirst {
		before, after = "", read
	}
	return litmusKernel(64, `	.shared .align 8 .b64 full;
	.shared .align 16 .b8 tile[16];`, roles(0, 32)+`
$T0:
	mov.u32 %r0, 3;
	st.shared.v4.u32 [tile], {%r0, %r0, %r0, %r0};
	fence.proxy.async.shared::cta;
	mbarrier.init.shared::cta.b64 [full], 1;
	barrier.sync 0;
	mbarrier.arrive.expect_tx.shared::cta.b64 %rd0, [full], 16;
	cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [tile], [%rd1], 16, [full];
	ret;
$T32:
	barrier.sync 0;
`+before+`$LW:
	mbarrier.try_wait.parity.shared::cta.b64 %p1, [full], 0;
	@!%p1 bra $LW;
`+after+`	ret;`)
}

func litmusTensorStore(fence string) string {
	return litmusKernel(1, `	.shared .align 128 .u32 stage[4];`, `
	mov.u32 %r0, 1;
	mov.u32 %r1, 0;
	st.shared.v4.u32 [stage], {%r0, %r0, %r0, %r0};
`+fence+`	cp.async.bulk.tensor.1d.global.shared::cta.tile.bulk_group [%rd2, {%r1}], [stage];
	cp.async.bulk.commit_group;
	cp.async.bulk.wait_group 0;
	ret;`)
}

// litmusWarpRestore runs lanes 0 and 1 of the litmus's 32-lane warp
// as a 2-thread CTA, with bar.warp.sync 0x3 for 0xffffffff, since the
// other lanes are not launched, and a branch to an exit for the
// litmus's predicated exit, which ptxdrf does not model.
func litmusWarpRestore(fence string) string {
	return litmusKernel(2, `	.shared .align 8 .b64 bar;
	.shared .align 16 .b8 buf[16];`, `
	setp.eq.u32 %p15, %r30, 0;
	@%p15 mbarrier.init.shared::cta.b64 [bar], 1;
	bar.warp.sync 0x3;
	@%p15 mbarrier.arrive.expect_tx.shared::cta.b64 _, [bar], 16;
	@%p15 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [buf], [%rd1], 16, [bar];
$LW:
	mbarrier.try_wait.parity.shared::cta.b64 %p1, [bar], 0;
	@!%p1 bra $LW;
	mov.u32 %r2, buf;
	shl.b32 %r3, %r30, 2;
	add.u32 %r4, %r2, %r3;
	mov.u32 %r5, 7;
	st.shared.u32 [%r4], %r5;
`+fence+`	bar.warp.sync 0x3;
	@!%p15 bra $Lexit;
	cp.async.bulk.global.shared::cta.bulk_group [%rd2], [buf], 16;
	cp.async.bulk.commit_group;
	cp.async.bulk.wait_group.read 0;
$Lexit:
	exit;`)
}

func litmusScanCopy(barrier string) string {
	return litmusKernel(33, `	.shared .align 4 .u32 scan_buf;
	.shared .align 4 .u32 prefix;`, `
	setp.eq.u32 %p0, %r30, 0;
	setp.eq.u32 %p1, %r30, 32;
	@%p1 st.shared.u32 [scan_buf], 5;
	@%p1 st.shared.u32 [prefix], 0;
	bar.sync 0;
	@%p0 ld.shared.u32 %r1, [scan_buf];
	@%p0 st.shared.u32 [prefix], %r1;
`+barrier+`	@%p1 ld.shared.u32 %r2, [prefix];
	ret;`)
}

func litmusTwoIterations(barrier string) string {
	return litmusKernel(33, `	.shared .align 4 .u32 d;`, `
	setp.eq.u32 %p0, %r30, 17;
	setp.eq.u32 %p1, %r30, 32;
	@%p0 st.shared.u32 [d], 1;
	bar.sync 0;
	@%p1 ld.shared.u32 %r1, [d];
`+barrier+`	@%p0 st.shared.u32 [d], 2;
	bar.sync 0;
	@%p1 ld.shared.u32 %r2, [d];
	ret;`)
}

func litmusTwoPhases(barrier string) string {
	return litmusKernel(64, `	.shared .align 4 .u32 x;`, roles(0, 32)+`
$T0:
	st.shared.u32 [x], 0;
	bar.sync 0;
	bar.sync 0;
	st.shared.u32 [x], 1;
`+barrier+`	bar.sync 1;
	ret;
$T32:
	bar.sync 0;
	bar.sync 0;
`+barrier+`	ld.shared.u32 %r1, [x];
	bar.sync 2;
	ret;`)
}

func litmusNeighbour(barrier string) string {
	return litmusKernel(2, `	.shared .align 4 .u32 w[2];`, roles(0, 1)+`
$T0:
	st.shared.u32 [w], 0;
	bar.warp.sync 0x3;
	st.shared.u32 [w], 1;
`+barrier+`	ld.shared.u32 %r1, [w+4];
	ret;
$T1:
	st.shared.u32 [w+4], 0;
	bar.warp.sync 0x3;
	st.shared.u32 [w+4], 1;
`+barrier+`	ld.shared.u32 %r2, [w];
	ret;`)
}

// litmusResponseRing gives the empty barrier the given count; the
// program has two consumer warps.
func litmusResponseRing(count int) string {
	consumer := func(t, r int) string {
		return fmt.Sprintf(`$T%d:
	barrier.sync 0;
$LF%d:
	mbarrier.try_wait.parity.shared::cta.b64 %%p1, [full], 0;
	@!%%p1 bra $LF%d;
	ld.shared.v4.u32 {%%r%d, %%r%d, %%r%d, %%r%d}, [resp];
	fence.proxy.async.shared::cta;
	mbarrier.arrive.shared::cta.b64 _, [empty];
	ret;
`, t, t, t, r, r+1, r+2, r+3)
	}
	return litmusKernel(96, `	.shared .align 16 .b8 resp[16];
	.shared .align 8 .b64 full;
	.shared .align 8 .b64 empty;`, roles(0, 32, 64)+fmt.Sprintf(`
$T0:
	mbarrier.init.shared::cta.b64 [full], 1;
	mbarrier.init.shared::cta.b64 [empty], %d;
	barrier.sync 0;
	mov.u32 %%r0, 0;
	mov.u32 %%r1, 1;
	st.shared.v4.u32 [resp], {%%r1, %%r0, %%r0, %%r0};
	fence.proxy.async.shared::cta;
	mbarrier.arrive.shared::cta.b64 _, [full];
$LE:
	mbarrier.try_wait.parity.shared::cta.b64 %%p1, [empty], 0;
	@!%%p1 bra $LE;
	mov.u32 %%r2, 2;
	st.shared.v4.u32 [resp], {%%r2, %%r0, %%r0, %%r0};
	fence.proxy.async.shared::cta;
	mbarrier.arrive.shared::cta.b64 _, [full];
	ret;
`, count)+consumer(32, 4)+consumer(64, 8))
}

func litmusReaderRing(fence string) string {
	return litmusKernel(64, `	.shared .align 8 .b64 full;
	.shared .align 8 .b64 empty;
	.shared .align 16 .b8 tile[16];`, roles(0, 32)+`
$T0:
	mov.u32 %r0, 3;
	st.shared.v4.u32 [tile], {%r0, %r0, %r0, %r0};
	fence.proxy.async.shared::cta;
	mbarrier.init.shared::cta.b64 [full], 1;
	mbarrier.init.shared::cta.b64 [empty], 1;
	barrier.sync 0;
$LE:
	mbarrier.try_wait.parity.shared::cta.b64 %p1, [empty], 0;
	@!%p1 bra $LE;
	mbarrier.arrive.expect_tx.shared::cta.b64 %rd0, [full], 16;
	cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [tile], [%rd1], 16, [full];
$LF:
	mbarrier.try_wait.parity.shared::cta.b64 %p2, [full], 0;
	@!%p2 bra $LF;
	ret;
$T32:
	barrier.sync 0;
	ld.shared.u32 %r1, [tile];
`+fence+`	mbarrier.arrive.shared::cta.b64 %rd3, [empty];
	ret;`)
}

// litmusBracedWait branches to target when the wait's answer is false:
// DONE skips the copy, L_WAIT retries.
func litmusBracedWait(target string) string {
	return litmusKernel(1, `	.shared .align 8 .b64 bar;
	.shared .align 16 .u32 stage[4];`, `
	mbarrier.init.shared::cta.b64 [bar], 1;
	mbarrier.arrive.expect_tx.shared::cta.b64 %rd0, [bar], 16;
	cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [stage], [%rd1], 16, [bar];
	cvta.shared.u64 %rd5, bar;
	mov.u32 %r7, 0;
L_WAIT:
	cvta.to.shared::cta.u64 %rd6, %rd5;
	and.b32 %r8, %r7, 1;
	{
	.reg .pred p;
	mbarrier.try_wait.parity.shared::cta.b64 p, [%rd6], %r8;
	selp.b32 %r9, 1, 0, p;
	}
	setp.eq.s32 %p1, %r9, 0;
	@%p1 bra `+target+`;
	cp.async.bulk.global.shared::cta.bulk_group [%rd2], [stage], 16;
	cp.async.bulk.commit_group;
DONE:
	ret;`)
}

func TestLachesisLitmus(t *testing.T) {
	for _, tt := range litmusTests {
		t.Run(tt.name, func(t *testing.T) {
			rs, err := Check([]byte(tt.src), Options{Solver: solver(t), ElectLowest: true})
			if err != nil {
				t.Fatal(err)
			}
			if len(rs) != 1 {
				t.Fatalf("got %d reports, want 1", len(rs))
			}
			r := rs[0]
			if r.Verdict != tt.want {
				t.Fatalf("%s (%s): verdict %v, want %v; races %+v; unknown %v",
					tt.file, tt.expect, r.Verdict, tt.want, r.Races, r.Unknown)
			}
			if tt.gap != "" {
				t.Logf("known gap: %s", tt.gap)
				return
			}
			if r.Pairs == 0 {
				t.Errorf("checked 0 pairs")
			}
			if tt.want != Racy {
				return
			}
			match := func(x Access, s string) bool { return s == "" || x.Line == lineOf(t, tt.src, s) }
			for _, x := range r.Races {
				if match(x.First, tt.race[0]) && match(x.Second, tt.race[1]) ||
					match(x.First, tt.race[1]) && match(x.Second, tt.race[0]) {
					return
				}
			}
			t.Errorf("no race between %q and %q in %+v", tt.race[0], tt.race[1], r.Races)
		})
	}
}

// litmusIssuerFence is proxies/ring-issuer-proxy-fence-after-bar-sync-
// holds-other-warp-reads: warp 1 reads the primed tile, then the two
// warps meet at barrier 1 and warp 0 refills the tile with a bulk copy.
// issuer and reader are the code at barrier 1 for each warp.
func litmusIssuerFence(issuer, reader string) string {
	return litmusKernel(64, `	.shared .align 8 .b64 full;
	.shared .align 16 .b8 tile[16];`, roles(0, 32)+`
$T0:
	st.shared.u32 [tile], 3;
	fence.proxy.async.shared::cta;
	mbarrier.init.shared::cta.b64 [full], 1;
	barrier.sync 0, 64;
`+issuer+`	mbarrier.arrive.expect_tx.shared::cta.b64 %rd0, [full], 16;
	cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [tile], [%rd1], 16, [full];
$LF:
	mbarrier.try_wait.parity.shared::cta.b64 %p1, [full], 0;
	@!%p1 bra $LF;
	ret;
$T32:
	barrier.sync 0, 64;
	ld.shared.u32 %r1, [tile];
`+reader+`	ret;`)
}
