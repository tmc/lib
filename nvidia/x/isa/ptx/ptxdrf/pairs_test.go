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
