package ptxdrf

import (
	"fmt"
	"os"
	"strings"
	"testing"
)

// inductionHead opens a 64-thread kernel whose loop trip count is the
// parameter n. Thread 0 has %p1 false; %r2 counts iterations.
const inductionHead = `
.version 8.6
.target sm_90a
.address_size 64
.visible .entry k(
	.param .u32 n
)
.reqntid 64, 1, 1
{
	.reg .pred %p<8>;
	.reg .b32 %r<12>;
	.shared .align 4 .b32 x;
	.shared .align 4 .b32 arr[1024];
	ld.param.u32 %r5, [n];
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	mov.u32 %r2, 0;
$L_loop:
`

// inductionLoop returns a kernel whose loop body is body, closed by an
// increment of %r2 and an exit when %r2 reaches n.
func inductionLoop(body string) string {
	return inductionHead + body + "\tadd.u32 %r2, %r2, 1;\n\tsetp.lt.u32 %p2, %r2, %r5;\n\t@%p2 bra $L_loop;\n\tret;\n}\n"
}

// publish is a loop body in which thread 0 stores x, a barrier
// publishes it, every thread loads it, and a second barrier ends the
// reads before the next iteration's store.
const publish = "\t@!%p1 st.shared.u32 [x], %r2;\n\tbar.sync 0;\n\tld.shared.u32 %r3, [x];\n\tbar.sync 0;\n"

// condBarrier is a loop whose only barrier is skipped when the parameter
// is 7: thread 0 stores x in iteration 0 and the other threads load it in
// iteration 2, so only the skipped barriers order them.
var condBarrier = strings.Replace(inductionLoop("\tsetp.eq.u32 %p4, %r2, 0;\n\t@%p1 bra $L_ns;\n\t@!%p4 bra $L_ns;\n\tst.shared.u32 [x], %r2;\n$L_ns:\n\t@%p3 bra $L_skip;\n\tbar.sync 0;\n$L_skip:\n\tsetp.eq.u32 %p5, %r2, 2;\n\t@!%p5 bra $L_nl;\n\t@!%p1 bra $L_nl;\n\tld.shared.u32 %r3, [x];\n$L_nl:\n"),
	"\tmov.u32 %r2, 0;\n", "\tmov.u32 %r2, 0;\n\tsetp.eq.u32 %p3, %r5, 7;\n", 1)

// crossIteration is a loop in which the threads other than 0 load at
// ld before the barrier from the second iteration on, and thread 0
// stores at st after it from the second iteration on. %r10 is arr+4*J
// in iteration J.
func crossIteration(ld, st string) string {
	return inductionLoop("\tsetp.eq.u32 %p3, %r2, 0;\n\tmov.u32 %r8, arr;\n\tshl.b32 %r9, %r2, 2;\n\tadd.u32 %r10, %r8, %r9;\n\t@%p3 bra $L_l;\n\t@!%p1 bra $L_l;\n\tld.shared.u32 %r3, [" + ld + "];\n$L_l:\n\tbar.sync 0;\n\t@%p1 bra $L_s;\n\t@%p3 bra $L_s;\n\tst.shared.u32 [" + st + "], %r2;\n$L_s:\n")
}

// TestInduction checks parameter-bounded loops under barrier induction:
// a loop proved for every trip count, and the loops that must never be
// proved (design note: 20261216-ptxdrf-induction-design.md, (c)).
// The unknown rows are unknown today only because of the unroll bound;
// each names the condition that keeps it unknown under induction.
func TestInduction(t *testing.T) {
	const notProved = "not proved by barrier induction"
	tests := []struct {
		name      string
		src       string
		unroll    int
		want      Verdict
		why       string // substring of an unknown note
		induction string // substring of an induction note
	}{
		// Two barriers on every path through the loop, an affine
		// counter and a uniform exit: proved at any unroll.
		{name: "publish", src: inductionLoop(publish), want: Proved, induction: "loop at line 19 proved by barrier induction on bar.sync at line 20, assuming no affine register wraps"},
		{name: "publish_unroll3", src: inductionLoop(publish), unroll: 3, want: Proved, induction: "proved by barrier induction"},
		// A race in the base stays a race.
		{name: "publish_no_first_barrier", src: inductionLoop("\t@!%p1 st.shared.u32 [x], %r2;\n\tld.shared.u32 %r3, [x];\n\tbar.sync 0;\n"), want: Racy},

		// S2: the only barrier is conditional, so it separates no
		// iterations. The race is real: unroll 3 finds it.
		{name: "barrier_in_branch", src: condBarrier, want: Unknown, why: notProved + ": no full-CTA barrier on every path"},
		{name: "barrier_in_branch_unroll3", src: condBarrier, unroll: 3, want: Racy},

		// S1: odd threads run three iterations and even ones two, so
		// the trip count is not uniform. Unroll 3 covers both.
		{name: "per_thread_trip", src: strings.Replace(inductionLoop(publish), "\tsetp.lt.u32 %p2, %r2, %r5;", "\tand.b32 %r6, %r1, 1;\n\tadd.u32 %r7, %r6, 2;\n\tsetp.lt.u32 %p2, %r2, %r7;", 1),
			want: Unknown, why: notProved},

		// A race inside one segment, between a store after the
		// barrier in iteration J and a load before it in iteration
		// J+1, from the second iteration on: past the base unit.
		{name: "cross_iteration", src: crossIteration("x", "x"), want: Racy},
		{name: "cross_iteration_unroll3", src: crossIteration("x", "x"), unroll: 3, want: Racy},
		// The same with the address affine in J: iteration J stores
		// arr[J+1], iteration J+1 loads arr[J+1].
		{name: "cross_iteration_affine", src: crossIteration("%r10", "%r10+4"), want: Racy},
		{name: "cross_iteration_affine_unroll3", src: crossIteration("%r10", "%r10+4"), unroll: 3, want: Racy},

		// S4: warp 0 arrives on barrier 1 each iteration and nothing
		// syncs on it, so arrivals are outstanding at the header.
		{name: "arrive_outstanding", src: inductionLoop(publish + "\tsetp.ge.u32 %p4, %r1, 32;\n\t@%p4 bra $L_na;\n\tbar.arrive 1, 64;\n$L_na:\n"),
			want: Unknown, why: notProved + ": bar.arrive"},
		// S4: asynchronous copies are v2.
		{name: "async_copy", src: inductionLoop(publish + "\tcp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group 0;\n"),
			want: Unknown, why: notProved + ": cp"},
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
			if tt.why != "" && !strings.Contains(fmt.Sprint(r.Unknown), tt.why) {
				t.Errorf("unknown %v, want a note containing %q", r.Unknown, tt.why)
			}
			if tt.induction != "" && !strings.Contains(fmt.Sprint(r.Induction), tt.induction) {
				t.Errorf("induction %v, want a note containing %q", r.Induction, tt.induction)
			}
		})
	}
}

// TestInductionRingNeverProved checks that the ring whose producer does
// not wait for the empty barrier is not proved at any unroll: v1 refuses
// mbarrier loops, and the race is real (unroll 3 finds it).
func TestInductionRingNeverProved(t *testing.T) {
	src := ringNoEmptyWait(t)
	for u := 1; u <= 4; u++ {
		rs, err := Check(src, Options{Solver: solver(t), Unroll: u})
		if err != nil {
			t.Fatal(err)
		}
		if v := rs[0].Verdict; v == Proved || v == Vacuous {
			t.Errorf("unroll %d: verdict %v, want race or unknown", u, v)
		}
	}
}

// ringNoEmptyWait is the double-buffer ring with its empty wait deleted.
func ringNoEmptyWait(t *testing.T) []byte {
	t.Helper()
	b, err := os.ReadFile(wellsync + "doublebuffer.ptx")
	if err != nil {
		t.Fatal(err)
	}
	return []byte(blank("%p4")(string(b)))
}
