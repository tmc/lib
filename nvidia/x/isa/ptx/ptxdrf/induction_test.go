package ptxdrf

import (
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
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
	return inductionHead + body + "\tadd.u32 %r2, %r2, 1;\n\tsetp.lt.u32 %p2, %r2, %r5;\n\t@%p2 bra $L_loop;\n$L_out:\n\tret;\n}\n"
}

// withPre inserts pre before the loop of a kernel from inductionLoop.
func withPre(pre, src string) string {
	return strings.Replace(src, "\tmov.u32 %r2, 0;\n", "\tmov.u32 %r2, 0;\n"+pre, 1)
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

type inductionCase struct {
	name      string
	src       string
	unroll    int
	want      Verdict
	why       string // substring of an unknown note
	induction string // substring of an induction note
}

// TestInduction checks parameter-bounded loops under barrier induction:
// a loop proved for every trip count, and the loops that must never be
// proved (design note: 20261216-ptxdrf-induction-design.md, (c)).
// The unknown rows are unknown today only because of the unroll bound;
// each names the condition that keeps it unknown under induction.
func TestInduction(t *testing.T) {
	const notProved = "not proved by barrier induction"
	tests := []inductionCase{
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
	// Each rule below is checked by a loop that the step would prove,
	// wrongly, without it; unroll 4 shows the race is real.
	for _, x := range []struct {
		name, src, why string
	}{
		// S1: warp 1 leaves after the first iteration, so the later
		// barriers do not order its store of arr[0] before thread
		// 0's load of arr[r2-2] in the third iteration.
		{"warp_exit", inductionLoop("\tbar.sync 0;\n\tsetp.ne.u32 %p3, %r1, 32;\n\t@%p3 bra $L_a;\n\tmov.u32 %r8, arr;\n\tshl.b32 %r9, %r2, 2;\n\tadd.u32 %r10, %r8, %r9;\n\tst.shared.u32 [%r10], %r2;\n$L_a:\n\t@%p1 bra $L_b;\n\tsetp.lt.u32 %p4, %r2, 2;\n\t@%p4 bra $L_b;\n\tmov.u32 %r8, arr;\n\tshl.b32 %r9, %r2, 2;\n\tadd.u32 %r10, %r8, %r9;\n\tld.shared.u32 %r3, [%r10+-8];\n$L_b:\n\tsetp.ge.u32 %p6, %r1, 32;\n\t@%p6 bra $L_out;\n"),
			"exit at line 36 is not a uniform condition"},
		// S3: %r4 is 1, 3, 9, 27: thread 0 stores arr[9] in the
		// third iteration, after the barrier the others' load of
		// arr[9] in the fourth precedes. Kept at its entry value 1,
		// %r4 would never reach 9.
		{"mul_index", withPre("\tmov.u32 %r4, 1;\n", inductionLoop("\t@!%p1 bra $L_l;\n\tld.shared.u32 %r3, [arr+36];\n$L_l:\n\tbar.sync 0;\n\t@%p1 bra $L_s;\n\tmov.u32 %r8, arr;\n\tshl.b32 %r9, %r4, 2;\n\tadd.u32 %r10, %r8, %r9;\n\tst.shared.u32 [%r10], %r2;\n$L_s:\n\tmul.lo.u32 %r4, %r4, 3;\n")),
			"may overlap: unknown address"},
		// S3: %r4 steps by 3 in two definitions: thread 0 stores x
		// when %r4 is 9 and the others load it in the next
		// iteration. A step of 2 would never make %r4 9.
		{"two_defs", withPre("\tmov.u32 %r4, 0;\n", inductionLoop("\tsetp.ne.u32 %p3, %r4, 12;\n\t@%p3 bra $L_l;\n\t@!%p1 bra $L_l;\n\tld.shared.u32 %r3, [x];\n$L_l:\n\tbar.sync 0;\n\tsetp.ne.u32 %p4, %r4, 9;\n\t@%p4 bra $L_s;\n\t@%p1 bra $L_s;\n\tst.shared.u32 [x], %r2;\n$L_s:\n\tadd.u32 %r4, %r4, 2;\n\tadd.u32 %r4, %r4, 1;\n")),
			"branch outcome unknown per thread"},
		// S3: when the parameter is 7, %r4 stays 0, thread 0 stores
		// x every iteration and the others load it from the third.
		// A step of 3 would make %r4 nonzero.
		{"cond_def", withPre("\tmov.u32 %r4, 0;\n\tsetp.eq.u32 %p5, %r5, 7;\n", inductionLoop("\tsetp.lt.u32 %p3, %r2, 2;\n\t@%p3 bra $L_l;\n\t@!%p1 bra $L_l;\n\tld.shared.u32 %r3, [x];\n$L_l:\n\tbar.sync 0;\n\tsetp.ne.u32 %p4, %r4, 0;\n\t@%p4 bra $L_s;\n\t@%p1 bra $L_s;\n\tst.shared.u32 [x], %r2;\n$L_s:\n\t@%p5 bra $L_n;\n\tadd.u32 %r4, %r4, 3;\n$L_n:\n")),
			"branch outcome unknown per thread"},
		{"guarded_def", withPre("\tmov.u32 %r4, 0;\n\tsetp.eq.u32 %p5, %r5, 7;\n", inductionLoop("\tsetp.lt.u32 %p3, %r2, 2;\n\t@%p3 bra $L_l;\n\t@!%p1 bra $L_l;\n\tld.shared.u32 %r3, [x];\n$L_l:\n\tbar.sync 0;\n\tsetp.ne.u32 %p4, %r4, 0;\n\t@%p4 bra $L_s;\n\t@%p1 bra $L_s;\n\tst.shared.u32 [x], %r2;\n$L_s:\n\t@!%p5 add.u32 %r4, %r4, 3;\n")),
			"branch outcome unknown per thread"},
		// S3: %r4 adds the counter, so it is 0, 0, 1, 3: thread 0
		// stores x from the third iteration and the others load it
		// from the fourth. The step's entry value 0 would keep %r4 0.
		{"variant_step", withPre("\tmov.u32 %r4, 0;\n\tmov.u32 %r6, 0;\n", inductionLoop("\tsetp.lt.u32 %p3, %r2, 3;\n\t@%p3 bra $L_l;\n\t@!%p1 bra $L_l;\n\tld.shared.u32 %r3, [x];\n$L_l:\n\tbar.sync 0;\n\tsetp.eq.u32 %p4, %r4, 0;\n\t@%p4 bra $L_s;\n\t@%p1 bra $L_s;\n\tst.shared.u32 [x], %r2;\n$L_s:\n\tmov.u32 %r6, %r2;\n\tadd.u32 %r4, %r4, %r6;\n")),
			"branch outcome unknown per thread"},
		// S3: %r4 steps by the parameter, which a step of its
		// per-thread part alone would make 0.
		{"symbolic_step", withPre("\tmov.u32 %r4, 0;\n", inductionLoop("\tsetp.lt.u32 %p3, %r2, 2;\n\t@%p3 bra $L_l;\n\t@!%p1 bra $L_l;\n\tld.shared.u32 %r3, [x];\n$L_l:\n\tbar.sync 0;\n\tsetp.eq.u32 %p4, %r4, 0;\n\t@%p4 bra $L_s;\n\t@%p1 bra $L_s;\n\tst.shared.u32 [x], %r2;\n$L_s:\n\tadd.u32 %r4, %r4, %r5;\n")),
			"branch outcome unknown per thread"},
		// S3: %p5 is set from the end of the third iteration on:
		// thread 0 stores x in the fourth and the others load it in
		// the fifth. Kept false, %p5 would never be set.
		{"carried_pred", withPre("\tsetp.ne.u32 %p5, %r1, %r1;\n", inductionLoop("\tsetp.lt.u32 %p3, %r2, 4;\n\t@%p3 bra $L_l;\n\t@!%p1 bra $L_l;\n\tld.shared.u32 %r3, [x];\n$L_l:\n\tbar.sync 0;\n\t@!%p5 bra $L_s;\n\t@%p1 bra $L_s;\n\tst.shared.u32 [x], %r2;\n$L_s:\n\tsetp.eq.u32 %p6, %r2, 2;\n\tor.pred %p5, %p5, %p6;\n")),
			"not proved"},
		// S2: bar.warp.sync is on every path, but a warp barrier
		// orders no other warp.
		{"warp_barrier", strings.Replace(condBarrier, "$L_skip:\n", "$L_skip:\n\tbar.warp.sync -1;\n", 1),
			"no full-CTA barrier on every path"},
		// The loop is entered at its second barrier when the
		// parameter is 7.
		{"side_entry", withPre("\tsetp.eq.u32 %p3, %r5, 7;\n\t@%p3 bra $L_mid;\n", inductionLoop("\t@!%p1 st.shared.u32 [x], %r2;\n\tbar.sync 0;\n$L_mid:\n\tld.shared.u32 %r3, [x];\n\tbar.sync 0;\n")),
			"entered other than through its header"},
		// An inner loop, run in the first iteration only.
		{"nested", inductionLoop(publish + "\tsetp.ne.u32 %p6, %r2, 0;\n\t@%p6 bra $L_ni;\n\tmov.u32 %r6, 0;\n$L_in:\n\tadd.u32 %r6, %r6, 1;\n\tsetp.lt.u32 %p6, %r6, 2;\n\t@%p6 bra $L_in;\n$L_ni:\n"),
			"nested loop"},
	} {
		tests = append(tests,
			inductionCase{name: x.name, src: x.src, want: Unknown, why: notProved},
			inductionCase{name: x.name + "_why", src: x.src, want: Unknown, why: x.why})
		if x.name != "side_entry" && x.name != "nested" && x.name != "warp_barrier" {
			tests = append(tests, inductionCase{name: x.name + "_unroll4", src: x.src, unroll: 4, want: Racy})
		}
	}
	// A store before the loop is ordered before the loop's loads from
	// the second iteration on by the first iteration's barrier, which
	// the step does not run.
	tests = append(tests, inductionCase{name: "pre_loop_store", src: withPre("\t@!%p1 st.shared.u32 [x], %r2;\n", inductionLoop("\tsetp.eq.u32 %p3, %r2, 0;\n\t@%p3 bra $L_s;\n\tld.shared.u32 %r3, [x];\n$L_s:\n\tbar.sync 0;\n")), want: Proved})
	// %r4 counts down from 10: thread 0 stores x in the third
	// iteration and the others load it in the fourth.
	tests = append(tests, inductionCase{name: "count_down", src: withPre("\tmov.u32 %r4, 10;\n", inductionLoop("\tsetp.lt.u32 %p3, %r2, 3;\n\t@%p3 bra $L_l;\n\t@!%p1 bra $L_l;\n\tld.shared.u32 %r3, [x];\n$L_l:\n\tbar.sync 0;\n\tsetp.ne.u32 %p4, %r4, 8;\n\t@%p4 bra $L_s;\n\t@%p1 bra $L_s;\n\tst.shared.u32 [x], %r2;\n$L_s:\n\tsub.u32 %r4, %r4, 1;\n")), want: Racy})
	// v1-H: a loop that neither touches shared memory nor
	// synchronizes is skipped at the bound, and the registers it
	// writes become unknown.
	sum := withPre("\tmov.u32 %r4, 0;\n", inductionLoop("\tld.global.u32 %r3, [%rd1];\n\tadd.u32 %r4, %r4, %r3;\n"))
	sum = strings.Replace(sum, "\t.reg .b32 %r<12>;\n", "\t.reg .b32 %r<12>;\n\t.reg .b64 %rd<2>;\n", 1)
	tests = append(tests,
		inductionCase{name: "access_free", src: strings.Replace(sum, "\tret;\n", "\t@!%p1 st.shared.u32 [x], %r4;\n\tret;\n", 1), want: Vacuous},
		// The sum is unknown after the loop, so the address it gives
		// is too.
		inductionCase{name: "access_free_sum", src: strings.Replace(sum, "\tret;\n", "\tmov.u32 %r8, arr;\n\tadd.u32 %r9, %r8, %r4;\n\tst.shared.u32 [%r9], %r4;\n\tret;\n", 1),
			want: Unknown, why: "unknown address"},
		// A shared load in the loop keeps the bound.
		inductionCase{name: "shared_in_loop", src: strings.Replace(sum, "\tld.global.u32 %r3, [%rd1];\n", "\tld.shared.u32 %r3, [x];\n", 1),
			want: Unknown, why: "unroll bound reached"},
	)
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

func TestAffineStep(t *testing.T) {
	tests := []struct {
		in   string
		want string // the step, "-" before a subtracted one, or "" for none
	}{
		{"add.u32 %r4, %r4, 3;", "3"},
		{"add.s64 %rd4, %rd4, %rd1;", "%rd1"},
		{"add.u32 %r4, 3, %r4;", "3"},
		{"sub.u32 %r4, %r4, 3;", "-3"},
		{"sub.u32 %r4, 3, %r4;", ""},
		{"add.u32 %r4, %r4, %r6;", ""}, // %r6 is written in the loop
		{"@%p1 add.u32 %r4, %r4, 3;", ""},
		{"mul.lo.u32 %r4, %r4, 3;", ""},
		{"add.f32 %f4, %f4, 0f3F800000;", ""},
		{"add.cc.u32 %r4, %r4, 3;", ""},
		{"add.f64 %fd4, %fd4, %fd1;", ""},
		{"add.sat.s32 %r4, %r4, 3;", ""},
		{"add.u16x2 %r4, %r4, %r1;", ""},
		{"addc.u32 %r4, %r4, 3;", ""},
	}
	for _, tt := range tests {
		m, err := ptxast.Parse([]byte(".version 8.6\n.target sm_90a\n.address_size 64\n.visible .entry k()\n{\n\t" + tt.in + "\n}\n"))
		if err != nil {
			t.Fatalf("%s: %v", tt.in, err)
		}
		var in *ptxast.Instr
		f := m.Decls[len(m.Decls)-1].(*ptxast.Func)
		ptxast.Inspect(f.Body, func(s ptxast.Stmt) bool {
			if x, ok := s.(*ptxast.Instr); ok {
				in = x
			}
			return true
		})
		r := in.Args[0].(*ptxast.Reg).Name
		defs := map[string][]int{r: {0}, "%r6": {1}}
		got := ""
		switch k := affineStep(in, r, defs).(type) {
		case nil:
		case negOperand:
			got = "-" + operandText(k.Operand)
		default:
			got = operandText(k)
		}
		if got != tt.want {
			t.Errorf("affineStep(%s) = %q, want %q", tt.in, got, tt.want)
		}
	}
}

func operandText(x ptxast.Operand) string {
	switch x := x.(type) {
	case *ptxast.Reg:
		return x.Name
	case *ptxast.Imm:
		k, _ := x.Int()
		return fmt.Sprint(k)
	}
	return fmt.Sprintf("%T", x)
}
