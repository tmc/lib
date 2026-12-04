package ptxhazard

import (
	"strings"
	"testing"
)

func TestBarrierRules(t *testing.T) {
	const init = "mbarrier.init.shared::cta.b64 [b], 1;\n"
	const expect = "mbarrier.arrive.expect_tx.shared::cta.b64 %state, [b], 16;\n"
	const complete = "mbarrier.complete_tx.shared::cta.b64 [b], 16;\n"
	const half = "mbarrier.complete_tx.shared::cta.b64 [b], 8;\n"
	const wait = "mbarrier.test_wait.shared::cta.b64 %p, [b], %state;\n"
	const arrive = "barrier.cluster.arrive;\n"
	const clusterWait = "barrier.cluster.wait;\n"
	const done = "ret;\n"
	const copy = "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [d], [g], 16, [b];\n"
	// The CUTLASS lowering of cute::elect_one_sync, as nvcc inlines it.
	const elect = "mov.u32 %r, 0;\nmov.u32 %flag, %r;\nelect.sync %r|leader, 0xffffffff;\n@leader mov.s32 %flag, 1;\n"
	// The CuTe warp index: tid.x / 32 broadcast from lane 0.
	const warp = "mov.u32 %t, %tid.x;\nshr.u32 %t, %t, 5;\nshfl.sync.idx.b32 %t, %t, 0, 31, 0xffffffff;\nsetp.eq.u32 %p, %t, 0;\n"
	const branch = "@%choose bra finish;\n"
	const finish = "finish:\n" + done
	for _, tt := range []struct {
		name, rule, body string
		want             int // one-based instruction line within body, zero for a clean fixture
	}{
		{"init_positive", ruleInit, init + done, 1},
		{"init_negative", ruleInit, "elect.sync _|%p, 0xffffffff;\n@%p " + init + done, 0},
		{"bare_elect", ruleInit, "elect.sync _|leader, 0xffffffff;\n@leader " + init + done, 0},
		{"bare_elect_clobbered", ruleInit, "elect.sync _|leader, 0xffffffff;\nmov.pred leader, %choose;\n@leader " + init + done, 3},
		{"tid_branch", ruleInit, "mov.u32 %t, %tid.x;\nsetp.ne.b32 %p, %t, 0;\n@%p bra finish;\n" + init + finish, 0},
		{"lane_predicate", ruleInit, "mov.u32 %t, %laneid;\nsetp.eq.u32 %p, %t, 0;\n@%p " + init + done, 0},
		{"combined_tid_branch", ruleInit, "mov.u32 %t, %tid.x;\nsetp.ne.u32 %p, %t, 0;\nor.pred %p, %p, %choose;\n@%p bra finish;\n" + init + finish, 0},
		{"combined_tid_wrong_polarity", ruleInit, "mov.u32 %t, %tid.x;\nsetp.eq.u32 %p, %t, 0;\nor.pred %p, %p, %choose;\n@%p " + init + done, 4},
		{"inverse_guard", ruleInit, "mov.u32 %t, %laneid;\nsetp.eq.u32 %p, %t, 0;\n@!%p " + init + done, 3},
		{"clobbered_lane", ruleInit, "mov.u32 %t, %laneid;\nmov.u32 %t, %ctaid.x;\nsetp.eq.u32 %p, %t, 0;\n@%p " + init + done, 4},
		{"reconvergence", ruleInit, "elect.sync _|%p, 0xffffffff;\n@!%p bra join;\nmov.u32 %t, 1;\njoin:\n" + init + done, 5},
		// cute::elect_one_sync in CUTLASS C++ sets a flag in the elected lane.
		{"elect_flag", ruleInit, elect + "setp.ne.s32 %p, %flag, 0;\n@%p " + init + done, 0},
		{"elect_flag_branch", ruleInit, elect + "setp.eq.s32 %p, %flag, 0;\n@%p bra finish;\n" + init + finish, 0},
		{"elect_flag_negated_guard", ruleInit, "mov.u32 %flag, 0;\nelect.sync _|leader, 0xffffffff;\n@!leader mov.s32 %flag, 1;\nsetp.eq.s32 %p, %flag, 0;\n@%p " + init + done, 0},
		{"elect_flag_wrong_polarity", ruleInit, elect + "setp.eq.s32 %p, %flag, 0;\n@%p " + init + done, 6},
		{"elect_flag_unknown_start", ruleInit, "elect.sync %r|leader, 0xffffffff;\n@leader mov.s32 %flag, 1;\nsetp.ne.s32 %p, %flag, 0;\n@%p " + init + done, 4},
		{"elect_flag_clobbered", ruleInit, elect + "mov.u32 %flag, %ctaid.x;\nsetp.ne.s32 %p, %flag, 0;\n@%p " + init + done, 7},
		{"elect_flag_selp", ruleInit, "elect.sync _|leader, 0xffffffff;\nselp.u32 %flag, 1, 0, leader;\nsetp.ne.u32 %p, %flag, 0;\n@%p " + init + done, 0},
		{"elect_flag_selp_inverted", ruleInit, "elect.sync _|leader, 0xffffffff;\nselp.u32 %flag, 0, 1, leader;\nsetp.ne.u32 %p, %flag, 0;\n@%p " + init + done, 4},
		// Issue 3197: warp_idx == 0 alone selects 32 threads.
		{"warp_only", ruleInit, warp + "@%p " + init + done, 5},
		{"warp_and_elect_flag", ruleInit, warp + elect + "setp.ne.s32 leader, %flag, 0;\nand.pred %p, %p, leader;\n@%p " + init + done, 0},
		{"warp_then_elect", ruleInit, warp + "@!%p bra finish;\nelect.sync _|leader, 0xffffffff;\nnot.pred leader, leader;\n@leader bra finish;\n" + init + finish, 0},
		{"expect_positive", ruleExpect, expect + branch + complete + finish, 1},
		{"expect_negative", ruleExpect, expect + complete + done, 0},
		{"earlier_copy", ruleExpect, "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [d], [g], 16, [b];\n" + expect + done, 0},
		{"copy", ruleExpect, expect + "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [d], [g], 16, [b];\n" + done, 0},
		{"copy_wrong_object", ruleExpect, expect + "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [d], [g], 16, [b+8];\n" + done, 1},
		{"conditional_complete", ruleExpect, expect + "@%choose " + complete + done, 1},
		{"partial", ruleExpect, expect + half + done, 1},
		{"two_partials", ruleExpect, expect + half + half + done, 0},
		{"ignored_wait", ruleExpect, expect + wait + done, 1},
		{"poll", ruleExpect, expect + "again:\n" + wait + "@!%p bra again;\n" + done, 0},
		{"poll_wrong_token", ruleExpect, expect + "again:\nmbarrier.try_wait.b64 %p, [b], %old;\n@!%p bra again;\n" + done, 1},
		{"poll_wrong_barrier", ruleExpect, expect + "again:\nmbarrier.try_wait.parity.b64 %p, [b+8], 0;\n@!%p bra again;\n" + done, 1},
		{"poll_parity", ruleExpect, expect + "again:\nmbarrier.try_wait.parity.shared.b64 %p, [b], 0;\n@!%p bra again;\n" + done, 0},
		{"poll_old_parity", ruleExpect, expect + "again:\nmbarrier.try_wait.parity.shared.b64 %p, [b], 1;\n@!%p bra again;\n" + done, 1},
		{"no_exit", ruleExpect, expect + "spin:\nbra spin;\n", 0},
		// PR 3258: a producer loop whose last expectation has no copy.
		// The loop's completions belong to the loop's own phases.
		{"tail_after_loop", ruleExpect, "mov.u32 %t, 0;\nloop:\n" + expect + copy + "add.u32 %t, %t, 1;\nsetp.lt.u32 %p, %t, 2;\n@%p bra loop;\n" + expect + done, 8},
		{"copy_after_join", ruleExpect, "@%choose bra skip;\n" + expect + "skip:\nsetp.ne.u32 %choose, %t, 1;\njoin:\n" + copy + expect + done, 7},
		{"tail_after_loop_fixed", ruleExpect, "mov.u32 %t, 0;\nloop:\n" + expect + copy + "add.u32 %t, %t, 1;\nsetp.lt.u32 %p, %t, 2;\n@%p bra loop;\nagain:\nmbarrier.try_wait.parity.shared.b64 %p, [b+8], 1;\n@!%p bra again;\n" + done, 0},
		{"cluster_positive", ruleCluster, arrive + arrive + clusterWait + done, 2},
		{"cluster_negative", ruleCluster, arrive + clusterWait + done, 0},
		{"cluster_skipped_wait", ruleCluster, arrive + branch + clusterWait + finish, 1},
		{"cluster_wait_only", ruleCluster, clusterWait + done, 1},
		{"cluster_loop", ruleCluster, "again:\n" + arrive + clusterWait + "@%choose bra again;\n" + done, 0},
		{"cluster_conditional_exit", ruleCluster, arrive + "@%choose ret;\n" + clusterWait + done, 1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			head := ".version 8.0\n.target sm_90\n.address_size 64\n"
			if strings.Contains(tt.body, "[g]") {
				head += ".global .align 16 .b8 g[16];\n"
			}
			head += ".visible .entry exercise()"
			switch tt.rule {
			case ruleInit:
				head += " .reqntid 32, 1, 1"
			case ruleExpect:
				head += " .reqntid 1, 1, 1"
			}
			head += " {\n"
			if strings.Contains(tt.body, "[b") {
				head += ".shared .align 8 .b64 b[2];\n"
			}
			if strings.Contains(tt.body, "[d]") {
				head += ".shared .align 16 .b8 d[16];\n"
			}
			if strings.Contains(tt.body, "%state") {
				head += ".reg .b64 %state, %old;\n"
			}
			if strings.Contains(tt.body, "%p") || strings.Contains(tt.body, "%choose") || strings.Contains(tt.body, "leader") {
				head += ".reg .pred %p, %choose, leader;\n.reg .u32 %t, %r, %flag;\n"
			}
			if strings.Contains(tt.body, "%choose") {
				head += "mov.u32 %t, %ctaid.x;\nsetp.ne.u32 %choose, %t, 0;\n"
			}
			if tt.rule == ruleExpect {
				head += ".reg .u32 %thread;\n.reg .pred %owner;\nmov.u32 %thread, %tid.x;\nsetp.eq.u32 %owner, %thread, 0;\n@%owner " + init + "bar.sync 0;\n"
			}
			fs, err := CheckPTX([]byte(head + tt.body + "}\n"))
			if err != nil {
				t.Fatal(err)
			}
			if tt.want == 0 {
				if len(fs) != 0 {
					t.Fatalf("unexpected findings: %v", fs)
				}
				return
			}
			line := strings.Count(head, "\n") + tt.want
			if len(fs) != 1 || fs[0].Rule != tt.rule || fs[0].Line != line {
				t.Fatalf("findings = %v, want %s at line %d", fs, tt.rule, line)
			}
		})
	}
}
