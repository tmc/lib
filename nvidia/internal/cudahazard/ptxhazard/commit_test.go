package ptxhazard

import (
	"fmt"
	"strings"
	"testing"
)

func TestCommit(t *testing.T) {
	// Four warps. The copy role issues tcgen05.cp and signals full; the
	// MMA role waits on full, commits once per unit of work, and
	// releases empty. Warp 0 deallocates after both are done. The
	// roles split on a warp index read through shfl.sync.idx, as
	// CUTLASS computes it.
	const kernel = `.version 8.8
.target %s
.address_size 64
.shared .align 8 .b8 bars[32];
.entry pipeline(.param .u32 work)
.maxntid 128, 1, 1
{
    .reg .pred %%p<16>;
    .reg .b32 %%r<32>;
    .reg .b64 %%rd<4>;
    mov.u32 %%r1, %%tid.x;
    shr.u32 %%r2, %%r1, 5;
    shfl.sync.idx.b32 %%r3|%%p1, %%r2, 0, 31, -1;
    ld.param.u32 %%r4, [work];
    mov.u32 %%r5, bars;
    add.s32 %%r6, %%r5, 8;
    add.s32 %%r7, %%r5, 16;
    add.s32 %%r8, %%r5, 24;
    mov.b32 %%r9, 0;
    mov.b64 %%rd1, 0;
    %s
    @%%p2 bra mma;
copy:
    tcgen05.cp.cta_group::1.32x128b.warpx4 [%%r9], %%rd1;
    %s
    bra.uni done;
mma:
wait:
    mbarrier.try_wait.parity.shared::cta.b64 %%p3, [%s], 0;
    @!%%p3 bra wait;
    tcgen05.fence::after_thread_sync;
    %s
done:
    bar.sync 0;
    setp.ne.s32 %%p5, %%r3, 0;
    @%%p5 bra out;
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %%r9, 512;
out:
    ret;
}
`
	const (
		warpRoles = "setp.eq.s32 %p2, %r3, 1;"
		laneRoles = "mov.u32 %r10, %laneid;\n    setp.ne.s32 %p2, %r10, 0;"
		dataRoles = "setp.eq.s32 %p2, %r4, 1;"

		handoff = "tcgen05.fence::before_thread_sync;\n    mbarrier.arrive.shared::cta.b64 _, [%r6];"
		commit  = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r6];"
		// The copy role also commits later work, so the kernel commits
		// somewhere, but not in the receiving role.
		handoffLater = handoff + "\n    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r5];"

		full  = "%r6"
		other = "%r8"

		// The loop over work runs zero times when work is 0.
		skip = `setp.eq.s32 %p4, %r4, 0;
    @%p4 bra release;
loop:
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r5];
    add.s32 %r4, %r4, -1;
    setp.ne.s32 %p4, %r4, 0;
    @%p4 bra loop;
release:
    mbarrier.arrive.shared::cta.b64 _, [%r7];`
		// The same loop, run at least once.
		once = `loop:
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r5];
    add.s32 %r4, %r4, -1;
    setp.ne.s32 %p4, %r4, 0;
    @%p4 bra loop;
    mbarrier.arrive.shared::cta.b64 _, [%r7];`
		// The release itself commits, on every path.
		commitRelease = `setp.eq.s32 %p4, %r4, 0;
    @%p4 bra release;
loop:
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r5];
    add.s32 %r4, %r4, -1;
    setp.ne.s32 %p4, %r4, 0;
    @%p4 bra loop;
release:
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r7];`
		// A consumer that never commits, like a math warp.
		noCommit = "mbarrier.arrive.shared::cta.b64 _, [%r7];"
		// Only the elected lane commits; the other lanes only arrive.
		leaderCommits = `elect.sync %r11|%p7, -1;
    @!%p7 bra follower;
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r5];
    mbarrier.arrive.shared::cta.b64 _, [%r7];
    bra.uni done;
follower:
    mbarrier.arrive.shared::cta.b64 _, [%r7];`
		// The skipped loop falls through to the end of the kernel.
		skipToExit = `setp.eq.s32 %p4, %r4, 0;
    @%p4 bra done;
loop:
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r5];
    add.s32 %r4, %r4, -1;
    setp.ne.s32 %p4, %r4, 0;
    @%p4 bra loop;`
		// The skipped loop leads to a deallocation in the MMA role.
		skipToDealloc = `setp.eq.s32 %p4, %r4, 0;
    @%p4 bra free;
loop:
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r5];
    add.s32 %r4, %r4, -1;
    setp.ne.s32 %p4, %r4, 0;
    @%p4 bra loop;
free:
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r9, 256;`
	)
	// Guards on the low seven bits of %tid.x give every thread its own
	// class, more than maxRoles, so roles split by warp.
	var bits strings.Builder
	for i := range 7 {
		fmt.Fprintf(&bits, "and.b32 %%r%d, %%r1, %d;\n    setp.ne.s32 %%p%d, %%r%d, 0;\n    @%%p%d bra bit%d;\nbit%d:\n    ",
			16+i, 1<<i, 8+i, 16+i, 8+i, i, i)
	}
	manyRoles := bits.String() + warpRoles

	const (
		arrive  = "an mbarrier.arrive"
		dealloc = "tcgen05.dealloc"
		exit    = "an exit"
	)
	for _, tt := range []struct {
		name, target, roles, send, wait, recv string
		// reach names the release a skipped commit reaches, and at
		// locates it; reach is empty for no finding.
		reach, at string
	}{
		{"skipped-commit", "sm_100a", warpRoles, handoff, full, skip, arrive, "_, [%r7]"},
		{"lane-roles", "sm_100a", laneRoles, handoff, full, skip, arrive, "_, [%r7]"},
		{"sm103", "sm_103a", warpRoles, handoff, full, skip, arrive, "_, [%r7]"},
		{"exit", "sm_100a", warpRoles, handoff, full, skipToExit, exit, "ret;"},
		{"dealloc", "sm_100a", warpRoles, handoff, full, skipToDealloc, dealloc, "%r9, 256"},
		{"many-roles", "sm_100a", manyRoles, handoff, full, skip, arrive, "_, [%r7]"},
		{"copy-commits", "sm_100a", warpRoles, commit, full, skip, "", ""},
		{"release-commits", "sm_100a", warpRoles, handoff, full, commitRelease, "", ""},
		{"commit-every-path", "sm_100a", warpRoles, handoff, full, once, "", ""},
		{"other-barrier", "sm_100a", warpRoles, handoff, other, skip, "", ""},
		{"consumer-never-commits", "sm_100a", warpRoles, handoffLater, full, noCommit, "", ""},
		{"leader-commits", "sm_100a", warpRoles, handoff, full, leaderCommits, "", ""},
		{"roles-from-data", "sm_100a", dataRoles, handoff, full, skip, "", ""},
		{"hopper", "sm_90a", warpRoles, handoff, full, skip, "", ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			src := fmt.Sprintf(kernel, tt.target, tt.roles, tt.send, tt.wait, tt.recv)
			findings, err := CheckPTX([]byte(src))
			if err != nil {
				t.Fatal(err)
			}
			line := func(text string) int { return 1 + strings.Count(src[:strings.Index(src, text)], "\n") }
			cp := line("tcgen05.cp")
			var got []PTXFinding
			for _, f := range findings {
				if f.Rule == ruleCommit {
					got = append(got, f)
				}
			}
			if tt.reach == "" {
				if len(got) != 0 {
					t.Errorf("got %+v, want no %s finding", got, ruleCommit)
				}
				return
			}
			// The receiving role is warp 1, whole.
			want := fmt.Sprintf("(warp 1) a path reaches %s at line %d ", tt.reach, line(tt.at))
			if tt.roles == laneRoles {
				want = fmt.Sprintf(" a path reaches %s at line %d ", tt.reach, line(tt.at))
			}
			if len(got) != 1 || got[0].Line != cp || got[0].Function != "pipeline" || !strings.Contains(got[0].Message, want) {
				t.Errorf("got %+v, want one %s finding at the tcgen05.cp on line %d with %q", got, ruleCommit, cp, want)
			}
		})
	}
}
