package ptxdrf

import (
	"strings"
	"testing"
)

// orderingTwoPhase: thread 0 writes x twice, publishing each write
// through a phase of full; thread 32 reads x after each phase and
// returns x through empty before the second write.
const orderingTwoPhase = orderingHead + `
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra $L_noinit;
	mbarrier.init.shared::cta.b64 [full], 1;
	mbarrier.init.shared::cta.b64 [empty], 1;
$L_noinit:
	bar.sync 0;
	@%p1 bra $L_reader;
	st.shared.u32 [x], 1;
	FENCE_REL_P0
	mbarrier.arrive.ORDER_P0shared::cta.b64 %rd0, [full];
$L_we:
	mbarrier.try_wait.parity.ORDER_WEshared::cta.b64 %p2, [empty], 0;
	@!%p2 bra $L_we;
	FENCE_ACQ_WE
	st.shared.u32 [x], 2;
	FENCE_REL_P1
	mbarrier.arrive.ORDER_P1shared::cta.b64 %rd0, [full];
	bra.uni $L_done;
$L_reader:
	setp.ne.u32 %p4, %r1, 32;
	@%p4 bra $L_done;
$L_wf0:
	mbarrier.try_wait.parity.ORDER_W0shared::cta.b64 %p3, [full], 0;
	@!%p3 bra $L_wf0;
	FENCE_ACQ_W0
	ld.shared.u32 %r2, [x];
	FENCE_REL_E
	mbarrier.arrive.ORDER_Eshared::cta.b64 %rd1, [empty];
$L_wf1:
	mbarrier.try_wait.parity.ORDER_W1shared::cta.b64 %p5, [full], 1;
	@!%p5 bra $L_wf1;
	FENCE_ACQ_W1
	ld.shared.u32 %r3, [x];
$L_done:
	ret;
}
`

// twoPhase instantiates orderingTwoPhase. Every update and wait is
// relaxed and has its fence, except the sites in strong (default
// semantics, no fence) and in unfenced (relaxed, no fence).
func twoPhase(strong, unfenced string) string {
	r := []string{}
	for _, s := range []struct{ site, fence string }{
		{"P0", "FENCE_REL_P0"}, {"WE", "FENCE_ACQ_WE"}, {"P1", "FENCE_REL_P1"},
		{"W0", "FENCE_ACQ_W0"}, {"E", "FENCE_REL_E"}, {"W1", "FENCE_ACQ_W1"},
	} {
		f := "fence.release.cta;"
		if strings.Contains(s.fence, "ACQ") {
			f = "fence.acquire.cta;"
		}
		switch {
		case strings.Contains(" "+strong+" ", " "+s.site+" "):
			r = append(r, "ORDER_"+s.site, "", s.fence, "// strong")
		case strings.Contains(" "+unfenced+" ", " "+s.site+" "):
			r = append(r, "ORDER_"+s.site, "relaxed.cta.", s.fence, "// unfenced")
		default:
			r = append(r, "ORDER_"+s.site, "relaxed.cta.", s.fence, f)
		}
	}
	return strings.NewReplacer(r...).Replace(orderingTwoPhase)
}

// TestCheckTwoPhase checks relaxed mbarrier updates and waits over two
// phases of one object, made release and acquire patterns by fences
// (PTX 8.8).
func TestCheckTwoPhase(t *testing.T) {
	all := "P0 WE P1 W0 E W1"
	const (
		write1 = "st.shared.u32 [x], 1"
		write2 = "st.shared.u32 [x], 2"
		read1  = "ld.shared.u32 %r2, [x]"
		read2  = "ld.shared.u32 %r3, [x]"
	)
	tests := []struct {
		name            string
		strong, unfence string
		skipW0          bool // thread 32 neither waits for phase 0 nor reads after it
		want            Verdict
		race            [2]string
	}{
		{name: "strong", strong: all, want: Proved},
		{name: "fenced", want: Proved},
		{name: "mixed", strong: "P0 W1", want: Proved},
		// Phase 1's publication needs its own release fence: the
		// phase 0 fence comes before the second write.
		{name: "no_release_p1", unfence: "P1", want: Racy, race: [2]string{write2, read2}},
		{name: "no_acquire_w1", unfence: "W1", want: Racy, race: [2]string{write2, read2}},
		{name: "no_release_p0", unfence: "P0", want: Racy, race: [2]string{write1, read1}},
		{name: "no_acquire_w0", unfence: "W0", want: Racy, race: [2]string{write1, read1}},
		// The read must happen before the second write.
		{name: "no_release_empty", unfence: "E", want: Racy, race: [2]string{read1, write2}},
		{name: "no_acquire_empty", unfence: "WE", want: Racy, race: [2]string{read1, write2}},
		// Phase 1's wait follows a wait that observed phase 0, so it
		// waits for phase 1 even though phase 0's update is relaxed.
		// With no such wait, it may return at once.
		{name: "no_wait_p0", skipW0: true, want: Racy, race: [2]string{write2, read2}},
		{name: "no_wait_p0_strong", strong: all, skipW0: true, want: Racy, race: [2]string{write2, read2}},
		// A strong phase 1 update releases on its own.
		{name: "strong_p1_only", strong: "P1", unfence: "P0", want: Racy, race: [2]string{write1, read1}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			src := twoPhase(tt.strong, tt.unfence)
			if tt.skipW0 {
				i := strings.Index(src, "$L_wf0:")
				j := strings.Index(src, read1+";\n") + len(read1+";\n")
				src = src[:i] + src[j:]
			}
			checkOrdering(t, src, Options{Solver: solver(t)}, tt.want, tt.race)
		})
	}
}

// orderingObserver: thread 0 publishes two writes of x through phases 0
// and 1 of full; thread 33 observes phase 0; thread 32 waits for parity
// 1 and reads x. HANDOFF is what orders thread 33's observation before
// thread 32's wait.
const orderingObserver = orderingHead + `
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra $L_noinit;
	mbarrier.init.shared::cta.b64 [full], 1;
	mbarrier.init.shared::cta.b64 [empty], 1;
$L_noinit:
	bar.sync 0;
	@%p1 bra $L_other;
	st.shared.u32 [x], 1;
	fence.release.cta;
	mbarrier.arrive.relaxed.cta.shared::cta.b64 %rd0, [full];
	st.shared.u32 [x], 2;
	fence.release.cta;
	mbarrier.arrive.relaxed.cta.shared::cta.b64 %rd0, [full];
	bra.uni $L_done;
$L_other:
	setp.ne.u32 %p4, %r1, 33;
	@%p4 bra $L_reader;
$L_w0:
	mbarrier.try_wait.parity.relaxed.cta.shared::cta.b64 %p3, [full], 0;
	@!%p3 bra $L_w0;
	HANDOFF_ARRIVE
	bra.uni $L_done;
$L_reader:
	setp.ne.u32 %p4, %r1, 32;
	@%p4 bra $L_done;
	HANDOFF_WAIT
$L_w1:
	mbarrier.try_wait.parity.relaxed.cta.shared::cta.b64 %p5, [full], 1;
	@!%p5 bra $L_w1;
	fence.acquire.cta;
	ld.shared.u32 %r3, [x];
$L_done:
	ret;
}
`

// TestCheckPhaseObserver checks that another thread's observation of a
// phase counts for a wait only when it happens before the wait.
func TestCheckPhaseObserver(t *testing.T) {
	handoff := strings.NewReplacer(
		"HANDOFF_ARRIVE", "mbarrier.arrive.shared::cta.b64 %rd1, [empty];",
		"HANDOFF_WAIT", "$L_we:\n\tmbarrier.try_wait.parity.shared::cta.b64 %p2, [empty], 0;\n\t@!%p2 bra $L_we;",
	).Replace(orderingObserver)
	none := strings.NewReplacer("HANDOFF_ARRIVE", "", "HANDOFF_WAIT", "").Replace(orderingObserver)
	opt := Options{Solver: solver(t)}
	t.Run("ordered", func(t *testing.T) {
		checkOrdering(t, handoff, opt, Proved, [2]string{})
	})
	// With no happens-before from thread 33 to thread 32, phase 0 may
	// be incomplete when thread 32's parity 1 wait returns at once.
	t.Run("unordered", func(t *testing.T) {
		checkOrdering(t, none, opt, Racy, [2]string{"st.shared.u32 [x], 2", "ld.shared.u32 %r3, [x]"})
	})
}
