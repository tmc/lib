package ptxdrf

import (
	"strings"
	"testing"
)

// oneshot replaces orderingPublish's retry loop with a single
// test_wait, and guards the reader's load by its result.
var oneshot = strings.NewReplacer(
	"$L_wf:\n\tmbarrier.try_wait.parity.shared::cta.b64 %p3, [full], 0;\n\t@!%p3 bra $L_wf;\n",
	"\tmbarrier.test_wait.parity.shared::cta.b64 %p3, [full], 0;\n",
	"\tld.shared.u32 %r2, [x];", "\t@%p3 ld.shared.u32 %r2, [x];",
).Replace(orderingPublish)

func TestCheckMbarrierObject(t *testing.T) {
	const arrive = "\tmbarrier.arrive.shared::cta.b64 %rd0, [full];\n"
	const load = "\tld.shared.u32 %r2, [x];\n"
	tests := []struct {
		name     string
		src      string
		old, new string
		want     Verdict
		race     [2]string // for Racy: two line substrings
		fault    string    // for a fault: a substring of its reason
	}{
		// mbarrier.inval must follow every other operation on the
		// object (PTX 9.7.15.16.13).
		{name: "inval_after_arrive_racy", src: orderingPublish,
			old: arrive, new: arrive + "\tmbarrier.inval.shared::cta.b64 [full];\n",
			want: Racy, race: [2]string{"mbarrier.try_wait", "mbarrier.inval"}},
		{name: "inval_after_wait", src: orderingPublish,
			old: load, new: load + "\tmbarrier.inval.shared::cta.b64 [full];\n",
			want: Proved},
		// Arrivals that cannot complete the phase: the wait never
		// returns.
		{name: "count_unmatched", src: orderingPublish,
			old: "[full], 1;", new: "[full], 2;",
			want: Racy, fault: "deadlock"},
		{name: "count_matched", src: orderingPublish,
			old: "[full], 1;", new: "[full], 2;\n\tmbarrier.arrive.shared::cta.b64 %rd0, [full];",
			want: Proved},
		// Re-init of a valid object is undefined (PTX 9.7.15.16.12).
		{name: "reinit_in_use", src: orderingPublish,
			old: arrive, new: arrive + "\tmbarrier.init.shared::cta.b64 [full], 1;\n",
			want: Racy, fault: "initialized again"},
		{name: "reinit_after_inval", src: orderingPublish,
			old: load, new: load + "\tmbarrier.inval.shared::cta.b64 [full];\n\tmbarrier.init.shared::cta.b64 [full], 1;\n",
			want: Unknown},
		// A one-shot test_wait: true acquires the phase, false nothing.
		{name: "oneshot_guarded", src: oneshot, want: Proved},
		{name: "oneshot_unguarded", src: oneshot,
			old: "\t@%p3 ld.shared.u32", new: "\tld.shared.u32",
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},
		{name: "oneshot_relaxed", src: oneshot,
			old: "test_wait.parity.shared::cta", new: "test_wait.parity.relaxed.cta.shared::cta",
			want: Racy, race: [2]string{"st.shared.u32 [x]", "ld.shared.u32 %r2, [x]"}},
		{name: "oneshot_relaxed_fence", src: oneshot,
			old: "test_wait.parity.shared::cta.b64 %p3, [full], 0;\n", new: "test_wait.parity.relaxed.cta.shared::cta.b64 %p3, [full], 0;\n\t@%p3 fence.acquire.cta;\n",
			want: Proved},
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
			rs, err := Check([]byte(src), Options{Solver: solver(t)})
			if err != nil {
				t.Fatal(err)
			}
			r := rs[0]
			if r.Verdict != tt.want {
				t.Fatalf("verdict %v, want %v; races %+v; faults %v; unknown %v", r.Verdict, tt.want, r.Races, r.Faults, r.Unknown)
			}
			if tt.fault != "" {
				for _, f := range r.Faults {
					if strings.Contains(f.Reason, tt.fault) {
						return
					}
				}
				t.Errorf("no fault %q in %v", tt.fault, r.Faults)
				return
			}
			if len(r.Faults) > 0 {
				t.Errorf("faults %v", r.Faults)
			}
			if tt.want == Racy {
				l1, l2 := lineOf(t, src, tt.race[0]), lineOf(t, src, tt.race[1])
				for _, x := range r.Races {
					if x.First.Line == l1 && x.Second.Line == l2 || x.First.Line == l2 && x.Second.Line == l1 {
						return
					}
				}
				t.Errorf("no race between lines %d and %d in %+v", l1, l2, r.Races)
			}
		})
	}
}
