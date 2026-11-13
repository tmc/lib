package cudamega

import (
	"errors"
	"slices"
	"strings"
	"testing"
)

func TestPlanLocalityQueues(t *testing.T) {
	const any, best = AnyDomain, BestEffort
	tests := []struct {
		name       string
		domains    int
		home       []int
		wantStarts []uint32
		wantItems  []uint32
		wantErr    string
	}{
		{name: "empty", domains: 2, wantStarts: []uint32{0, 0, 0, 0}, wantItems: []uint32{}},
		{name: "by domain, in order", domains: 2, home: []int{1, 0, 1, 0, 0}, wantStarts: []uint32{0, 3, 5, 5}, wantItems: []uint32{1, 3, 4, 0, 2}},
		{name: "any domain fills the shortest", domains: 3, home: []int{0, 0, any, 1, any, any}, wantStarts: []uint32{0, 2, 4, 6, 6}, wantItems: []uint32{0, 1, 3, 4, 2, 5}},
		{name: "best effort last", domains: 2, home: []int{best, 1, best, 0}, wantStarts: []uint32{0, 1, 2, 4}, wantItems: []uint32{3, 1, 0, 2}},
		{name: "best effort does not count as short", domains: 2, home: []int{best, best, 0, any}, wantStarts: []uint32{0, 1, 2, 4}, wantItems: []uint32{2, 3, 0, 1}},
		{name: "one domain", domains: 1, home: []int{0, any, 0}, wantStarts: []uint32{0, 3, 3}, wantItems: []uint32{0, 2, 1}},
		{name: "no domains", domains: 0, wantErr: "0 locality domains"},
		{name: "domain out of range", domains: 2, home: []int{0, 2}, wantErr: "item 1 in domain 2 of 2"},
		{name: "unknown negative home", domains: 2, home: []int{-3}, wantErr: "item 0 in domain -3"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			q, err := PlanLocalityQueues(tt.domains, tt.home, true)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("PlanLocalityQueues() error = %v, want one containing %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(q.Starts, tt.wantStarts) || !slices.Equal(q.Items, tt.wantItems) {
				t.Errorf("PlanLocalityQueues() = starts %v items %v, want %v %v", q.Starts, q.Items, tt.wantStarts, tt.wantItems)
			}
			if q.Domains != tt.domains || !q.Steal || q.StealFlag() != 1 || len(q.Heads()) != tt.domains+1 {
				t.Errorf("PlanLocalityQueues() = %+v, want %d domains with steal", q, tt.domains)
			}
		})
	}
}

func TestCheckClaims(t *testing.T) {
	// Items 0 and 1 in domain 0, item 2 in domain 1, item 3 best effort.
	q, err := PlanLocalityQueues(2, []int{0, 0, 1, BestEffort}, false)
	if err != nil {
		t.Fatal(err)
	}
	steal := q
	steal.Steal = true
	const s = LocalitySupplemental
	tests := []struct {
		name                string
		q                   LocalityQueues
		hits, from, claimer []uint32
		want                LocalityClaims
		wantErr             string
		wantIs              error
	}{
		{name: "all local", q: q, hits: []uint32{1, 1, 1, 1}, from: []uint32{0, 0, 1, 2}, claimer: []uint32{0, 0, 1, s}, want: LocalityClaims{Local: 3, BestEffort: 1, BestEffortSupplemental: 1}},
		{name: "best effort on a stable SM", q: q, hits: []uint32{1, 1, 1, 1}, from: []uint32{0, 0, 1, 2}, claimer: []uint32{0, 0, 1, 1}, want: LocalityClaims{Local: 3, BestEffort: 1}},
		{name: "folded claimer is local", q: q, hits: []uint32{1, 1, 1, 1}, from: []uint32{0, 0, 1, 2}, claimer: []uint32{2, 4, 3, 0}, want: LocalityClaims{Local: 3, BestEffort: 1}},
		{name: "stolen", q: steal, hits: []uint32{1, 1, 1, 1}, from: []uint32{0, 0, 1, 2}, claimer: []uint32{0, 0, 0, 0}, want: LocalityClaims{Local: 2, Stolen: 1, BestEffort: 1}},
		{name: "supplemental takes guaranteed work", q: steal, hits: []uint32{1, 1, 1, 1}, from: []uint32{0, 0, 1, 2}, claimer: []uint32{0, s, 1, s}, want: LocalityClaims{Local: 2, Stolen: 1, BestEffort: 1, BestEffortSupplemental: 1}},
		{name: "stolen without steal", q: q, hits: []uint32{1, 1, 1, 1}, from: []uint32{0, 0, 1, 2}, claimer: []uint32{0, 0, 0, 0}, wantErr: "without stealing"},
		{name: "supplemental without steal", q: q, hits: []uint32{1, 1, 1, 1}, from: []uint32{0, 0, 1, 2}, claimer: []uint32{0, s, 1, 0}, wantErr: "place 0x80000000 without stealing"},
		{name: "twice", q: q, hits: []uint32{1, 2, 1, 1}, from: []uint32{0, 0, 1, 2}, claimer: []uint32{0, 0, 1, 0}, wantErr: "item 1 claimed 2 times"},
		{name: "wrong queue", q: q, hits: []uint32{1, 1, 1, 1}, from: []uint32{0, 1, 1, 2}, claimer: []uint32{0, 0, 1, 0}, wantErr: "item 1 of queue 0 claimed from queue 1"},
		{name: "best effort from a domain queue", q: q, hits: []uint32{1, 1, 1, 1}, from: []uint32{0, 0, 1, 1}, claimer: []uint32{0, 0, 1, 0}, wantErr: "item 3 of queue 2 claimed from queue 1"},
		{name: "unclaimed", q: q, hits: []uint32{1, 1, 0, 1}, from: []uint32{0, 0, 9, 2}, claimer: []uint32{0, 0, 9, 0}, want: LocalityClaims{Local: 2, BestEffort: 1}, wantErr: "1 of 4, first 2", wantIs: ErrUnclaimed},
		{name: "short records", q: q, hits: []uint32{1, 1}, from: []uint32{0, 0, 1, 2}, claimer: []uint32{0, 0, 1, 0}, wantErr: "want 4"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c, err := tt.q.CheckClaims(tt.hits, tt.from, tt.claimer)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("CheckClaims() error = %v, want one containing %q", err, tt.wantErr)
				}
				if tt.wantIs != nil && !errors.Is(err, tt.wantIs) {
					t.Errorf("CheckClaims() error = %v, want one wrapping %v", err, tt.wantIs)
				}
			} else if err != nil {
				t.Fatal(err)
			}
			if c != tt.want {
				t.Errorf("CheckClaims() = %+v, want %+v", c, tt.want)
			}
		})
	}
}

func TestEmitLocalitySupplementalBranch(t *testing.T) {
	got, err := EmitLocalitySupplementalBranch("%r1", "%p1", "supplemental_path")
	if err != nil {
		t.Fatal(err)
	}
	want := "mov.u32 %r1, %locality_domain_supplemental_sm;\nsetp.eq.u32 %p1, %r1, 1;\n@%p1 bra supplemental_path;"
	if got != want {
		t.Errorf("EmitLocalitySupplementalBranch() =\n%s\nwant\n%s", got, want)
	}
	for _, args := range [][3]string{{"", "%p1", "l"}, {"%r1", " ", "l"}, {"%r1", "%p1", ""}} {
		if _, err := EmitLocalitySupplementalBranch(args[0], args[1], args[2]); err == nil {
			t.Errorf("EmitLocalitySupplementalBranch(%q) succeeded, want an error", args)
		}
	}
}
