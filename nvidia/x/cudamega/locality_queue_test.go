package cudamega

import (
	"errors"
	"slices"
	"strings"
	"testing"
)

func TestPlanLocalityQueues(t *testing.T) {
	tests := []struct {
		name       string
		domains    int
		home       []int
		wantStarts []uint32
		wantItems  []uint32
		wantErr    string
	}{
		{name: "empty", domains: 2, wantStarts: []uint32{0, 0, 0}, wantItems: []uint32{}},
		{name: "by domain, in order", domains: 2, home: []int{1, 0, 1, 0, 0}, wantStarts: []uint32{0, 3, 5}, wantItems: []uint32{1, 3, 4, 0, 2}},
		{name: "floating items fill the shortest", domains: 3, home: []int{0, 0, -1, 1, -1, -1}, wantStarts: []uint32{0, 2, 4, 6}, wantItems: []uint32{0, 1, 3, 4, 2, 5}},
		{name: "one domain", domains: 1, home: []int{0, -1, 0}, wantStarts: []uint32{0, 3}, wantItems: []uint32{0, 2, 1}},
		{name: "no domains", domains: 0, wantErr: "0 locality domains"},
		{name: "domain out of range", domains: 2, home: []int{0, 2}, wantErr: "item 1 in domain 2 of 2"},
		{name: "negative domain", domains: 2, home: []int{-2}, wantErr: "item 0 in domain -2"},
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
			if q.Domains != tt.domains || !q.Steal || q.StealFlag() != 1 || len(q.Heads()) != tt.domains {
				t.Errorf("PlanLocalityQueues() = %+v, want %d domains with steal", q, tt.domains)
			}
		})
	}
}

func TestCheckClaims(t *testing.T) {
	// Items 0 and 1 in domain 0, item 2 in domain 1.
	q, err := PlanLocalityQueues(2, []int{0, 0, 1}, false)
	if err != nil {
		t.Fatal(err)
	}
	steal := q
	steal.Steal = true
	tests := []struct {
		name                  string
		q                     LocalityQueues
		hits, from, claimer   []uint32
		wantLocal, wantStolen int
		wantErr               string
		wantIs                error
	}{
		{name: "all local", q: q, hits: []uint32{1, 1, 1}, from: []uint32{0, 0, 1}, claimer: []uint32{0, 0, 1}, wantLocal: 3},
		{name: "folded claimer is local", q: q, hits: []uint32{1, 1, 1}, from: []uint32{0, 0, 1}, claimer: []uint32{2, 4, 3}, wantLocal: 3},
		{name: "stolen", q: steal, hits: []uint32{1, 1, 1}, from: []uint32{0, 0, 1}, claimer: []uint32{0, 0, 0}, wantLocal: 2, wantStolen: 1},
		{name: "stolen without steal", q: q, hits: []uint32{1, 1, 1}, from: []uint32{0, 0, 1}, claimer: []uint32{0, 0, 0}, wantErr: "without stealing"},
		{name: "twice", q: q, hits: []uint32{1, 2, 1}, from: []uint32{0, 0, 1}, claimer: []uint32{0, 0, 1}, wantErr: "item 1 claimed 2 times"},
		{name: "wrong queue", q: q, hits: []uint32{1, 1, 1}, from: []uint32{0, 1, 1}, claimer: []uint32{0, 0, 1}, wantErr: "item 1 of domain 0 claimed from queue 1"},
		{name: "unclaimed", q: q, hits: []uint32{1, 1, 0}, from: []uint32{0, 0, 9}, claimer: []uint32{0, 0, 9}, wantLocal: 2, wantErr: "1 of 3, first 2", wantIs: ErrUnclaimed},
		{name: "short records", q: q, hits: []uint32{1, 1}, from: []uint32{0, 0, 1}, claimer: []uint32{0, 0, 1}, wantErr: "want 3"},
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
			if c.Local != tt.wantLocal || c.Stolen != tt.wantStolen {
				t.Errorf("CheckClaims() = %+v, want %d local, %d stolen", c, tt.wantLocal, tt.wantStolen)
			}
		})
	}
}
