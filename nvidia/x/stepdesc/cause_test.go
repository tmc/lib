package stepdesc

import (
	"fmt"
	"strings"
	"testing"
)

// TestAbortCodes pins every cause code. They are written by kernels and
// read back from logs and result bundles, so a renumbering is a format
// change, not a refactor.
func TestAbortCodes(t *testing.T) {
	tests := []struct {
		code uint32
		want uint32
		name string
	}{
		{AbortNone, 0, "none"},
		{AbortHostRequest, 1, "host request"},
		{AbortBadLaunch, 2, "bad launch"},
		{AbortBadExtent, 3, "bad extent"},
		{AbortSpinExhausted, 4, "spin exhausted"},
		{AbortBadCompletion, 5, "bad completion"},
		{AbortStaleCompletion, 6, "stale completion"},
		{AbortDeadline, 7, "deadline"},
		{AbortBadInstruction, 8, "bad instruction"},
		{AbortStaleEpoch, 16, "stale epoch"},
		{AbortBadDescriptor, 17, "bad descriptor"},
		{AbortRankLost, 18, "rank lost"},
		{AbortShutdown, 19, "shutdown"},
		{9, 9, "cause 9"}, {23, 23, "cause 23"},
	}
	for _, tt := range tests {
		if tt.code != tt.want {
			t.Errorf("%s = %d, want %d", tt.name, tt.code, tt.want)
		}
		if got := AbortName(tt.code); got != tt.name {
			t.Errorf("AbortName(%d) = %q, want %q", tt.code, got, tt.name)
		}
	}
	if len(causes) != len(tests)-2 {
		t.Errorf("table has %d names, test pins %d", len(causes), len(tests)-2)
	}
}

// checkRanges reports the first way ranges fails to partition the codes
// from 0 to its last code.
func checkRanges(ranges []CauseRange) error {
	next := uint32(0)
	for _, r := range ranges {
		switch {
		case r.First > r.Last:
			return fmt.Errorf("range %d-%d is empty", r.First, r.Last)
		case r.First < next:
			return fmt.Errorf("range %d-%d overlaps codes below %d", r.First, r.Last, next)
		case r.First > next:
			return fmt.Errorf("codes %d-%d are in no range", next, r.First-1)
		}
		next = r.Last + 1
	}
	if len(ranges) == 0 {
		return fmt.Errorf("no ranges")
	}
	return nil
}

func TestCheckRanges(t *testing.T) {
	tests := []struct {
		name   string
		ranges []CauseRange
		want   string // substring of the error, or "" for none
	}{
		{"partition", []CauseRange{{0, 3, "a"}, {4, 4, ""}, {5, 9, "b"}}, ""},
		{"gap", []CauseRange{{0, 3, "a"}, {5, 9, "b"}}, "codes 4-4 are in no range"},
		{"overlap", []CauseRange{{0, 3, "a"}, {3, 9, "b"}}, "overlaps"},
		{"unsorted", []CauseRange{{4, 9, "b"}, {0, 3, "a"}}, "codes 0-3 are in no range"},
		{"empty range", []CauseRange{{0, 3, "a"}, {5, 4, "b"}}, "is empty"},
		{"not from zero", []CauseRange{{1, 3, "a"}}, "codes 0-0"},
		{"no ranges", nil, "no ranges"},
	}
	for _, tt := range tests {
		err := checkRanges(tt.ranges)
		if tt.want == "" && err != nil || tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)) {
			t.Errorf("%s: checkRanges = %v, want %q", tt.name, err, tt.want)
		}
	}
}

// TestCauseRanges checks that the ranges partition the codes and that
// every named code lies in a claimed range, once, under a unique name.
func TestCauseRanges(t *testing.T) {
	ranges := CauseRanges()
	if err := checkRanges(ranges); err != nil {
		t.Fatal(err)
	}
	owner := func(c uint32) (string, bool) {
		for _, r := range ranges {
			if r.First <= c && c <= r.Last {
				return r.Owner, true
			}
		}
		return "", false
	}
	codes := map[uint32]string{}
	names := map[string]uint32{}
	for _, k := range causes {
		if o, ok := owner(k.code); !ok || o == "" {
			t.Errorf("code %d (%s) is outside every claimed range", k.code, k.name)
		}
		if prev, ok := codes[k.code]; ok {
			t.Errorf("code %d is both %q and %q", k.code, prev, k.name)
		}
		if prev, ok := names[k.name]; ok {
			t.Errorf("name %q is both %d and %d", k.name, prev, k.code)
		}
		codes[k.code], names[k.name] = k.name, k.code
	}
	ranges[0].Owner = "changed"
	if CauseRanges()[0].Owner == "changed" {
		t.Error("CauseRanges returned the table itself")
	}
}

func TestCauseHeader(t *testing.T) {
	h := CauseHeader()
	for _, want := range []string{
		"#ifndef STEPDESC_CAUSES_H\n",
		"#define STEPDESC_ABORT_NONE 0u\n",
		"#define STEPDESC_ABORT_SPIN_EXHAUSTED 4u\n",
		"#define STEPDESC_ABORT_DEADLINE 7u\n",
		"#define STEPDESC_ABORT_SHUTDOWN 19u\n",
		"#endif\n",
	} {
		if !strings.Contains(h, want) {
			t.Errorf("CauseHeader lacks %q", want)
		}
	}
	if n := strings.Count(h, "#define STEPDESC_ABORT_"); n != len(causes) {
		t.Errorf("CauseHeader defines %d codes, table has %d", n, len(causes))
	}
}
