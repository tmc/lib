package devicetable

import (
	"strings"
	"testing"
)

// TestStatementsRubinConflicts checks that the Rubin HBM4 and NVLink
// disagreements between the product page and the blogs are listed, with
// the recorded figure first.
func TestStatementsRubinConflicts(t *testing.T) {
	p, err := LookupProfile("Rubin")
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		field    string
		recorded Value
		other    float64
	}{
		{"MemoryGBps", p.MemoryGBps, 22000},
		{"NVLinkGBps", p.NVLinkGBps, 3600},
	} {
		s := Statements("Rubin", tc.field)
		if len(s) < 2 || s[0].Source != "[vr]" || s[0].Figure != float64(tc.recorded.Value) {
			t.Fatalf("Statements(Rubin, %s) = %+v, want [vr]'s %d first", tc.field, s, tc.recorded.Value)
		}
		found := false
		for _, o := range s[1:] {
			found = found || o.Figure == tc.other
			if o.Published == "" || o.Fetched == "" || o.Quote == "" {
				t.Errorf("%s: %s lacks a date or quote: %+v", tc.field, o.Source, o)
			}
		}
		if !found {
			t.Errorf("Statements(Rubin, %s) does not list %v", tc.field, tc.other)
		}
		if c := Conflict("Rubin", tc.field); !strings.Contains(c, "priced at [vr]") {
			t.Errorf("Conflict(Rubin, %s) = %q", tc.field, c)
		}
	}
	if c := Conflict("GB200", "MemoryGBps"); c != "" {
		t.Errorf("Conflict(GB200, MemoryGBps) = %q, want none", c)
	}
}
