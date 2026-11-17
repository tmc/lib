package sass

import (
	"strings"
	"testing"
)

func TestUnavailableReportString(t *testing.T) {
	for _, r := range []OccupancyReport{{Architecture: "sm_90", UnavailableReason: "register allocation absent"}, {Architecture: "sm_90"}, {Architecture: "sm_90", Occupancy: 1, ActiveBlocks: 99, UnavailableReason: "invalid allocation"}} {
		s := r.String()
		if !strings.Contains(s, "unavailable") || strings.Contains(s, "%") || strings.Contains(s, "blocks/SM") || strings.Contains(s, "warps") {
			t.Fatalf("unavailable formatted as numeric model: %s", s)
		}
	}
	r := OccupancyReport{Available: true, Architecture: "sm_90", TheoreticalWarps: 32, MaxWarps: 64, ActiveBlocks: 4, Occupancy: 0.5}
	if !strings.Contains(r.String(), "50.0%") {
		t.Fatal(r.String())
	}
}
