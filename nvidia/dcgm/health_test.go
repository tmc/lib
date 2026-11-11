package dcgm

import (
	"math"
	"testing"
)

// TestHealthIncidentsHostileCount checks that a count larger than the
// incident array truncates instead of panicking, and that the result is a
// copy rather than a view of the response.
func TestHealthIncidentsHostileCount(t *testing.T) {
	r := new(HealthResponse)
	r.IncidentCount = math.MaxUint32
	r.Incidents[len(r.Incidents)-1].Error.Code = 7
	got := r.incidents()
	if len(got) != len(r.Incidents) || got[len(got)-1].Error.Code != 7 {
		t.Fatalf("incidents() = %d entries, want %d ending in the last one", len(got), len(r.Incidents))
	}

	for _, n := range []uint32{0, 2} {
		r.IncidentCount = n
		if got := r.incidents(); len(got) != int(n) {
			t.Fatalf("incidents() with count %d = %d entries", n, len(got))
		}
	}

	r.IncidentCount = 2
	got = r.incidents()
	r.Incidents[0].Error.Code = 99
	if got[0].Error.Code == 99 {
		t.Error("incidents() aliases the response; want a copy")
	}
}
