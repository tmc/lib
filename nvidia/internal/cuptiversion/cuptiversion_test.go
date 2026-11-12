package cuptiversion

import (
	"fmt"
	"testing"
)

var qualified = []uint32{24, 26, 28, 130001, 130101, 130202, 130301, 130400}

func TestLayout(t *testing.T) {
	tests := []struct {
		v      uint32
		want   uint32
		wantOK bool
	}{
		{24, 24, true},
		{130400, 130400, true},
		{130401, 130400, true}, // newer patch
		{130500, 130400, true}, // newer minor
		{139999, 130400, true},
		{130201, 130101, true}, // between qualified releases
		{130200, 130101, true}, // never reported by a measured library
		{130100, 130001, true},
		{25, 24, true},
		{29, 28, true},
		{0, 0, false},
		{20, 0, false},     // CUDA 12.2, older than any qualified
		{130000, 0, false}, // older than any qualified 13.x
		{120000, 0, false}, // not a CUDA 12 numbering CUPTI uses
		{140000, 0, false}, // new major
	}
	for _, tt := range tests {
		got, ok := layout(tt.v, qualified...)
		if got != tt.want || ok != tt.wantOK {
			t.Errorf("layout(%d) = %d, %v; want %d, %v", tt.v, got, ok, tt.want, tt.wantOK)
		}
	}
}

func TestAdmittedLayout(t *testing.T) {
	for _, v := range []uint32{24, 26, 28, 130001, 130101, 130202, 130301, 130400, 130401} {
		want := v
		if v == 130401 {
			want = 130400
		}
		got, ok := admittedLayout(v, qualified...)
		if !ok || got != want {
			t.Fatalf("%d: %d %v", v, got, ok)
		}
	}
	for _, v := range []uint32{0, 20, 25, 27, 29, 999, 120901, 130000, 130002, 130003, 130100, 130201, 130300, 130402, 130500, 139999, 140000} {
		if got, ok := admittedLayout(v, qualified...); ok || got != 0 {
			t.Fatalf("admitted %d", v)
		}
	}
	if _, ok := admittedLayout(130401, 130301); ok {
		t.Fatal("alias without target")
	}
}

func ExampleAdmitted() {
	layout, ok := Admitted(130401, PCSampling)
	fmt.Println(layout, ok)
	_, ok = Admitted(28, PCSampling)
	fmt.Println(ok)
	layout, ok = Compatible(130500, Callback)
	fmt.Println(layout, ok)
	// Output:
	// 130400 true
	// false
	// 130400 true
}

// TestTable checks the table's own invariants: rows are strictly increasing,
// every row admits something, and collection is admitted only where the
// query structs of the same header are.
func TestTable(t *testing.T) {
	var prev uint32
	for _, r := range table {
		if r.version <= prev {
			t.Errorf("row %d does not follow %d", r.version, prev)
		}
		prev = r.version
		if r.surfaces == 0 {
			t.Errorf("row %d admits nothing", r.version)
		}
		if r.surfaces&PCSampling != 0 && r.surfaces&PCSamplingQuery == 0 {
			t.Errorf("row %d admits PC-sampling collection without its query structs", r.version)
		}
	}
}

func TestSurfaces(t *testing.T) {
	for _, tt := range []struct {
		v                uint32
		s                Surface
		admitted, compat uint32
	}{
		{130500, PCSamplingQuery, 130500, 130500},
		{130500, PCSampling, 130500, 130500},
		{130500, Callback, 0, 130400},
		{130500, Checkpoint, 0, 130400},
		{130401, PCSampling, 130400, 130400},
		{28, PCSampling, 0, 0},
		{28, PCSamplingQuery, 28, 28},
		{27, PCSamplingQuery, 0, 26},
		{27, RangeProfiler, 27, 27},
		{27, Checkpoint, 0, 26},
		{130600, PCSampling, 0, 130500},
		{140000, RangeProfiler, 0, 0},
		{130400, PCSampling | Callback, 130400, 130400},
		{130500, PCSampling | Callback, 0, 130400},
	} {
		if got, ok := Admitted(tt.v, tt.s); got != tt.admitted || ok != (tt.admitted != 0) {
			t.Errorf("Admitted(%d, %b) = %d, %v; want %d", tt.v, tt.s, got, ok, tt.admitted)
		}
		if got, ok := Compatible(tt.v, tt.s); got != tt.compat || ok != (tt.compat != 0) {
			t.Errorf("Compatible(%d, %b) = %d, %v; want %d", tt.v, tt.s, got, ok, tt.compat)
		}
	}
}

func TestAdmittedLayoutOrder(t *testing.T) {
	for _, rows := range [][]uint32{{130400, 24, 130001, 24}, {24, 130001, 24, 130400}} {
		if got, ok := admittedLayout(130401, rows...); !ok || got != 130400 {
			t.Fatalf("alias=%d,%v", got, ok)
		}
		if got, ok := admittedLayout(24, rows...); !ok || got != 24 {
			t.Fatalf("exact=%d,%v", got, ok)
		}
	}
}
