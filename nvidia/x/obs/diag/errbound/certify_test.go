package errbound

import (
	"math"
	"testing"
)

func TestCertifyBoundary(t *testing.T) {
	const err = 0.5
	edge := err * slack
	tests := []struct {
		name                string
		got, ref, bound     float64
		certified, violates int
		wantErr             bool
	}{
		{"at err·slack", edge, 0, err, 1, 0, false},
		{"just past err·slack", math.Nextafter(edge, math.Inf(1)), 0, err, 1, 1, false},
		{"nan got", math.NaN(), 1, err, 1, 1, false},
		{"inf got", math.Inf(1), 1, err, 1, 1, false},
		{"+inf bound", 99, 1, math.Inf(1), 0, 0, false},
		{"zero bound exact", 1, 1, 0, 1, 0, false},
		{"nan bound", 1, 1, math.NaN(), 0, 0, true},
		{"negative bound", 1, 1, -0.5, 0, 0, true},
		{"-inf bound", 1, 1, math.Inf(-1), 0, 0, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// A second, exact element keeps the bounds certifiable when the
			// first is uncertified.
			b := &Bounds{Ref: [][]float64{{tt.ref, 1}}, Err: [][]float64{{tt.bound, 0}}, MaxLooseness: 1}
			c, err := b.Certify([][]float64{{tt.got, 1}})
			if tt.wantErr {
				if err == nil {
					t.Fatalf("Certify accepted bound %v", tt.bound)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if c.Certified != tt.certified+1 || c.Violations != tt.violates {
				t.Errorf("certified %d violations %d, want %d and %d", c.Certified, c.Violations, tt.certified+1, tt.violates)
			}
		})
	}
}
