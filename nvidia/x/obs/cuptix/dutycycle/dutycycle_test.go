package dutycycle

import (
	"errors"
	"strings"
	"testing"
	"time"
)

var fractions = []float64{1, 0.75, 0.5, 0.25, 0}

// readings returns a point per fraction with measured value f(set).
func readings(f func(float64) float64) []Point {
	var out []Point
	for _, s := range fractions {
		out = append(out, Point{Set: s, Measured: f(s)})
	}
	return out
}

func TestCheck(t *testing.T) {
	for _, tt := range []struct {
		name     string
		points   []Point
		idle     float64
		tracking bool // want ErrNotTracking
		setup    string
	}{
		{"tracking", readings(func(s float64) float64 { return 62 * s }), 0.1, false, ""},
		{"tracking with offset inside tolerance", readings(func(s float64) float64 { return 40*s + 2 }), 0.5, false, ""},
		// A counter that reports how long the range was open reads the
		// same at every fraction.
		{"range-open time", readings(func(float64) float64 { return 100 }), 0, true, ""},
		// Occupancy reads near full while warps sleep.
		{"residency", readings(func(s float64) float64 { return 95 + 5*s }), 0, true, ""},
		{"stuck at zero", readings(func(float64) float64 { return 0 }), 0, true, ""},
		{"inverted", readings(func(s float64) float64 { return 100*(1-s) + 1 }), 0, true, ""},
		{"saturates early", readings(func(s float64) float64 { return 100 * min(1, 2*s) }), 0, true, ""},
		// A counter that reads activity with nothing resident.
		{"idle reads busy", readings(func(s float64) float64 { return 100 * s }), 30, true, ""},
		{"idle negative", readings(func(s float64) float64 { return 100 * s }), -30, true, ""},
		{"no full point", []Point{{0.5, 50}, {0, 0}}, 0, false, "no point at fraction 1"},
		{"no low point", []Point{{1, 100}, {0.75, 75}}, 0, false, "no point at or below"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			err := Check(tt.points, tt.idle, DefaultTolerance)
			switch {
			case tt.setup != "":
				if err == nil || errors.Is(err, ErrNotTracking) || !strings.Contains(err.Error(), tt.setup) {
					t.Fatalf("Check = %v, want setup error %q", err, tt.setup)
				}
			case tt.tracking:
				if !errors.Is(err, ErrNotTracking) {
					t.Fatalf("Check = %v, want ErrNotTracking", err)
				}
			case err != nil:
				t.Fatalf("Check = %v, want nil", err)
			}
		})
	}
}

func TestSchedule(t *testing.T) {
	for _, tt := range []struct {
		s  Schedule
		ok bool
	}{
		{Schedule{Window: 500 * time.Millisecond, Period: 20 * time.Microsecond, Busy: 5 * time.Microsecond}, true},
		{Schedule{Window: 500 * time.Millisecond, Period: 20 * time.Microsecond}, true},
		{Schedule{Window: 500 * time.Millisecond, Period: 20 * time.Microsecond, Busy: 20 * time.Microsecond}, true},
		{Schedule{Window: 500 * time.Millisecond, Period: time.Microsecond, Busy: 0}, false},
		{Schedule{Window: 500 * time.Millisecond, Period: 20 * time.Microsecond, Busy: 21 * time.Microsecond}, false},
		{Schedule{Window: 10 * time.Millisecond, Period: 20 * time.Microsecond}, false},
	} {
		if err := tt.s.Validate(); (err == nil) != tt.ok {
			t.Errorf("%+v: Validate = %v, want ok %v", tt.s, err, tt.ok)
		}
	}
	ss, err := Schedules(500*time.Millisecond, 20*time.Microsecond, fractions...)
	if err != nil {
		t.Fatal(err)
	}
	for i, s := range ss {
		if s.Fraction() != fractions[i] {
			t.Errorf("schedule %d: fraction %v, want %v", i, s.Fraction(), fractions[i])
		}
	}
	if _, err := Schedules(time.Second, 20*time.Microsecond, 1.5); err == nil {
		t.Error("Schedules accepted fraction 1.5")
	}
}

func TestMean(t *testing.T) {
	samples := []Interval{
		{0, 10, 100},  // before the window
		{10, 20, 4},   // inside
		{20, 30, 6},   // inside
		{25, 35, 999}, // straddles the end
		{30, 30, 999}, // empty
	}
	m, n, err := Mean(samples, 10, 32)
	if err != nil || m != 5 || n != 2 {
		t.Fatalf("Mean = %v, %d, %v, want 5, 2", m, n, err)
	}
	if _, _, err := Mean(samples, 100, 200); err == nil {
		t.Fatal("Mean of no samples succeeded")
	}
}
