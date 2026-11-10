package hoststate

import (
	"errors"
	"fmt"
	"runtime"
	"strings"
	"testing"
)

func TestBusy(t *testing.T) {
	tests := []struct {
		name string
		s    State
		max  float64
		busy bool
	}{
		{"quiet", State{CPUs: 16, Load1: 4, Runnable: -1}, 0.5, false},
		{"at the bound", State{CPUs: 16, Load1: 8, Runnable: -1}, 0.5, false},
		{"loaded", State{CPUs: 16, Load1: 240, Runnable: -1}, 0.5, true},
		{"runnable threads", State{CPUs: 16, Load1: 1, Runnable: 40}, 0.5, true},
		{"runnable unknown", State{CPUs: 16, Load1: 1, Runnable: -1}, 0.5, false},
		{"no CPU count", State{Runnable: -1}, 0.5, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if err := tt.s.Busy(tt.max); (err != nil) != tt.busy {
				t.Fatalf("Busy = %v, want busy %v", err, tt.busy)
			}
		})
	}
}

func TestParseLoadavg(t *testing.T) {
	var s State
	if err := parseLoadavg(&s, "240.10 200.50 150.25 37/4012 99881\n"); err != nil {
		t.Fatal(err)
	}
	if s.Load1 != 240.10 || s.Load5 != 200.50 || s.Load15 != 150.25 || s.Runnable != 37 {
		t.Fatalf("parsed %+v", s)
	}
	for _, bad := range []string{"", "1 2 3", "1 2 x 3/4 5", "1 2 3 34 5"} {
		if err := parseLoadavg(&State{}, bad); err == nil {
			t.Errorf("parseLoadavg(%q) succeeded", bad)
		}
	}
}

func TestSample(t *testing.T) {
	s, err := Sample()
	if runtime.GOOS != "darwin" && runtime.GOOS != "linux" {
		if err == nil {
			t.Fatal("Sample read a load average on an unsupported system")
		}
		return
	}
	if err != nil {
		t.Fatal(err)
	}
	if s.CPUs <= 0 || s.Load1 < 0 || s.Load1 > float64(s.CPUs)*1000 || s.Time.IsZero() {
		t.Fatalf("implausible sample %v", s)
	}
}

type fakeTB struct {
	log   []string
	fatal string
}

func (f *fakeTB) Helper() {}
func (f *fakeTB) Logf(format string, args ...any) {
	f.log = append(f.log, fmt.Sprintf(format, args...))
}
func (f *fakeTB) Fatalf(format string, args ...any) { f.fatal = fmt.Sprintf(format, args...) }

func TestRequireQuiet(t *testing.T) {
	tests := []struct {
		name  string
		s     State
		err   error
		fatal string // substring; "" means it must not fail
	}{
		{"quiet", State{CPUs: 16, Load1: 2, Runnable: -1}, nil, ""},
		{"busy fails, not skips", State{CPUs: 16, Load1: 240, Runnable: -1}, nil, "host busy: load 240.00"},
		{"unreadable load fails", State{CPUs: 16}, errors.New("no sysctl"), "cannot show the host is quiet"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var tb fakeTB
			requireQuiet(&tb, func() (State, error) { return tt.s, tt.err }, 0.5)
			if tt.fatal == "" && tb.fatal != "" || tt.fatal != "" && !strings.Contains(tb.fatal, tt.fatal) {
				t.Fatalf("Fatalf %q, want %q", tb.fatal, tt.fatal)
			}
			if tt.err == nil && len(tb.log) == 0 {
				t.Fatal("state was not logged")
			}
		})
	}
}
