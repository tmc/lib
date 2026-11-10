package hoststate

import (
	"errors"
	"fmt"
	"runtime"
	"testing"
	"time"
)

// A State is one sample of the host.
type State struct {
	Time       time.Time `json:"time"`
	GOOS       string    `json:"goos"`
	GOARCH     string    `json:"goarch"`
	CPUs       int       `json:"cpus"`
	GOMAXPROCS int       `json:"gomaxprocs"`
	CPUModel   string    `json:"cpu_model,omitempty"`
	Load1      float64   `json:"load1"`
	Load5      float64   `json:"load5"`
	Load15     float64   `json:"load15"`
	Runnable   int       `json:"runnable"` // runnable threads; -1 where unknown
}

// Sample returns the current state of the host. It returns an error if the
// load averages cannot be read; the other fields are filled in regardless.
func Sample() (State, error) {
	s := State{
		Time:       time.Now(),
		GOOS:       runtime.GOOS,
		GOARCH:     runtime.GOARCH,
		CPUs:       runtime.NumCPU(),
		GOMAXPROCS: runtime.GOMAXPROCS(0),
		CPUModel:   cpuModel(),
		Runnable:   -1,
	}
	err := readLoad(&s)
	if err != nil {
		err = fmt.Errorf("sample host load: %w", err)
	}
	return s, err
}

// Busy returns an error naming the host's state if its one-minute load per
// CPU, or its runnable threads per CPU where known, exceeds maxLoadPerCPU.
func (s State) Busy(maxLoadPerCPU float64) error {
	if s.CPUs <= 0 {
		return errors.New("host has no CPU count")
	}
	n := float64(s.CPUs)
	if s.Load1/n > maxLoadPerCPU {
		return fmt.Errorf("host busy: load %.2f on %d CPUs is %.2f per CPU, above %.2f (%v)", s.Load1, s.CPUs, s.Load1/n, maxLoadPerCPU, s)
	}
	if s.Runnable >= 0 && float64(s.Runnable)/n > maxLoadPerCPU {
		return fmt.Errorf("host busy: %d runnable threads on %d CPUs, above %.2f per CPU (%v)", s.Runnable, s.CPUs, maxLoadPerCPU, s)
	}
	return nil
}

func (s State) String() string {
	return fmt.Sprintf("%s/%s %d CPUs %q GOMAXPROCS=%d load %.2f %.2f %.2f runnable %d",
		s.GOOS, s.GOARCH, s.CPUs, s.CPUModel, s.GOMAXPROCS, s.Load1, s.Load5, s.Load15, s.Runnable)
}

// RequireQuiet samples the host, logs its state, and fails tb if the host
// is busy by [State.Busy] or its load cannot be read. It returns the
// sample so the caller can record it with its result.
func RequireQuiet(tb testing.TB, maxLoadPerCPU float64) State {
	tb.Helper()
	return requireQuiet(tb, Sample, maxLoadPerCPU)
}

type fataler interface {
	Helper()
	Logf(format string, args ...any)
	Fatalf(format string, args ...any)
}

func requireQuiet(tb fataler, sample func() (State, error), maxLoadPerCPU float64) State {
	tb.Helper()
	s, err := sample()
	if err != nil {
		tb.Fatalf("hoststate: cannot show the host is quiet: %v", err)
		return s
	}
	tb.Logf("hoststate: %v", s)
	if err := s.Busy(maxLoadPerCPU); err != nil {
		tb.Fatalf("hoststate: %v", err)
	}
	return s
}
