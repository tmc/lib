package main

import (
	"errors"
	"fmt"
	"testing"
)

// VerifySleepBracket bounds each stamp's launch turnaround by 40 us of host
// time, which a loaded host can exceed. An attempt in which the host itself
// saw a stamp's launch and synchronize take longer cannot be judged by that
// bound, so TestServeCausalStitchAndClockCalibration retries it with
// firstQuickAttempt; the first attempt within it must verify. In GB10
// package runs the first attempts have taken 41 to 46 us and later ones
// 7 to 12 us; the switch has come as late as the eighth attempt, and some
// runs saw ten slow attempts.
const (
	sleepBracketMaxTurnaroundNs = 40_000
	sleepBracketMaxAttempts     = 100
)

// firstQuickAttempt calls attempt until it reports a launch turnaround
// within sleepBracketMaxTurnaroundNs, at most sleepBracketMaxAttempts times,
// and returns the turnarounds it saw. It fails if attempt does, or if no
// attempt was quick enough.
func firstQuickAttempt(attempt func() (turnaroundNs uint64, err error)) ([]uint64, error) {
	var turnarounds []uint64
	for range sleepBracketMaxAttempts {
		turn, err := attempt()
		if err != nil {
			return turnarounds, fmt.Errorf("execution: %w", err)
		}
		turnarounds = append(turnarounds, turn)
		if turn <= sleepBracketMaxTurnaroundNs {
			return turnarounds, nil
		}
	}
	return turnarounds, fmt.Errorf("no attempt of %d launched and synchronized both stamps within %d ns; turnarounds %v ns",
		sleepBracketMaxAttempts, sleepBracketMaxTurnaroundNs, turnarounds)
}

func TestFirstQuickAttempt(t *testing.T) {
	const slow, fast = 42_000, 7_000
	errStamp := errors.New("stamp failed")
	for _, tt := range []struct {
		name     string
		turns    func(i int) (uint64, error)
		attempts int
		wantErr  bool
	}{
		{"fast at once", func(int) (uint64, error) { return fast, nil }, 1, false},
		{"fast after 8", func(i int) (uint64, error) { return map[bool]uint64{true: slow, false: fast}[i < 8], nil }, 9, false},
		// The failures recorded on the GB10 saw ten slow attempts.
		{"fast after 10", func(i int) (uint64, error) { return map[bool]uint64{true: slow, false: fast}[i < 10], nil }, 11, false},
		{"fast on the last", func(i int) (uint64, error) {
			return map[bool]uint64{true: slow, false: fast}[i < sleepBracketMaxAttempts-1], nil
		}, sleepBracketMaxAttempts, false},
		{"exactly the bound", func(int) (uint64, error) { return sleepBracketMaxTurnaroundNs, nil }, 1, false},
		{"all slow", func(int) (uint64, error) { return slow, nil }, sleepBracketMaxAttempts, true},
		{"one over the bound", func(int) (uint64, error) { return sleepBracketMaxTurnaroundNs + 1, nil }, sleepBracketMaxAttempts, true},
		{"execution error", func(int) (uint64, error) { return 0, errStamp }, 0, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			calls := 0
			turns, err := firstQuickAttempt(func() (uint64, error) {
				calls++
				return tt.turns(calls - 1)
			})
			if (err != nil) != tt.wantErr {
				t.Fatalf("err = %v, want error %v", err, tt.wantErr)
			}
			if len(turns) != tt.attempts || calls != max(tt.attempts, 1) {
				t.Fatalf("%d turnarounds from %d calls, want %d", len(turns), calls, tt.attempts)
			}
			if !tt.wantErr && turns[len(turns)-1] > sleepBracketMaxTurnaroundNs {
				t.Fatalf("accepted turnaround %d over the bound", turns[len(turns)-1])
			}
		})
	}
}
