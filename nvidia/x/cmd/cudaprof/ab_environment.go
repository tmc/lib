package main

import (
	"errors"
	"os"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

// An armObserver watches the device around one arm of an A/B.
// *telemetry.ArmObserver implements it.
type armObserver interface {
	Now() int64
	Start(arm string) error
	Finish(start, end int64) telemetry.ArmCheck
	Clocks(c *telemetry.ArmCheck, start, end int64)
	Close() error
}

// abMonotonicClock stamps the observer's clock samples on CLOCK_MONOTONIC,
// the clock the agent stamps a capture's range edges with, so an arm's
// phase window selects the samples taken during it. telemetry.RealClock
// counts from process start and would select none.
type abMonotonicClock struct{}

func (abMonotonicClock) NowMonotonic() int64 {
	ns, _ := monotonicNanos()
	return int64(ns)
}

func (abMonotonicClock) NowUnix() int64 { return time.Now().UnixNano() }

// openABObserver opens the observer for the device at NVML index. This
// process's descendants, the captures and their targets, are the A/B's own.
//
// At this period the ring holds about 54 minutes. An arm's clocks are read
// once every capture has finished, so a longer A/B has lost its first arm's
// samples and that arm reads unchecked.
func openABObserver(index uint32) (armObserver, error) {
	if _, ok := monotonicNanos(); !ok {
		return nil, errors.New("no CLOCK_MONOTONIC on this platform")
	}
	cfg := telemetry.MonitorConfig{Period: 50 * time.Millisecond, Capacity: 1 << 16, Clock: abMonotonicClock{}}
	o, err := telemetry.OpenArmObserver(index, cfg, telemetry.OwnedBy(os.DirFS("/proc"), os.Getpid()))
	if err != nil {
		return nil, err
	}
	return o, nil
}

// finishArm returns the device evidence for the arm obs was started for.
// Its clock part is unread until the arm's window is known. With no
// observer, the whole of it is unread for the reason the observer did not
// open.
func finishArm(obs armObserver, openErr error, arm string) *telemetry.ArmCheck {
	if obs == nil {
		return &telemetry.ArmCheck{Arm: arm, Unread: []string{"observer: " + openErr.Error()}}
	}
	c := obs.Finish(0, 0)
	return &c
}

// judgeABEnvironment reads each run's clocks over its capture's phase
// window and judges the runs together. A run whose window is not a phase
// has no window on the observer's clock, and its clocks stay unread.
func judgeABEnvironment(obs armObserver, runs []*abRun, tolerance float64) *telemetry.Environment {
	var checks []telemetry.ArmCheck
	for _, r := range runs {
		if r.env == nil {
			continue
		}
		if obs != nil && r.phase {
			obs.Clocks(r.env, r.phaseStart, r.phaseStop)
		}
		checks = append(checks, *r.env)
	}
	env := telemetry.JudgeArms(checks, tolerance)
	return &env
}

// reasonTexts returns the text of each of env's reasons.
func reasonTexts(env *telemetry.Environment) []string {
	texts := make([]string, len(env.Reasons))
	for i, r := range env.Reasons {
		texts[i] = r.Text
	}
	return texts
}
