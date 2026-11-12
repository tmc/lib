package main

import (
	"context"
	"errors"
	"reflect"
	"syscall"
	"testing"
	"time"
)

func TestCaptureProcessOwnership(t *testing.T) {
	for _, mode := range []string{"exit", "cancel", "observe error", "policy error"} {
		t.Run(mode, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			if mode != "exit" {
				cancel()
			}
			reaped := false
			waits := 0
			var signals []syscall.Signal
			ops := captureProcessOps{
				group: true,
				ready: func() (bool, error) {
					if reaped {
						t.Fatal("observed after reap")
					}
					if mode == "observe error" {
						return false, syscall.ECHILD
					}
					return mode == "exit" || len(signals) > 0, nil
				},
				policy: func() error {
					if mode == "policy error" {
						return syscall.EPERM
					}
					return nil
				},
				signal: func(s syscall.Signal) error {
					if reaped {
						t.Fatal("signal after reap")
					}
					signals = append(signals, s)
					return nil
				},
				reap: func() error { waits++; reaped = true; return nil },
			}
			cancelled, waitErr, err := waitCaptureProcess(ctx, time.Millisecond, ops)
			if waitErr != nil {
				t.Fatal(waitErr)
			}
			switch mode {
			case "exit":
				if cancelled || err != nil || waits != 1 || len(signals) != 0 {
					t.Fatalf("natural exit: %v %v %d %v", cancelled, err, waits, signals)
				}
			case "cancel":
				if !cancelled || err != nil || waits != 1 || !reflect.DeepEqual(signals, []syscall.Signal{syscall.SIGTERM, syscall.SIGKILL}) {
					t.Fatalf("cancel: %v %v %d %v", cancelled, err, waits, signals)
				}
			default:
				if err == nil || waits != 0 || len(signals) != 0 {
					t.Fatalf("ownership loss signaled/reaped: %v %d %v", err, waits, signals)
				}
			}
		})
	}
}
func TestCaptureExitObservation(t *testing.T) {
	for _, tt := range []struct {
		pid        int
		code       int32
		ready, bad bool
	}{{0, 0, false, false}, {42, 1, true, false}, {42, 2, true, false}, {42, 3, true, false}, {42, 4, false, false}, {42, 5, false, false}, {42, 6, false, false}, {43, 1, false, true}, {42, 99, false, true}} {
		ready, err := captureExitObservation(42, tt.pid, tt.code)
		if ready != tt.ready || (err != nil) != tt.bad {
			t.Fatalf("%+v: %v %v", tt, ready, err)
		}
	}
}
func TestCaptureProcessWaitError(t *testing.T) {
	want := errors.New("native exit status preserved")
	_, got, err := waitCaptureProcess(context.Background(), time.Millisecond, captureProcessOps{ready: func() (bool, error) { return true, nil }, reap: func() error { return want }})
	if err != nil || got != want {
		t.Fatalf("%v %v", got, err)
	}
}

func TestCaptureSignalFailureKeepsStatus(t *testing.T) {
	for _, fail := range []syscall.Signal{syscall.SIGTERM, syscall.SIGKILL} {
		t.Run(fail.String(), func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			cancel()
			want := errors.New("native exit retained")
			waits := 0
			var signals []syscall.Signal
			cancelled, got, err := waitCaptureProcess(ctx, time.Millisecond, captureProcessOps{
				group: true,
				ready: func() (bool, error) { return true, nil }, policy: func() error { return nil },
				signal: func(sig syscall.Signal) error {
					signals = append(signals, sig)
					if sig == fail {
						return syscall.EPERM
					}
					return nil
				},
				reap: func() error { waits++; return want },
			})
			count := 1
			if fail == syscall.SIGKILL {
				count = 2
			}
			if !cancelled || got != want || err == nil || waits != 1 || len(signals) != count {
				t.Fatalf("lost owned exit: cancelled=%v wait=%v closure=%v waits=%d signals=%v", cancelled, got, err, waits, signals)
			}
		})
	}
}

// TestCaptureProcessLateObserver models a controller that is not running when
// the bound after SIGKILL expires. The child became waitable in the meantime,
// so the last observation, not the expired timer, decides the outcome.
func TestCaptureProcessLateObserver(t *testing.T) {
	for i := range 20 {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		killed, waitable, waits := false, false, 0
		ops := captureProcessOps{
			ready: func() (bool, error) {
				if !killed || waitable {
					return waitable, nil
				}
				// Stay off the processor past the bound and one tick, then
				// report the state from before: both timers have fired by
				// the time waitCaptureProcess looks at them.
				time.Sleep(25 * time.Millisecond)
				waitable = true
				return false, nil
			},
			policy: func() error { return nil },
			signal: func(sig syscall.Signal) error {
				killed = killed || sig == syscall.SIGKILL
				return nil
			},
			reap: func() error { waits++; return nil },
		}
		cancelled, waitErr, err := waitCaptureProcess(ctx, time.Millisecond, ops)
		if !cancelled || waitErr != nil || err != nil || waits != 1 {
			t.Fatalf("run %d: cancelled=%v waitErr=%v err=%v waits=%d, want a reaped child", i, cancelled, waitErr, err, waits)
		}
	}
}

// TestCaptureProcessNeverWaitable keeps the bound: a child that never becomes
// waitable after SIGKILL is reported as unknown closure, without a reap.
func TestCaptureProcessNeverWaitable(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	waits := 0
	ops := captureProcessOps{
		ready:  func() (bool, error) { return false, nil },
		policy: func() error { return nil },
		signal: func(syscall.Signal) error { return nil },
		reap:   func() error { waits++; return nil },
	}
	cancelled, waitErr, err := waitCaptureProcess(ctx, time.Millisecond, ops)
	if !cancelled || waitErr != nil || err == nil || waits != 0 {
		t.Fatalf("cancelled=%v waitErr=%v err=%v waits=%d, want unknown closure", cancelled, waitErr, err, waits)
	}
}

// TestCaptureSignalFailureWaitsForLeader refuses a group signal while the
// leader is not waitable yet, as a group does whose members are all exiting.
// The leader's status is still retained once it can be waited for.
func TestCaptureSignalFailureWaitsForLeader(t *testing.T) {
	for _, fail := range []syscall.Signal{syscall.SIGTERM, syscall.SIGKILL} {
		t.Run(fail.String(), func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			cancel()
			want := errors.New("native exit retained")
			refused, observed, waits := false, 0, 0
			cancelled, got, err := waitCaptureProcess(ctx, time.Millisecond, captureProcessOps{
				group: true,
				ready: func() (bool, error) {
					if !refused {
						return false, nil
					}
					observed++
					return observed > 1, nil
				},
				policy: func() error { return nil },
				signal: func(sig syscall.Signal) error {
					if sig == fail {
						refused = true
						return syscall.EPERM
					}
					return nil
				},
				reap: func() error { waits++; return want },
			})
			if !cancelled || got != want || err == nil || waits != 1 {
				t.Fatalf("lost owned exit: cancelled=%v wait=%v closure=%v waits=%d", cancelled, got, err, waits)
			}
		})
	}
}

// TestCaptureSettle gives a killed child longer than a short grace to become
// waitable: the bound after SIGKILL is the larger of grace and settle.
func TestCaptureSettle(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	var killed time.Time
	waits := 0
	const exits = 60 * time.Millisecond
	cancelled, waitErr, err := waitCaptureProcess(ctx, time.Millisecond, captureProcessOps{
		settle: time.Hour,
		ready:  func() (bool, error) { return !killed.IsZero() && time.Since(killed) >= exits, nil },
		policy: func() error { return nil },
		signal: func(sig syscall.Signal) error {
			if sig == syscall.SIGKILL {
				killed = time.Now()
			}
			return nil
		},
		reap: func() error { waits++; return nil },
	})
	if !cancelled || waitErr != nil || err != nil || waits != 1 {
		t.Fatalf("cancelled=%v waitErr=%v err=%v waits=%d, want a reaped child", cancelled, waitErr, err, waits)
	}
}
