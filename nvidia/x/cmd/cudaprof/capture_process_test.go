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
