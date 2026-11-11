package cudagraph

import (
	"testing"

	"github.com/tmc/lib/nvidia/driver"
)

func TestCaptureModeForwarded(t *testing.T) {
	for _, mode := range []driver.StreamCaptureMode{driver.StreamCaptureModeGlobal, driver.StreamCaptureModeThreadLocal, driver.StreamCaptureModeRelaxed} {
		t.Run(mode.String(), func(t *testing.T) {
			called := false
			g, err := captureGraphWithMode(nil, func(fn func() error) error { return fn() }, mode,
				func(got driver.StreamCaptureMode) error {
					called = true
					if got != mode {
						t.Fatalf("begin mode = %v, want %v", got, mode)
					}
					return nil
				}, func() (driver.Graph, error) { return 0, nil }, func() {})
			if err != nil || g != nil || !called {
				t.Fatalf("graph=%v error=%v begin called=%v", g, err, called)
			}
		})
	}
}

func TestCaptureModeInvalid(t *testing.T) {
	called := false
	_, err := captureGraphWithMode(nil, func(fn func() error) error { called = true; return fn() }, driver.StreamCaptureMode(99),
		func(driver.StreamCaptureMode) error { called = true; return nil },
		func() (driver.Graph, error) { called = true; return 0, nil }, func() { called = true })
	if err == nil || called {
		t.Fatalf("error=%v driver called=%v", err, called)
	}
}
