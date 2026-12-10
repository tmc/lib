//go:build darwin || linux

package driver

import "testing"

func TestProfilerUnboundWithoutLibrary(t *testing.T) {
	if Loaded() {
		t.Skip("library is loaded")
	}
	if fnProfilerStart != nil || fnProfilerStop != nil {
		t.Fatal("profiler bindings set without a loaded library")
	}
	for i := 0; i < 2; i++ {
		if err := ProfilerStart(); err == nil {
			t.Skip("library available")
		}
	}
}
