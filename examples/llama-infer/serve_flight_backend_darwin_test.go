//go:build darwin && !tpu

package main

import (
	"strings"
	"testing"
)

func TestFlightUnsupportedBackend(t *testing.T) {
	cfg := Config{FlightRecorder: serveFlightOptions{Dir: t.TempDir()}}
	_, err := newPlatformServingBackend(nil, cfg, 1)
	if err == nil || !strings.Contains(err.Error(), "requires the CUDA bfloat16") {
		t.Fatalf("unsupported flight startup: %v", err)
	}
}
