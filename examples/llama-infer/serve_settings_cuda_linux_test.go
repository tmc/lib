//go:build linux && !tpu

package main

import (
	"testing"
)

func TestSettingsWarmShapes(t *testing.T) {
	for _, tiled := range []bool{false, true} {
		next := *defaultServeSettingsSnapshot()
		next.Prefill.BurstPrefillTokens = 2048
		shapes := settingsWarmShapes(&next, tiled, 64)
		found := false
		for _, sh := range shapes {
			if sh.rows > 4096 || sh.outputs > 128 || sh.outputs > sh.rows || sh.singles > sh.rows {
				t.Fatalf("unsafe warm shape %+v", sh)
			}
			if sh.rows == 2048 && sh.tiles == tiled {
				found = true
			}
		}
		if !found {
			t.Fatal("new wide shape was not prepared")
		}
	}
}

func TestUnsupportedServeSettings(t *testing.T) {
	s := &serveStep{}
	next := *defaultServeSettingsSnapshot()
	next.Tracing.RequestsEnabled = true
	if s.validateTracingSettings(&next) == nil {
		t.Fatal("unsupported request tracer accepted")
	}
	next = *defaultServeSettingsSnapshot()
	next.Tracing.BaselineSampleOneInN = 4
	next.Tracing.TailKeepOnError = true
	next.Tracing.TailTTFTThresholdMS = 100
	next.Tracing.TailITLThresholdMS = 20
	next.Tracing.ContinuousEventsPerMinute = 1000
	if err := s.validateTracingSettings(&next); err != nil {
		t.Fatal(err)
	}
}
