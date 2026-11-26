package main

import (
	"errors"
	"testing"
)

func TestServeTPGPUVisSamplerQuarantine(t *testing.T) {
	var s serveTPGPUVisSampler
	if s.quarantined != nil || s.retry() != nil {
		t.Fatal("ordinary serving starts with sampler ownership")
	}
	native := errors.New("CUPTI disable failed")
	calls := 0
	err := s.quarantine(native, func() (bool, error) {
		calls++
		return calls == 2, native
	})
	if !errors.Is(err, errTPGPUVisSamplerQuarantined) || !errors.Is(err, native) {
		t.Fatalf("quarantine lost native cause: %v", err)
	}
	if err := s.retry(); !errors.Is(err, errTPGPUVisSamplerQuarantined) || s.close == nil {
		t.Fatalf("failed retry discarded ownership: %v", err)
	}
	if err := s.retry(); !errors.Is(err, native) || s.close != nil || s.quarantined == nil {
		t.Fatalf("confirmed release should preserve shutdown diagnostic and quarantine: %v", err)
	}
	if err := s.retry(); err != nil || calls != 2 {
		t.Fatalf("released sampler retried native cleanup: calls %d, err %v", calls, err)
	}
}
