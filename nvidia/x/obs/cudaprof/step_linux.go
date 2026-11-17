//go:build linux

package cudaprof

import (
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

func startPlatformActivitySession(cfg StepConfig) (*cuptix.ActivitySession, error) {
	return cuptix.StartActivity(cuptix.ActivityConfig{
		Kinds:                cfg.Activities,
		BufferBytes:          cfg.BufferBytes,
		MaxBuffers:           cfg.MaxBuffers,
		MaxRecords:           cfg.MaxRecords,
		Firewall:             cfg.Firewall,
		UnfilteredDriverAPIs: cfg.UnfilteredDriverAPIs,
	})
}
