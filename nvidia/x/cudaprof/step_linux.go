//go:build linux

package cudaprof

import "github.com/tmc/lib/nvidia/x/cuptiactivity"

func startPlatformActivitySession(cfg StepConfig) (*cuptiactivity.Session, error) {
	return cuptiactivity.Start(cuptiactivity.Config{
		Kinds:                cfg.Activities,
		BufferBytes:          cfg.BufferBytes,
		MaxBuffers:           cfg.MaxBuffers,
		MaxRecords:           cfg.MaxRecords,
		Firewall:             cfg.Firewall,
		UnfilteredDriverAPIs: cfg.UnfilteredDriverAPIs,
	})
}
