package main

import (
	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

// cuptiMetrics is the metricsBackend that asks the loaded CUPTI.
type cuptiMetrics struct{}

// Version is the loaded CUPTI's version.
func (cuptiMetrics) Version() (uint32, error) { return cupti.GetVersion() }

// Chips lists the chips the loaded CUPTI configures counters for. It
// starts no CUDA: reading the device's own chip name takes a context, and
// creating one in the controller cost every capture 0.41-0.48 s on a GB10
// before the target started.
func (cuptiMetrics) Chips() ([]string, error) {
	if err := cuptix.CheckNsightPerfCoexistence(); err != nil {
		return nil, err
	}
	return cuptix.SupportedChips()
}

// Plan configures the requested metric names for a chip without creating
// a device context. A rejected name is resolved per chip by planChip.
func (cuptiMetrics) Plan(chip string, names []string) (metricsPlan, error) {
	p, err := cuptix.NewPlan(chip, nil, names, 16<<20)
	if err != nil {
		if p != nil {
			_ = p.Close()
		}
		return nil, err
	}
	return p, nil
}
