package main

import (
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuptirange"
	"github.com/tmc/lib/nvidia/x/cuptisass"
)

// cuptiMetrics is the metricsBackend that asks the loaded CUPTI.
type cuptiMetrics struct{}

// Chip opens device 0 long enough to read its chip name and releases it
// before the target starts.
func (cuptiMetrics) Chip() (chip string, err error) {
	if err := cuptirange.CheckNsightPerfCoexistence(); err != nil {
		return "", err
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		return "", err
	}
	defer dev.Close()
	err = dev.WithContext(func() error {
		var e error
		chip, e = cuptisass.DeviceChipName(0)
		return e
	})
	return chip, err
}

// Plan configures names for chip. It needs no device.
func (cuptiMetrics) Plan(chip string, names []string) (metricsPlan, error) {
	p, err := cuptirange.NewPlan(chip, nil, names, 16<<20)
	if err != nil {
		if p != nil {
			_ = p.Close()
		}
		return nil, err
	}
	return p, nil
}
