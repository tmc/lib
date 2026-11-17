package main

import (
	"errors"
	"fmt"
	"time"

	"github.com/tmc/lib/nvidia/x/host/timing"
	obs_telemetry "github.com/tmc/lib/nvidia/x/obs/telemetry"
)

// HoldoutTelemetry requests fresh clock-qualified holdout measurements.
// Monitor must be the measured GPU's monitor (normally opened by PCI bus ID).
// RunArm runs and synchronizes one complete measured arm and returns its TPOT.
// The monitor timestamps surround that call, not historical timing evidence.
// Arms must span enough sampling periods for nvtelemetry.Stable to qualify.
// A non-nil request with a missing monitor or runner fails closed.
type HoldoutTelemetry struct {
	Monitor interface {
		Now() int64
		Window(start, end int64) obs_telemetry.SpanWindow
	}
	RunArm func(candidate bool) (time.Duration, error)
}

// holdoutGPUBlock follows the measured A1, B1, B2, A2 order, with A baseline.
type holdoutGPUBlock [4]obs_telemetry.SpanWindow

func measureHoldoutArms(count int, unit time.Duration, telemetry *HoldoutTelemetry) ([]timing.Block, []holdoutGPUBlock, error) {
	if telemetry.Monitor == nil || telemetry.RunArm == nil {
		return nil, nil, errors.New("holdout telemetry: monitor and arm runner required")
	}
	// An unavailable PCI monitor may arrive as a typed nil interface.
	if monitor, ok := telemetry.Monitor.(*obs_telemetry.Monitor); ok && monitor == nil {
		return nil, nil, errors.New("holdout telemetry: monitor unavailable")
	}
	if count < 6 {
		return nil, nil, errors.New("holdout telemetry: at least six measured blocks required")
	}
	if unit <= 0 {
		unit = time.Microsecond
	}
	blocks := make([]timing.Block, count)
	windows := make([]holdoutGPUBlock, count)
	var previousEnd int64
	for i := range blocks {
		values := []*float64{&blocks[i].A1, &blocks[i].B1, &blocks[i].B2, &blocks[i].A2}
		for arm, name := range []string{"A1", "B1", "B2", "A2"} {
			start := telemetry.Monitor.Now()
			duration, err := telemetry.RunArm(arm == 1 || arm == 2)
			end := telemetry.Monitor.Now()
			if err != nil {
				return nil, nil, fmt.Errorf("holdout telemetry block %d %s: %w", i, name, err)
			}
			if duration <= 0 || end <= start || ((i != 0 || arm != 0) && start < previousEnd) {
				return nil, nil, fmt.Errorf("holdout telemetry block %d %s: invalid arm duration or interval", i, name)
			}
			w := telemetry.Monitor.Window(start, end)
			if w.Start != start || w.End != end {
				return nil, nil, fmt.Errorf("holdout telemetry block %d %s: window does not match measured interval", i, name)
			}
			*values[arm] = float64(duration) / float64(unit)
			windows[i][arm] = w
			previousEnd = end
		}
	}
	return blocks, windows, nil
}
