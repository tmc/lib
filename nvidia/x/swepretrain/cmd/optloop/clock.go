package main

import (
	"context"
	"fmt"
	"os/exec"
	"strconv"
	"strings"
	"sync"

	"github.com/tmc/lib/nvidia/nvml"
)

// DefaultRefClockMHz is the GB10 reference boost SM clock used to normalize
// raw GPU kernel durations across thermal/DVFS clock drift.
const DefaultRefClockMHz = 2418.0

// ClockReader samples the current GPU SM clock in MHz.
type ClockReader interface {
	SMClockMHz(ctx context.Context) (mhz float64, source string, err error)
	Close() error
}

// NormalizeClockUS scales a raw GPU duration in microseconds by clockMHz / refClockMHz.
// If either clock is <= 0, rawUS is returned unchanged.
func NormalizeClockUS(rawUS, clockMHz, refClockMHz float64) float64 {
	if clockMHz <= 0 || refClockMHz <= 0 {
		return rawUS
	}
	return rawUS * (clockMHz / refClockMHz)
}

// NVMLClockReader queries NVML for the SM clock and falls back to nvidia-smi.
type NVMLClockReader struct {
	mu          sync.Mutex
	inited      bool
	nvmlReady   bool
	dev         nvml.Device
	deviceIndex uint32
}

// NewNVMLClockReader creates a clock reader for the given GPU index.
func NewNVMLClockReader(deviceIndex uint32) *NVMLClockReader {
	return &NVMLClockReader{deviceIndex: deviceIndex}
}

// SMClockMHz reads the current SM clock in MHz via NVML, falling back to
// nvidia-smi if NVML cannot be loaded or returns 0.
func (r *NVMLClockReader) SMClockMHz(ctx context.Context) (float64, string, error) {
	r.mu.Lock()
	if !r.inited {
		r.inited = true
		if err := nvml.Init(); err == nil {
			if dev, derr := nvml.NewDeviceByIndex(r.deviceIndex); derr == nil {
				r.dev = dev
				r.nvmlReady = true
			}
		}
	}
	ready := r.nvmlReady
	dev := r.dev
	r.mu.Unlock()

	if ready {
		if mhz, err := dev.ClockInfo(nvml.ClockSm); err == nil && mhz > 0 {
			return float64(mhz), "nvml", nil
		}
	}

	cmd := exec.CommandContext(ctx, "nvidia-smi",
		fmt.Sprintf("--id=%d", r.deviceIndex),
		"--query-gpu=clocks.sm",
		"--format=csv,noheader,nounits",
	)
	out, err := cmd.Output()
	if err != nil {
		return 0, "none", fmt.Errorf("nvidia-smi clocks.sm: %w", err)
	}
	line := strings.TrimSpace(strings.Split(strings.TrimSpace(string(out)), "\n")[0])
	v, err := strconv.ParseFloat(line, 64)
	if err != nil || v <= 0 {
		return 0, "none", fmt.Errorf("parse nvidia-smi clocks.sm %q: %w", line, err)
	}
	return v, "nvidia-smi", nil
}

// Close shuts down NVML if this reader initialized it.
func (r *NVMLClockReader) Close() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.nvmlReady {
		r.nvmlReady = false
		return nvml.Shutdown()
	}
	return nil
}
