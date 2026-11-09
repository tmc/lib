//go:build !tpu

package main

import (
	"context"
	"time"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

// serveProbeOps is the device boundary exercised by the parking controls.
// Production leaves it nil and uses the actual module and stream.
type serveProbeOps struct {
	set   func(driver.DevicePtr) error
	reset func(*cuda.Stream) error
	drain func(string) (*iket.Trace, error)
}

func serveIKETSettingsSubStages(snapshot *servesettings.Snapshot) bool {
	opts, err := traceOptionsFromSettings(snapshot)
	if err != nil {
		return false
	}
	return opts.SubStages && opts.Level != IKETLevelKernel && opts.Level != IKETLevelLayer && opts.Level != IKETLevelStep
}

func serveEarlySampleRate(snapshot *servesettings.Snapshot) (int, error) {
	if snapshot == nil {
		return 1, nil
	}
	t, err := snapshot.Tracing.Resolve()
	if err != nil {
		return 0, err
	}
	sample, err := cudaotlp.ParseTraceSample(t.Sample)
	if err != nil {
		return 0, err
	}
	n := max(1, t.BaselineSampleOneInN)
	if sample.Kind == cudaotlp.SampleEvery {
		n *= sample.N
	}
	return n, nil
}

// beginStep parks probes before unselected launches. It performs neither the
// reset nor the drain (and hence no IKET synchronization) on those steps.
func (ik *serveIKET) beginStep(snapshot *servesettings.Snapshot, _ uint64, stream *cuda.Stream) (bool, error) {
	n, err := serveEarlySampleRate(snapshot)
	if err != nil {
		return false, err
	}
	ik.sampleIndex = ik.stepsSeen
	ik.stepsSeen++
	ik.earlyRate = n
	ik.selectionSet = true
	ik.selected = ik.sampleIndex%uint64(n) == 0
	if !ik.selected {
		ik.parked = true
		if ik.probes != nil {
			return false, ik.probes.set(0)
		}
		return false, setServeIKETProfGlobal(ik.mod, 0)
	}
	if ik.probes != nil {
		return true, ik.probes.reset(stream)
	}
	return true, ik.resetAsync(stream)
}

func (s *serveStep) selectServeTraceStep(snapshot *servesettings.Snapshot, step uint64, now time.Time, ttft, itl time.Duration, events int) (bool, int, string) {
	t, err := snapshot.Tracing.Resolve()
	if err != nil {
		return false, 0, "invalid_settings"
	}
	rate := 1
	if s.iket != nil && s.iket.selectionSet {
		rate = max(1, s.iket.earlyRate)
		step = s.iket.sampleIndex / uint64(rate)
		// Baseline sampling was already applied before reset. The remaining
		// continuous target samples among those selected steps.
		t.BaselineSampleOneInN = 1
	}
	keep, downstream, reason := s.traceBudget.selectStep(t, step, now, ttft, itl, s.traceFailed, events)
	return keep, rate * downstream, reason
}

func (s *serveStep) drainSelectedIKET(name string) (*iket.Trace, error) {
	if s.iket.probes != nil && s.iket.probes.drain != nil {
		return s.iket.probes.drain(name)
	}
	return s.drainIKET(name)
}

// finishServeTraceStep is shared by single-rank and tensor-parallel completion.
// TP telemetry describes rank0's physical GPU only; it cannot qualify both GPUs.
func (s *serveStep) finishServeTraceStep(ctx context.Context, sh serveShape, rows int, err error) {
	if err != nil {
		t := s.tracingSettings()
		if t.IKETEnabled && t.TailKeepOnError {
			s.exportFailedStep(ctx, sh, rows, err)
		}
		return
	}
	if s.telemetry != nil {
		s.telemetry.step()
	}
}
