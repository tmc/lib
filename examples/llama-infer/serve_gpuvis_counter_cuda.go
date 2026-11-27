//go:build !darwin && !tpu

package main

import (
	"errors"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

// markCounterLaunch records the owner stream and request window around one
// actual eager launch. The injector, if armed, supplies the native counters.
func (r *serveTPGPUVisRuntime) markCounterLaunch(stream *cuda.Stream, launch func() error) error {
	devCtx, err := driver.CtxGetCurrent()
	if err != nil || devCtx == 0 {
		r.profile.fail(errors.Join(errors.New("counter launch has no current CUDA context"), err))
		return launch()
	}
	contextID, ctxErr := cupti.GetContextId(devCtx)
	streamID, streamErr := cupti.GetStreamIdEx(devCtx, stream.Raw(), 0)
	chip, chipErr := cuptix.DeviceChipName(uint32(r.devices[0].Ordinal()))
	if plan := r.publisher.rangePlan; plan != nil {
		version, err := cupti.GetVersion()
		if err != nil || version != plan.CUPTIVersion || chip != plan.Chip {
			r.profile.fail(errors.Join(errors.New("TP GPUVis rank-0 device or CUPTI does not match the prepared counter plan"), err, chipErr))
			return launch()
		}
	}
	start, timeErr := iket.MonotonicNanos()
	if err := errors.Join(ctxErr, streamErr, chipErr, timeErr); err != nil || contextID == 0 {
		r.profile.fail(errors.Join(errors.New("counter launch identity unavailable"), err))
		return launch()
	}
	launchErr := r.markProfileLaunch(launch)
	if launchErr != nil {
		r.profile.fail(launchErr)
		return launchErr
	}
	end, err := iket.MonotonicNanos()
	if err != nil || end <= start {
		r.profile.fail(errors.Join(errors.New("counter launch window unavailable"), err))
		return nil
	}
	r.profile.mu.Lock()
	r.profile.counter = &serveTPGPUVisCounterRequest{
		config: *r.publisher, dir: r.publisher.metricsDir, chip: chip,
		contextID: contextID, streamID: streamID, start: start, end: end,
	}
	r.profile.mu.Unlock()
	return nil
}
