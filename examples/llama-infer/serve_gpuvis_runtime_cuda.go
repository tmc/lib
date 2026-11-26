//go:build !darwin && !tpu

package main

import (
	"crypto/rand"
	"errors"
	"fmt"
	"math"
	"net/http"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

type serveTPGPUVisRuntime struct {
	stamps    [2]*serveTimestampBracket
	arenas    [2]*cuda.Arena
	devices   [2]*cuda.Device
	recorders [2]*serveTPGPUVisRecorder
	active    [2]bool
	deadline  time.Time
}

func (b *serveBackend) mountTPGPUVis(token string, window time.Duration) (http.Handler, error) {
	tp := b.step.tp
	if tp == nil {
		return nil, errors.New("TP GPUVis requires CUDA tensor_parallel=2 serving")
	}
	return tp.mountGPUVis(token, window)
}

func (tp *serveTPStep) mountGPUVis(token string, window time.Duration) (_ http.Handler, err error) {
	start, err := iket.MonotonicNanos()
	if err != nil {
		return nil, err
	}
	r := new(serveTPGPUVisRuntime)
	defer func() {
		if err != nil {
			if closeErr := r.close(); closeErr != nil {
				tp.gpuvis = r
				err = errors.Join(err, closeErr)
			}
		}
	}()
	var ranks [2]serveTPGPUVisRank
	id := rand.Text()
	for i, step := range tp.ranks {
		uuid, err := step.dev.Raw().Uuid()
		if err != nil {
			return nil, fmt.Errorf("TP GPUVis rank %d device UUID: %w", i, err)
		}
		ranks[i] = serveTPGPUVisRank{
			Rank: i, Ordinal: step.dev.Ordinal(), Device: fmt.Sprintf("cuda:%x", uuid.Bytes),
			CaptureID: fmt.Sprintf("%s-r%d", id, i), StartNS: int64(start),
			KernelNames: map[uint32]string{serveTPGPUVisStepID: "TP step"},
		}
		r.devices[i], err = cuda.NewDevice(step.dev.Ordinal())
		if err != nil {
			return nil, fmt.Errorf("TP GPUVis rank %d retain device: %w", i, err)
		}
		r.arenas[i] = cuda.NewArena(r.devices[i])
		if err := step.dev.WithContext(func() error {
			var err error
			r.stamps[i], err = newServeTimestampBracket(step.dev, r.arenas[i])
			return err
		}); err != nil {
			return nil, fmt.Errorf("TP GPUVis rank %d timestamp buffer: %w", i, err)
		}
		cal, err := calibrateDeviceGlobaltimer(step.dev, step.stream, r.stamps[i])
		if err != nil {
			return nil, fmt.Errorf("TP GPUVis rank %d clock: %w", i, err)
		}
		cal.Rank = i
		ranks[i].Calibration = *cal
	}

	ns, err := iket.MonotonicNanos()
	if err != nil {
		return nil, err
	}
	if window <= 0 || ns < start || ns > math.MaxInt64-uint64(window) {
		return nil, errors.New("invalid TP GPUVis capture window")
	}
	r.deadline = time.Now().Add(window)
	for i := range ranks {
		ranks[i].EndNS = int64(ns) + int64(window)
		r.recorders[i], err = newServeTPGPUVisRecorder(ranks[i], 2048)
		if err != nil {
			return nil, err
		}
		ranks[i].Read = r.recorders[i].read
	}
	h, err := newServeTPGPUVis(token, tp.group, ranks, 8192)
	if err != nil {
		return nil, err
	}
	tp.gpuvis = r
	return h, nil
}

func (r *serveTPGPUVisRuntime) begin(tp *serveTPStep) {
	r.active = [2]bool{}
	if !time.Now().Before(r.deadline) {
		return
	}
	for i, step := range tp.ranks {
		err := step.dev.WithContext(func() error { return r.stamps[i].stamp(step.stream, 0) })
		if err != nil {
			r.recorders[i].fail(err)
			continue
		}
		r.active[i] = true
	}
}

func (r *serveTPGPUVisRuntime) end(tp *serveTPStep) {
	for i, step := range tp.ranks {
		if !r.active[i] {
			continue
		}
		if err := step.dev.WithContext(func() error { return r.stamps[i].stamp(step.stream, 1) }); err != nil {
			r.active[i] = false
			r.recorders[i].fail(err)
		}
	}
}

func (r *serveTPGPUVisRuntime) finish(tp *serveTPStep, stepErr error) {
	for i, step := range tp.ranks {
		if !r.active[i] {
			continue
		}
		if stepErr != nil {
			r.recorders[i].fail(stepErr)
			continue
		}
		ts := r.stamps[i]
		if err := step.dev.WithContext(func() error { return copyHead(ts.devBuf, ts.host[:2]) }); err != nil {
			r.recorders[i].fail(err)
			continue
		}
		r.recorders[i].record(ts.host[0], ts.host[1])
	}
}

func (r *serveTPGPUVisRuntime) close() error {
	var errs []error
	for i, ts := range r.stamps {
		if ts != nil {
			// Module.Close synchronizes the owning context before unloading.
			// Keep the stamp buffer and module when that fails.
			if err := ts.mod.Close(); err != nil {
				errs = append(errs, err)
				continue
			}
			r.stamps[i] = nil
		}
		if r.arenas[i] != nil {
			if err := r.arenas[i].Close(); err != nil {
				errs = append(errs, err)
				continue
			}
			r.arenas[i] = nil
		}
		if r.devices[i] != nil {
			if err := r.devices[i].Close(); err != nil {
				errs = append(errs, err)
				continue
			}
			r.devices[i] = nil
		}
	}
	return errors.Join(errs...)
}
