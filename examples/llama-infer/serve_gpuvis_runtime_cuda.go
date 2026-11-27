//go:build !darwin && !tpu

package main

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"net/http"
	"os"
	"time"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

type serveTPGPUVisRuntime struct {
	stamps           [2]*serveTimestampBracket
	arenas           [2]*cuda.Arena
	devices          [2]*cuda.Device
	recorders        [2]*serveTPGPUVisRecorder
	active           [2]bool
	deadline         time.Time
	profile          *serveTPGPUVisSource
	publisher        *serveTPGPUVisPublisherConfig
	profileAttempted bool
	sampler          serveTPGPUVisSampler
}

func (b *serveBackend) mountTPGPUVis(token string, window time.Duration, profileDir, configPath string, publish bool) (http.Handler, error) {
	tp := b.step.tp
	if tp == nil {
		return nil, errors.New("TP GPUVis requires CUDA tensor_parallel=2 serving")
	}
	return tp.mountGPUVis(token, window, profileDir, configPath, publish)
}

func (tp *serveTPStep) mountGPUVis(token string, window time.Duration, profileDir, configPath string, publish bool) (_ http.Handler, err error) {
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
	if profileDir != "" {
		if ranks[0].Ordinal == ranks[1].Ordinal {
			return nil, errors.New("TP GPUVis eager profiling requires distinct rank devices")
		}
		key := sha256.Sum256([]byte(ranks[0].CaptureID))
		r.profile, err = newServeTPGPUVisSource(profileDir, os.Getenv("CUDAPROF_SESSION"), uint64(os.Getpid()), binary.BigEndian.Uint64(key[:8]), ranks[0])
		if err != nil {
			return nil, err
		}
		if publish {
			r.publisher, err = openTPGPUVisPublisher(profileDir, configPath, r.profile)
			if err != nil {
				return nil, err
			}
			r.profile.publishOwned = true
		}
		baseRead := ranks[0].Read
		ranks[0].Read = func(ctx context.Context) (serveTPGPUVisEvidence, error) {
			return r.profile.observe(ctx, baseRead)
		}
		ranks[0].ReadProfiles = r.profile.profiles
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
	if err := r.profile.closeCounterPlan(); err != nil {
		return err
	}
	err := r.sampler.retry()
	if r.sampler.close != nil {
		return err
	}
	errs := []error{err}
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

func (r *serveTPGPUVisRuntime) profileLaunch(ctx context.Context, stream *cuda.Stream, launch func() error) error {
	if r == nil || r.profile == nil || !r.active[0] {
		return launch()
	}
	if r.publisher != nil {
		if r.profileAttempted {
			return launch()
		}
		r.profileAttempted = true
		if r.publisher.CounterOnly {
			return r.markCounterLaunch(stream, launch)
		}
		return r.captureProfile(ctx, stream, launch)
	}
	return r.markProfileLaunch(launch)
}

func (r *serveTPGPUVisRuntime) markProfileLaunch(launch func() error) error {
	id := r.profile.external
	if err := cupti.ActivityPushExternalCorrelationId(tpProfileExternalKind, id); err != nil {
		r.profile.fail(err)
		return launch()
	}
	err := launch()
	got, markErr := cupti.ActivityPopExternalCorrelationId(tpProfileExternalKind)
	if markErr != nil || got != id {
		r.profile.fail(errors.Join(errors.New("TP GPUVis launch marker was not released"), markErr))
	}
	return err
}
