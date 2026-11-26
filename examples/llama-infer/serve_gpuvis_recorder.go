package main

import (
	"context"
	"errors"
	"sync"

	"github.com/tmc/lib/nvidia/x/obs/iket"
	"github.com/tmc/lib/nvidia/x/obs/iket/ikettrace"
)

const serveTPGPUVisStepID = 1

type serveTPGPUVisRecorder struct {
	mu      sync.Mutex
	ring    *ikettrace.FlightRing
	rank    serveTPGPUVisRank
	failure error
}

func newServeTPGPUVisRecorder(rank serveTPGPUVisRank, capacity uint32) (*serveTPGPUVisRecorder, error) {
	if capacity < 2 || capacity%2 != 0 {
		return nil, errors.New("TP GPUVis ring requires whole entry/exit pairs")
	}
	ring, err := iket.NewFlightRing(capacity, ikettrace.FlightConfig{Mode: iket.FlightModeEntryExit})
	if err != nil {
		return nil, err
	}
	return &serveTPGPUVisRecorder{rank: rank, ring: ring}, nil
}

func (r *serveTPGPUVisRecorder) record(begin, end uint64) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.failure != nil {
		return
	}
	if begin == 0 || end < begin {
		r.failure = errors.New("invalid TP GPUVis timestamp pair")
		return
	}
	cal := r.rank.Calibration
	startNS, endNS := cal.MapTimestamp(begin), cal.MapTimestamp(end)
	if startNS < uint64(r.rank.StartNS) || endNS < startNS {
		r.failure = errors.New("TP GPUVis timestamp precedes calibrated capture")
		return
	}
	if endNS > uint64(r.rank.EndNS) {
		return
	}
	r.ring.Append(iket.FlightRecord{Clock: begin, KernelID: serveTPGPUVisStepID, Flags: iket.FlightFlagEntry})
	r.ring.Append(iket.FlightRecord{Clock: end, KernelID: serveTPGPUVisStepID, Flags: iket.FlightFlagExit})
}

func (r *serveTPGPUVisRecorder) fail(err error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.failure == nil {
		r.failure = err
	}
}

func (r *serveTPGPUVisRecorder) read(ctx context.Context) (serveTPGPUVisEvidence, error) {
	if err := ctx.Err(); err != nil {
		return serveTPGPUVisEvidence{}, err
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.failure != nil {
		return serveTPGPUVisEvidence{}, r.failure
	}
	data, err := r.ring.Encode()
	if err != nil {
		return serveTPGPUVisEvidence{}, err
	}
	return serveTPGPUVisEvidence{
		Rank: r.rank.Rank, Ordinal: r.rank.Ordinal, CaptureID: r.rank.CaptureID, Device: r.rank.Device,
		Clock: "globaltimer", Ring: data,
	}, nil
}
