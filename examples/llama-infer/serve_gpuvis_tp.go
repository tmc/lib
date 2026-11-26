package main

import (
	"context"
	"errors"
	"fmt"
	"math"
	"net/http"
	"strconv"
	"sync/atomic"
	"time"

	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	nnserve "github.com/tmc/lib/nvidia/x/nn/serve"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

const maxServeTPRingBytes = 4 << 20

// serveTPGPUVisRank describes one capture from an application-owned TP rank.
// Read must return a coherent host copy of the device ring, in the binary IKET
// ABI. The result and its profiler evidence must remain immutable through
// export. Clock attests which device register the ring producer recorded.
type serveTPGPUVisRank struct {
	Rank, Ordinal     int
	CaptureID, Device string
	StartNS, EndNS    int64
	Calibration       iket.ClockCalibration
	KernelNames       map[uint32]string
	Read              func(context.Context) (serveTPGPUVisEvidence, error)

	// ReadProfiles supplies acquisitions from the profiler owner. A phase-only
	// recorder leaves it nil until the live launch owner emits launch evidence.
	ReadProfiles func(context.Context) ([]serveTPGPUVisProfile, error)
}

type serveTPGPUVisEvidence struct {
	Rank, Ordinal     int
	CaptureID, Device string
	Clock             string
	Ring              []byte
	Launches          []serveTPGPUVisObservedLaunch
}

type serveTPGPUVisObserver struct{ observe func(ncclx.Submission) }

func (o *serveTPGPUVisObserver) SetObserver(fn func(ncclx.Submission)) { o.observe = fn }

type serveTPGPUVisRankKey struct{}

// newServeTPGPUVis mounts a producer-backed capture for each TP rank through
// the same authenticated route as retained GPUVis. The caller installs it
// before any group launches and owns the rank reads and their clock evidence.
func newServeTPGPUVis(token string, group interface{ SetObserver(func(ncclx.Submission)) }, ranks [2]serveTPGPUVisRank, maxSubmissions int) (http.Handler, error) {
	if group == nil || token == "" {
		return nil, errors.New("TP GPUVis requires a group and bearer token")
	}

	if ranks[0].CaptureID == ranks[1].CaptureID ||
		(ranks[0].Device == ranks[1].Device) != (ranks[0].Ordinal == ranks[1].Ordinal) {
		return nil, errors.New("inconsistent TP GPUVis rank identities")
	}

	// Pair the runtime's monotonic time.Time with the same CLOCK_MONOTONIC
	// clock used by the device calibration. Use the full bracket as a bound.
	before := time.Now()
	ns, err := iket.MonotonicNanos()
	after := time.Now()
	if err != nil {
		return nil, fmt.Errorf("read TP GPUVis host clock: %w", err)
	}
	if ns == 0 || ns > math.MaxInt64 {
		return nil, errors.New("invalid TP GPUVis host clock")
	}
	hostNS := int64(ns)
	bracket := after.Sub(before)
	hostAnchor := before.Add(bracket / 2)

	var invalidTopology [2]atomic.Bool
	var observers [2]serveTPGPUVisObserver
	var sources [2]func(context.Context) (*nnserve.GPUVisSnapshot, error)
	for i, rank := range ranks {
		cal := rank.Calibration
		if rank.Rank != i || rank.Ordinal < 0 || rank.CaptureID == "" || rank.Device == "" || rank.Read == nil ||
			rank.StartNS <= 0 || rank.EndNS <= rank.StartNS || hostNS < rank.StartNS || hostNS > rank.EndNS ||
			cal.Validate() != nil || cal.Rank != i || cal.Scale <= 0 || cal.Samples < 2 ||
			cal.DeviceBaseNs == 0 || cal.DeviceBaseNs > math.MaxInt64 ||
			cal.HostBaseNs < uint64(rank.StartNS) || cal.HostBaseNs > uint64(rank.EndNS) ||
			cal.MapTimestamp(cal.DeviceBaseNs) != cal.HostBaseNs ||
			cal.UncertaintyNs == 0 || cal.UncertaintyNs > math.MaxInt64/2 ||
			!(cal.DriftBoundPPM > 0 && cal.DriftBoundPPM <= 1e6) {
			return nil, fmt.Errorf("invalid TP GPUVis rank %d clock or capture evidence", i)
		}
		u := max(cal.UncertaintyAtNs(uint64(rank.StartNS)), cal.UncertaintyAtNs(uint64(rank.EndNS)))
		if u > math.MaxInt64-uint64(bracket) {
			return nil, fmt.Errorf("TP GPUVis rank %d clock uncertainty overflow", i)
		}
		sources[i], err = nnserve.GPUVisTelemetrySource(&observers[i], nnserve.GPUVisNCCL{
			CaptureID: rank.CaptureID, Device: rank.Device, DeviceOrdinal: rank.Ordinal,
			HostAnchor: hostAnchor, TimelineAnchorNs: hostNS, UncertaintyNs: int64(u) + int64(bracket),
		}, maxSubmissions, rank.snapshot)
		if err != nil {
			return nil, err
		}
	}

	h, err := newServeGPUVis(token, func(ctx context.Context) (*nnserve.GPUVisSnapshot, error) {
		s, _ := ctx.Value(serveTPGPUVisRankKey{}).(string)
		rank, err := strconv.Atoi(s)
		if err != nil || rank < 0 || rank >= len(sources) {
			return nil, errors.New("select a TP GPUVis rank")
		}
		if invalidTopology[rank].Load() {
			return nil, errors.New("TP GPUVis observer device does not match the capture")
		}
		return sources[rank](ctx)
	})
	if err != nil {
		return nil, err
	}
	group.SetObserver(func(s ncclx.Submission) {
		if s.Rank >= 0 && s.Rank < len(observers) {
			if s.Device != ranks[s.Rank].Ordinal {
				invalidTopology[s.Rank].Store(true)
				return
			}
			rank := ranks[s.Rank]
			start := hostAnchor.Add(time.Duration(rank.StartNS - hostNS))
			end := hostAnchor.Add(time.Duration(rank.EndNS - hostNS))
			if s.Start != s.Start.Round(0) && s.End != s.End.Round(0) && !s.End.Before(s.Start) &&
				(s.Start.Before(start) || s.End.After(end)) {
				return
			}
			observers[s.Rank].observe(s)
		}
	})
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ctx := context.WithValue(r.Context(), serveTPGPUVisRankKey{}, r.URL.Query().Get("rank"))
		h.ServeHTTP(w, r.WithContext(ctx))
	}), nil
}

func (rank serveTPGPUVisRank) snapshot(ctx context.Context) (*nnserve.GPUVisSnapshot, error) {
	e, err := rank.Read(ctx)
	if err != nil {
		return nil, err
	}
	if e.Rank != rank.Rank || e.Ordinal != rank.Ordinal || e.CaptureID != rank.CaptureID || e.Device != rank.Device ||
		e.Clock != "globaltimer" || len(e.Ring) > maxServeTPRingBytes {
		return nil, errors.New("incompatible TP GPUVis ring evidence")
	}
	cal := rank.Calibration
	var invalidClock bool
	ring, err := iket.DecodeFlightRingSnapshot(e.Ring, iket.FlightRingDecodeOptions{
		KernelNames: rank.KernelNames,
		ClockToNs: func(tick uint64) int64 {
			// Guard MapTimestamp's integer arithmetic before applying the
			// producer's fit. Only a point inside the capture is eligible.
			span := float64(rank.EndNS - rank.StartNS)
			if tick > math.MaxInt64 || math.Abs(float64(int64(tick)-int64(cal.DeviceBaseNs)))*cal.Scale > span+1 {
				invalidClock = true
				return 0
			}
			ns := cal.MapTimestamp(tick)
			if ns < uint64(rank.StartNS) || ns > uint64(rank.EndNS) {
				invalidClock = true
				return 0
			}
			return int64(ns)
		},
	})
	if err != nil {
		return nil, err
	}
	if invalidClock {
		return nil, errors.New("TP GPUVis device timestamp outside calibrated capture")
	}
	retained := min(ring.Header.WriteIdx, uint64(ring.Header.Capacity))
	if ring.Config.Mode == iket.FlightModeOff || uint64(len(ring.Records)) != retained ||
		ring.Header.Dropped != ring.Overwritten {
		return nil, errors.New("incomplete TP GPUVis ring snapshot")
	}
	for i, r := range ring.Records {
		if r.Seq != ring.Overwritten+uint64(i) {
			return nil, errors.New("inconsistent TP GPUVis ring sequence")
		}
	}
	var kernels []nnserve.GPUVisKernel
	if rank.ReadProfiles != nil && len(e.Launches) > 0 {
		profiles, err := rank.ReadProfiles(ctx)
		if err != nil {
			return nil, err
		}
		kernels, err = rank.bindProfiles(e.Launches, profiles)
		if err != nil {
			return nil, err
		}
	}
	return &nnserve.GPUVisSnapshot{
		Ring: ring, CaptureID: rank.CaptureID, Device: rank.Device, StartNs: rank.StartNS, EndNs: rank.EndNS,
		Kernels: kernels,
	}, nil
}
