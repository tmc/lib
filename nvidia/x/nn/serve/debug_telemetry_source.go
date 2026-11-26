package serve

import (
	"context"
	"errors"
	"slices"
	"sync"

	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
)

// GPUVisTelemetrySource attaches a bounded NCCL submission collector to a
// group and combines it with the owner's retained, calibrated IKET capture.
// It observes host Group.Launch API intervals, including failures before
// enqueue. The observer has no device completion or collective-level signal.
//
// The owner installs the observer before starting group launches and keeps it
// installed for the capture. The group must have no concurrent launches while
// installing or replacing an observer. The calibration and retained snapshot
// must describe the same capture and the same clock axis. The snapshot
// callback supplies the ring and any profiler evidence, with NCCL left nil. The
// collector counts loss across the capture, even for an earlier retained window.
func GPUVisTelemetrySource(
	group interface{ SetObserver(func(ncclx.Submission)) },
	calibration GPUVisNCCL,
	maxSubmissions int,
	snapshot func(context.Context) (*GPUVisSnapshot, error),
) (func(context.Context) (*GPUVisSnapshot, error), error) {
	if group == nil || snapshot == nil || maxSubmissions <= 0 ||
		calibration.CaptureID == "" || calibration.Device == "" || calibration.DeviceOrdinal < 0 ||
		calibration.HostAnchor == calibration.HostAnchor.Round(0) || calibration.TimelineAnchorNs < 0 ||
		calibration.UncertaintyNs < 0 || len(calibration.Submissions) != 0 || calibration.Dropped != 0 {
		return nil, errors.New("serve: incomplete GPUVis telemetry source")
	}
	calibration.Submissions = nil
	var mu sync.Mutex
	var submissions []ncclx.Submission
	var dropped uint64
	var invalid bool
	group.SetObserver(func(s ncclx.Submission) {
		if s.Device != calibration.DeviceOrdinal {
			return
		}
		mu.Lock()
		defer mu.Unlock()
		start, a := timelineTime(&calibration, s.Start)
		end, b := timelineTime(&calibration, s.End)
		if !a || !b || end < start || s.Rank < 0 {
			invalid = true
			return
		}
		if len(submissions) == maxSubmissions {
			dropped++
			return
		}
		submissions = append(submissions, s)
	})
	return func(ctx context.Context) (*GPUVisSnapshot, error) {
		s, err := snapshot(ctx)
		if err != nil {
			return nil, err
		}
		if s == nil || s.NCCL != nil || s.CaptureID != calibration.CaptureID || s.Device != calibration.Device {
			return nil, errors.New("serve: incompatible retained GPUVis capture")
		}
		mu.Lock()
		if invalid {
			mu.Unlock()
			return nil, errors.New("serve: invalid observed GPUVis NCCL submission")
		}
		n := calibration
		observed := slices.Clone(submissions)
		n.Dropped = dropped
		mu.Unlock()

		n.Submissions = observed[:0]
		for _, sub := range observed {
			start, _ := timelineTime(&n, sub.Start)
			end, _ := timelineTime(&n, sub.End)
			if start < s.StartNs || end > s.EndNs {
				continue
			}
			n.Submissions = append(n.Submissions, sub)
		}
		clear(observed[len(n.Submissions):])
		out := *s
		out.NCCL = &n
		return &out, nil
	}, nil
}
