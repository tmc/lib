package serve

import (
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"sort"
	"strconv"
	"time"

	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

// GPUVisSnapshot combines an IKET snapshot with optional serving telemetry.
// CaptureID and Device identify the recording and device at the producer.
// The provider must retain the inputs unchanged for the duration of export.
type GPUVisSnapshot struct {
	Ring              *iket.FlightRingSnapshot
	CaptureID, Device string
	// StartNs and EndNs delimit the capture on the same axis as Ring.
	StartNs, EndNs int64
	NCCL           *GPUVisNCCL
	Kernels        []GPUVisKernel
}

// GPUVisNCCL describes host submission intervals for the observed transport,
// including peer kernels and libNCCL, using an anchor measured by
// the provider on both the host and the IKET timeline. HostAnchor and the
// submissions must share the same process clock. Uncertainty is an upper
// bound supplied by the provider, in nanoseconds.
type GPUVisNCCL struct {
	CaptureID, Device               string
	DeviceOrdinal                   int
	HostAnchor                      time.Time
	TimelineAnchorNs, UncertaintyNs int64
	Submissions                     []ncclx.Submission
	// Dropped counts observed submissions discarded at the retention limit.
	Dropped uint64
}

// GPUVisKernel associates capture-level profiler evidence with the exact
// executable artifact. The provider binds the limiter input to this capture
// and cubin. StallMap supplies its own cubin digest for a cross-check.
type GPUVisKernel struct {
	CaptureID, Device, CubinSHA256 string
	StallMap                       *stallmap.Map
	Limiter                        *limiter.Verdict
	// LaunchEvidence is optional provenance supplied and validated by the producer.
	LaunchEvidence json.RawMessage
}

// Timeline returns an IKET GPUVis timeline with matching host submissions and
// capture-level profiler evidence. Profiler evidence is exported as metadata
// because it does not describe an individual launch timestamp.
func (s *GPUVisSnapshot) Timeline() (*iket.GPUVisTimeline, error) {
	if s == nil || s.Ring == nil || s.CaptureID == "" || s.Device == "" || s.StartNs < 0 || s.EndNs <= s.StartNs {
		return nil, errors.New("serve: incomplete GPUVis capture")
	}
	for _, r := range s.Ring.Records {
		if r.TimestampNs < s.StartNs || r.TimestampNs > s.EndNs {
			return nil, errors.New("serve: IKET record outside the GPUVis capture")
		}
	}
	for _, sp := range s.Ring.Spans {
		if sp.EntryNs < s.StartNs || sp.ExitNs > s.EndNs || sp.ExitNs < sp.EntryNs ||
			sp.DurationNs != uint64(sp.ExitNs-sp.EntryNs) {
			return nil, errors.New("serve: IKET span does not match the GPUVis capture clock")
		}
	}

	t, err := s.Ring.GPUVisTimeline()
	if err != nil {
		return nil, err
	}
	t.OtherData["capture_id"] = s.CaptureID
	t.OtherData["device"] = s.Device
	t.OtherData["capture_start_ns"] = strconv.FormatInt(s.StartNs, 10)
	t.OtherData["capture_end_ns"] = strconv.FormatInt(s.EndNs, 10)
	if s.NCCL != nil {
		t.OtherData["host_submission_count"] = strconv.Itoa(len(s.NCCL.Submissions))
		t.OtherData["host_dropped_submission_count"] = strconv.FormatUint(s.NCCL.Dropped, 10)
		ncclCount := 0
		for _, sub := range s.NCCL.Submissions {
			if sub.Transport == ncclx.TransportLibNCCL {
				ncclCount++
			}
		}
		if ncclCount != 0 {
			t.OtherData["nccl_submission_count"] = strconv.Itoa(ncclCount)
		}
	}

	// GPU events use nonnegative process IDs. Separate host and evidence
	// lanes keep submissions and aggregate observations distinct.
	const hostPID, evidencePID = -1, -2
	if s.NCCL != nil {
		events, err := s.ncclEvents(hostPID)
		if err != nil {
			return nil, err
		}
		t.TraceEvents = append(t.TraceEvents, events...)
	}
	for i, evidence := range s.Kernels {
		if evidence.CaptureID != s.CaptureID || evidence.Device != s.Device || !validCubinDigest(evidence.CubinSHA256) {
			return nil, fmt.Errorf("serve: incompatible GPUVis kernel evidence %d", i)
		}
		if evidence.StallMap == nil && evidence.Limiter == nil {
			return nil, fmt.Errorf("serve: empty GPUVis kernel evidence %d", i)
		}
		kernel := ""
		if m := evidence.StallMap; m != nil {
			if m.Schema != stallmap.Schema || m.CubinSHA256 != evidence.CubinSHA256 || m.Kernel == "" ||
				(m.Device != "" && m.Device != s.Device) {
				return nil, fmt.Errorf("serve: incompatible GPUVis stall map %d", i)
			}
			kernel = m.Kernel
		}
		if v := evidence.Limiter; v != nil {
			if v.Kernel == "" || (kernel != "" && kernel != v.Kernel) {
				return nil, fmt.Errorf("serve: incompatible GPUVis limiter verdict %d", i)
			}
			kernel = v.Kernel
		}
		args := map[string]any{"kernel": kernel, "cubin_sha256": evidence.CubinSHA256}
		if evidence.StallMap != nil {
			args["stallmap"] = evidence.StallMap
		}
		if evidence.Limiter != nil {
			args["limiter"] = evidence.Limiter
		}
		if len(evidence.LaunchEvidence) != 0 {
			if !json.Valid(evidence.LaunchEvidence) {
				return nil, fmt.Errorf("serve: invalid GPUVis launch provenance %d", i)
			}
			args["launch_evidence"] = evidence.LaunchEvidence
		}
		t.TraceEvents = append(t.TraceEvents, iket.GPUVisEvent{
			Name: "kernel_profile", Cat: "profiler,capture_evidence", Ph: "M", Pid: evidencePID, Tid: i, Args: args,
		})
	}
	sort.SliceStable(t.TraceEvents, func(i, j int) bool {
		a, b := t.TraceEvents[i], t.TraceEvents[j]
		if (a.Ph == "M") != (b.Ph == "M") {
			return a.Ph == "M"
		}
		if a.Ts != b.Ts {
			return a.Ts < b.Ts
		}
		if a.Pid != b.Pid {
			return a.Pid < b.Pid
		}
		return a.Tid < b.Tid
	})
	return t, nil
}

func validCubinDigest(s string) bool {
	b, err := hex.DecodeString(s)
	return err == nil && len(b) == 32
}

func (s *GPUVisSnapshot) ncclEvents(pid int) ([]iket.GPUVisEvent, error) {
	n := s.NCCL
	if n.CaptureID != s.CaptureID || n.Device != s.Device || n.DeviceOrdinal < 0 || n.HostAnchor == n.HostAnchor.Round(0) ||
		n.TimelineAnchorNs < s.StartNs || n.TimelineAnchorNs > s.EndNs || n.UncertaintyNs < 0 {
		return nil, errors.New("serve: incompatible GPUVis host submission clock anchor")
	}
	events := []iket.GPUVisEvent{{Name: "process_name", Ph: "M", Pid: pid, Args: map[string]any{"name": "Host submissions"}}}
	for i, sub := range n.Submissions {
		start, a := timelineTime(n, sub.Start)
		end, b := timelineTime(n, sub.End)
		if !a || !b || start < s.StartNs || end > s.EndNs || end < start || sub.Rank < 0 || sub.Device != n.DeviceOrdinal {
			return nil, fmt.Errorf("serve: host submission %d is outside the capture or has invalid identity", i)
		}
		name, category := "Host submission", "host"
		switch sub.Transport {
		case ncclx.TransportCUDAPeer:
			name, category = "CUDA peer submission", "host,cuda_peer"
		case ncclx.TransportLibNCCL:
			name, category = "NCCL submission", "host,nccl"
		case ncclx.TransportCUDAKernel:
			name, category = "CUDA kernel submission", "host,cuda_kernel"
		case "":
		default:
			return nil, fmt.Errorf("serve: host submission %d has invalid transport %q", i, sub.Transport)
		}
		events = append(events, iket.GPUVisEvent{
			Name: name, Cat: category, Ph: "X", Pid: pid, Tid: sub.Rank,
			Ts: float64(start) / 1000, Dur: float64(end-start) / 1000,
			Args: map[string]any{"rank": sub.Rank, "device_ordinal": sub.Device, "transport": sub.Transport,
				"operation": sub.Operation, "failed": sub.Err != nil, "clock_uncertainty_ns": n.UncertaintyNs},
		})
	}
	return events, nil
}

func timelineTime(n *GPUVisNCCL, host time.Time) (int64, bool) {
	if host == host.Round(0) {
		return 0, false
	}
	delta := int64(host.Sub(n.HostAnchor))
	if delta == math.MinInt64 || delta == math.MaxInt64 || (delta > 0 && n.TimelineAnchorNs > math.MaxInt64-delta) {
		return 0, false
	}
	return n.TimelineAnchorNs + delta, true
}
