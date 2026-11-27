package main

import (
	"encoding/json"
	"fmt"

	nnserve "github.com/tmc/lib/nvidia/x/nn/serve"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
)

// serveTPGPUVisLaunch identifies one observed launch and its loaded module.
// The producer maps the launch interval onto host CLOCK_MONOTONIC independently
// of the TP step bounds. Native stamps retain the original activity identity.
type serveTPGPUVisLaunch struct {
	CaptureID, Device            string
	Rank, Ordinal                int
	CaptureStartNS, CaptureEndNS int64
	LaunchStartNS, LaunchEndNS   int64
	Clock                        string
	Session                      string
	Process, ProcessGeneration   uint64
	Context, Stream, Correlation uint32
	Graph                        uint32
	Node, NativeStart, NativeEnd uint64
	Module                       string
	DriverModule                 uint32
	Generation                   uint64
	CubinSHA256, Entry           string
}

// serveTPGPUVisObservedLaunch is emitted by the live launch owner using the
// retained CUDA activity and its loaded-module identity.
type serveTPGPUVisObservedLaunch struct {
	Identity serveTPGPUVisLaunch
	Activity cudaprof.ActivityRecord
}

// serveTPGPUVisProfile carries one exact-launch profiler acquisition from the
// same run. Code is the producer's retained loaded-module capture. Profile
// payloads must be immutable while a snapshot is being exported.
type serveTPGPUVisProfile struct {
	Launch             serveTPGPUVisLaunch
	Code               *cudaprof.Capture
	StallMap           *stallmap.Map
	Limiter            *limiter.Verdict
	ReceiptSHA256      string
	CounterImage       *uint32
	CounterImageSHA256 string
	RangePlanSHA256    string
}

const tpGPUVisLaunchReceiptSchema = "llama-infer-tp-gpuvis-launch/v1"

type serveTPGPUVisLaunchReceipt struct {
	RangePlanSHA256    string              `json:"range_plan_sha256,omitempty"`
	CounterImageSHA256 string              `json:"counter_image_sha256,omitempty"`
	Schema             string              `json:"schema"`
	Launch             serveTPGPUVisLaunch `json:"launch"`
	ReceiptSHA256      string              `json:"receipt_sha256"`
	CounterImage       *uint32             `json:"counter_image,omitempty"`
}

func (rank serveTPGPUVisRank) bindProfiles(launches []serveTPGPUVisObservedLaunch, profiles []serveTPGPUVisProfile) ([]nnserve.GPUVisKernel, error) {
	if len(profiles) == 0 {
		return nil, nil
	}
	type activityID struct {
		process                      uint64
		context, stream, correlation uint32
		graph                        uint32
		node, start, end             uint64
	}
	native := make(map[activityID]bool, len(launches))
	observed := make(map[serveTPGPUVisLaunch]bool, len(launches))
	for i, launch := range launches {
		id, activity := launch.Identity, launch.Activity
		k := activityID{id.Process, id.Context, id.Stream, id.Correlation, id.Graph, id.Node, id.NativeStart, id.NativeEnd}
		if !rank.containsLaunch(id) || !id.matchesActivity(activity) || native[k] {
			return nil, fmt.Errorf("invalid or duplicate TP GPUVis launch evidence %d", i)
		}
		native[k], observed[id] = true, true
	}
	var kernels []nnserve.GPUVisKernel
	for i, profile := range profiles {
		id := profile.Launch
		if !observed[id] {
			return nil, fmt.Errorf("TP GPUVis profile %d lacks a matching observed launch", i)
		}
		delete(observed, id)
		if !profile.matchesModule() {
			return nil, fmt.Errorf("TP GPUVis profile %d has no matching module generation", i)
		}
		if _, err := cudaprof.VerifyModule(profile.Code, id.Module, id.CubinSHA256, []string{id.Entry}); err != nil {
			return nil, fmt.Errorf("verify TP GPUVis profile %d code: %w", i, err)
		}
		if profile.StallMap == nil && profile.Limiter == nil {
			return nil, fmt.Errorf("TP GPUVis profile %d has no measurement", i)
		}
		if m := profile.StallMap; m != nil && (m.Schema != stallmap.Schema || m.Kernel != id.Entry ||
			m.CubinSHA256 != id.CubinSHA256 || m.UnknownSamples != 0 ||
			(m.Device != "" && m.Device != id.Device)) {
			return nil, fmt.Errorf("TP GPUVis profile %d stall map disagrees with the observed launch", i)
		}
		if v := profile.Limiter; v != nil && v.Kernel != id.Entry {
			return nil, fmt.Errorf("TP GPUVis profile %d limiter disagrees with the observed launch", i)
		}
		kernel := nnserve.GPUVisKernel{
			CaptureID: id.CaptureID, Device: id.Device, CubinSHA256: id.CubinSHA256,
			StallMap: profile.StallMap, Limiter: profile.Limiter,
		}
		if profile.ReceiptSHA256 != "" {
			if !tpPublisherHex(id.Session, 16) || id.ProcessGeneration == 0 || !tpPublisherHex(profile.ReceiptSHA256, 32) {
				return nil, fmt.Errorf("TP GPUVis profile %d lacks native receipt identity", i)
			}
			receipt, err := json.Marshal(serveTPGPUVisLaunchReceipt{
				Schema: tpGPUVisLaunchReceiptSchema, Launch: id,
				ReceiptSHA256: profile.ReceiptSHA256, CounterImage: profile.CounterImage, CounterImageSHA256: profile.CounterImageSHA256, RangePlanSHA256: profile.RangePlanSHA256,
			})
			if err != nil {
				return nil, err
			}
			kernel.LaunchEvidence = receipt
		}
		kernels = append(kernels, kernel)
	}
	return kernels, nil
}

func (rank serveTPGPUVisRank) containsLaunch(id serveTPGPUVisLaunch) bool {
	return id.CaptureID == rank.CaptureID && id.Device == rank.Device && id.Rank == rank.Rank && id.Ordinal == rank.Ordinal &&
		id.Clock == "host_monotonic_ns" && id.CaptureStartNS == rank.StartNS && id.CaptureEndNS == rank.EndNS &&
		id.LaunchStartNS >= rank.StartNS && id.LaunchEndNS <= rank.EndNS && id.LaunchEndNS > id.LaunchStartNS &&
		id.Module != "" && id.DriverModule != 0 && id.Generation != 0 && id.Entry != "" && id.CubinSHA256 != "" &&
		id.Process != 0 && id.Context != 0 && id.Correlation != 0 && id.NativeStart != 0 && id.NativeEnd > id.NativeStart
}

func (id serveTPGPUVisLaunch) matchesActivity(a cudaprof.ActivityRecord) bool {
	return a.Valid && a.Subtype == "kernel" && a.Process == id.Process && a.Context == id.Context && a.Stream == id.Stream &&
		a.Correlation == id.Correlation && int64(a.Device) == int64(id.Ordinal) &&
		a.GraphID == id.Graph && a.GraphNodeID == id.Node && a.Start == id.NativeStart && a.End == id.NativeEnd &&
		a.ModuleID == id.DriverModule && a.ModuleSHA256 == id.CubinSHA256 && a.Name == id.Entry
}

func (p serveTPGPUVisProfile) matchesModule() bool {
	if p.Code != nil {
		for _, m := range p.Code.Modules {
			if m.ID == p.Launch.Module {
				return m.Generation == p.Launch.Generation && m.DriverID == p.Launch.DriverModule && m.ImageSHA256 == p.Launch.CubinSHA256
			}
		}
	}
	return false
}
