package main

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

const captureCompletionEnv = "CUDAPROF_COMPLETION_MARKER"

// captureCompletion binds a workload's explicit final marker to the
// synchronized CUDA context and the process whose raw records describe it.
type captureCompletion struct {
	Marker       string `json:"marker"`
	Session      string `json:"session"`
	BinarySHA256 string `json:"binary_sha256"`
	Process      uint32 `json:"process"`
	Thread       uint32 `json:"thread"`
	Context      uint32 `json:"context"`
	Correlation  uint32 `json:"correlation"`
	SyncEnd      uint64 `json:"sync_end"`
	MarkerNanos  uint64 `json:"marker_nanos"`
}

func completionMarker(session, binary string) string {
	if session == "" || !trialDigest(binary) {
		return ""
	}
	token := sha256.Sum256([]byte("cudaprof-device-completion/v1\x00" + session + "\x00" + binary))
	return fmt.Sprintf("cudaprof:device-complete:%x", token)
}

// captureCompletionWitness uses raw capture records, before sampler
// set-asides, exclusions, or projections can remove device work.
func captureCompletionWitness(r *captureResult) (*captureCompletion, error) {
	if !r.CaptureSuccess || r.RunCompleteness != runComplete || r.DroppedRecords != 0 ||
		r.UnqualifiedGenerations != 0 || len(r.UnfinalizedChildPIDs) != 0 || !r.ChildrenFollowed ||
		r.TargetPID <= 0 || r.TargetPID != int(r.IsolationBinding.Process.PID) || r.Cancelled ||
		r.Target == nil || r.Target.Executable == nil || r.SystemInfo == nil || r.SystemInfo.UUID == "" || r.SystemInfo.GPUIndex != 0 {
		return nil, errors.New("completion witness requires a complete target capture and sole-device identity")
	}
	var caps struct {
		APIRecords string `json:"api_record_mode"`
		Driver     bool   `json:"driver_api"`
		Runtime    bool   `json:"runtime_api"`
		Sync       bool   `json:"synchronization"`
		Markers    bool   `json:"nvtx_markers"`
		Clock      bool   `json:"clocks_unified"`
		Range      string `json:"capture_range"`
		Memsets    bool   `json:"memsets"`
	}
	if json.Unmarshal(r.Capability, &caps) != nil || caps.APIRecords != "all" || !caps.Driver || !caps.Runtime ||
		!caps.Sync || !caps.Markers || !caps.Clock || caps.Range != captureRangeNone {
		return nil, errors.New("completion witness requires full CUDA API, synchronization and NVTX records on the capture clock")
	}
	window := r.IsolationBinding.Window
	if window.Domain != "CLOCK_MONOTONIC" || window.Start < 0 || window.End <= window.Start {
		return nil, errors.New("completion witness lacks a capture clock window")
	}
	if r.RecordLoss != nil && r.RecordLoss.Offered != r.RecordLoss.Retained {
		return nil, errors.New("completion witness cannot qualify a capture with record loss")
	}
	for _, w := range r.WorkerGenerations {
		if w.Unselected || w.DeviceActive || !w.NoDeviceWork {
			return nil, errors.New("completion witness requires one GPU process")
		}
	}
	binary := r.Target.Executable.SHA256
	name := completionMarker(r.Session, binary)
	if name == "" || r.IsolationBinding.Session != r.Session {
		return nil, errors.New("completion witness lacks a run-bound marker identity")
	}
	var marker captureActivity
	for _, a := range r.Activities {
		if a.Subtype != "marker" || a.Name != name {
			continue
		}
		if marker.Start != 0 || !a.Valid || a.Start < uint64(window.Start) || a.Start > uint64(window.End) ||
			a.MarkerFlags != timeline.MarkerInstantaneous ||
			a.ProcessID != uint32(r.TargetPID) || a.Process != uint64(r.TargetPID) || a.ThreadID == 0 {
			return nil, errors.New("completion marker is ambiguous or is outside the target process")
		}
		marker = a
	}
	if marker.Start == 0 {
		return nil, errors.New("run-bound completion marker is missing")
	}

	// Use the latest successful context/device synchronization on the
	// marker's thread. CUPTI must also identify its synchronized context.
	var call captureAPI
	for _, api := range r.APIRecords {
		if !completionSyncAPI(api) || api.ProcessID != marker.ProcessID || api.ThreadID != marker.ThreadID ||
			api.End >= marker.Start || api.Start == 0 || api.End < api.Start {
			continue
		}
		if api.End > call.End {
			call = api
		} else if api.End == call.End && api.Correlation != call.Correlation {
			return nil, errors.New("completion synchronization is ambiguous")
		}
	}
	if call.Correlation == 0 || call.ReturnValue != 0 {
		return nil, errors.New("completion marker lacks a successful device/context synchronization")
	}
	for _, api := range r.APIRecords {
		if api.ProcessID != marker.ProcessID {
			continue
		}
		name := timeline.CallName(api.Domain, api.CallbackID)
		if strings.Contains(name, "GraphLaunch") || !caps.Memsets && strings.Contains(name, "Memset") {
			return nil, fmt.Errorf("completion witness cannot cover %s", name)
		}
		if api.Start == 0 || api.End < api.Start {
			return nil, fmt.Errorf("completion witness cannot place CUDA API %s on the capture clock", name)
		}
		if api.End > call.End && !completionTeardown(name) {
			return nil, fmt.Errorf("CUDA API %s follows the completion synchronization", name)
		}
	}
	var sync captureActivity
	for _, a := range r.Activities {
		if a.Subtype != "sync" || a.Correlation != call.Correlation || a.Process != uint64(marker.ProcessID) {
			continue
		}
		if sync.Context != 0 || !a.Valid || a.Context == 0 || a.Start < call.Start || a.End < a.Start ||
			a.End > call.End || a.SyncType != uint32(cupti.ActivitySynchronizationTypeContextSynchronize) {
			return nil, errors.New("completion synchronization does not identify one CUDA context")
		}
		sync = a
	}
	if sync.Context == 0 {
		return nil, errors.New("completion synchronization has no matching CUPTI context record")
	}
	var gpuWork int
	for _, a := range r.Activities {
		switch a.Subtype {
		case "marker", "sync", "overhead", "external_correlation", "device_active":
			continue
		case "kernel", "memcpy", "memset":
			if a.Process != uint64(marker.ProcessID) || !a.Valid || a.Start == 0 || a.End <= a.Start ||
				a.Start < uint64(window.Start) || a.End > call.End || a.End > sync.End || a.Device != 0 || a.Context != sync.Context ||
				a.GraphID != 0 || a.GraphNodeID != 0 {
				return nil, errors.New("completion synchronization does not cover all recorded GPU work")
			}
			gpuWork++
		default:
			return nil, fmt.Errorf("completion witness cannot classify activity %q", a.Subtype)
		}
	}
	if gpuWork == 0 {
		return nil, errors.New("completion witness has no recorded GPU work")
	}
	return &captureCompletion{Marker: name, Session: r.Session, BinarySHA256: binary,
		Process: marker.ProcessID, Thread: marker.ThreadID, Context: sync.Context,
		Correlation: call.Correlation, SyncEnd: sync.End, MarkerNanos: marker.Start}, nil
}

func completionTeardown(name string) bool {
	switch name {
	case "cuProfilerStop", "cudaProfilerStop", "cuCtxDestroy", "cuCtxDestroy_v2", "cudaDeviceReset":
		return true
	}
	return false
}

func completionSyncAPI(a captureAPI) bool {
	switch a.Domain {
	case "driver":
		return a.CallbackID == uint32(cupti.DriverCBIDCuCtxSynchronize) ||
			a.CallbackID == uint32(cupti.DriverCBIDCuCtxSynchronizeV2)
	case "runtime":
		return a.CallbackID == uint32(cupti.RuntimeCBIDCudaDeviceSynchronizeV3020)
	}
	return false
}
