package main

import (
	"encoding/json"
	"strings"

	obs_cudaprof "github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

const (
	profilerModeNode       = "node"
	profilerModeGraph      = "graph"
	profilerModePMSampling = "pm-sampling"
	profilerModeOff        = "off"
)

// RunIdentity joins a capture, summary, fleet sample, and OTLP trace 1:1 with
// its load-test row. ProfilerMode keeps profiled captures from being mixed
// into unprofiled throughput tables, and GenerationID distinguishes in-Pod
// process restarts that share a PodUID.
type RunIdentity struct {
	RunID         string `json:"run_id,omitempty"`
	HarnessCommit string `json:"harness_commit,omitempty"`
	PodUID        string `json:"pod_uid,omitempty"`
	ProfilerMode  string `json:"profiler_mode,omitempty"`
	GenerationID  string `json:"generation_id,omitempty"`
}

// IsZero reports whether every identity field is unset.
func (r RunIdentity) IsZero() bool {
	return r == (RunIdentity{})
}

func (r RunIdentity) normalize() RunIdentity {
	return RunIdentity{
		RunID:         strings.TrimSpace(r.RunID),
		HarnessCommit: strings.TrimSpace(r.HarnessCommit),
		PodUID:        strings.TrimSpace(r.PodUID),
		ProfilerMode:  strings.TrimSpace(r.ProfilerMode),
		GenerationID:  strings.TrimSpace(r.GenerationID),
	}
}

func (r RunIdentity) orNil() *RunIdentity {
	r = r.normalize()
	if r.IsZero() {
		return nil
	}
	return &r
}

// resolveRunIdentity fills unset fields of explicit from environment variables
// and attaches profilerMode when explicit.ProfilerMode is empty.
//
// Explicit CLI flags always take precedence over environment variables.
// PodUID checks CUDAPROF_POD_UID before the standard Kubernetes POD_UID.
func resolveRunIdentity(explicit RunIdentity, getenv func(string) string, profilerMode string) RunIdentity {
	out := explicit.normalize()
	if getenv != nil {
		if out.RunID == "" {
			out.RunID = strings.TrimSpace(getenv("CUDAPROF_RUN_ID"))
		}
		if out.HarnessCommit == "" {
			out.HarnessCommit = strings.TrimSpace(getenv("CUDAPROF_HARNESS_COMMIT"))
		}
		if out.PodUID == "" {
			out.PodUID = strings.TrimSpace(getenv("CUDAPROF_POD_UID"))
		}
		if out.PodUID == "" {
			out.PodUID = strings.TrimSpace(getenv("POD_UID"))
		}
		if out.GenerationID == "" {
			out.GenerationID = strings.TrimSpace(getenv("CUDAPROF_GENERATION_ID"))
		}
	}
	if out.ProfilerMode == "" {
		out.ProfilerMode = strings.TrimSpace(profilerMode)
	}
	return out
}

// deriveCaptureProfilerMode derives profiler_mode from capture options.
func deriveCaptureProfilerMode(o captureOptions) string {
	if o.NoInject {
		return profilerModeOff
	}
	if o.PMSampling {
		return profilerModePMSampling
	}
	if o.GraphTrace == graphTraceNodeSampled {
		return string(graphTraceNodeSampled)
	}
	if o.GraphTrace == graphTraceNode {
		return profilerModeNode
	}
	return profilerModeGraph
}

// deriveSGLangProfilerMode derives profiler_mode for the SGLang workload driver.
func deriveSGLangProfilerMode(cfg sglangConfig, getenv func(string) string) string {
	if getenv != nil {
		if v := strings.TrimSpace(getenv("CUDAPROF_PROFILER_MODE")); v != "" {
			return v
		}
	}
	if !cfg.ProfileEndpoints {
		return profilerModeOff
	}
	return ""
}

// extractCaptureRunIdentity reads status.run_identity from capture-status.json.
func extractCaptureRunIdentity(cap *obs_cudaprof.Capture) *RunIdentity {
	if cap == nil {
		return nil
	}
	raw, ok := cap.Files["capture-status.json"]
	if !ok || len(raw) == 0 {
		return nil
	}
	var env struct {
		Status struct {
			RunIdentity *RunIdentity `json:"run_identity"`
		} `json:"status"`
	}
	if json.Unmarshal(raw, &env) != nil || env.Status.RunIdentity == nil {
		return nil
	}
	return env.Status.RunIdentity.orNil()
}

func applyRunIdentityToFleetSample(s *advise.FleetSample, id *RunIdentity) {
	if s == nil || id == nil {
		return
	}
	if s.RunID == "" {
		s.RunID = id.RunID
	}
	if s.HarnessCommit == "" {
		s.HarnessCommit = id.HarnessCommit
	}
	if s.PodUID == "" {
		s.PodUID = id.PodUID
	}
	if s.ProfilerMode == "" {
		s.ProfilerMode = id.ProfilerMode
	}
	if s.GenerationID == "" {
		s.GenerationID = id.GenerationID
	}
}
