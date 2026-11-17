package servesettings

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// Resolve returns the effective tracing settings without changing the resource.
// An empty mode leaves the existing switches in charge.
func (t Tracing) Resolve() (Tracing, error) {
	sample, err := cudaprof.ParseTraceSample(t.Sample)
	if err != nil {
		return t, fmt.Errorf("trace.sample: %w", err)
	}
	if sample.Kind == cudaprof.SampleEvery && sample.N > 1e9 {
		return t, fmt.Errorf("trace.sample every interval outside 1..1000000000")
	}

	if t.Mode == "" && t.RequestsEnabled && (t.IKETEnabled || t.IKETOTLPOut != "" || t.IKETPerfettoOut != "") {
		return t, fmt.Errorf("request tracing cannot share continuous IKET buffers")
	}
	if t.Mode == "" {
		if t.Out != "" {
			return t, fmt.Errorf("trace.out requires trace.mode")
		}
		if sample.Kind == cudaprof.SampleRequest || sample.Kind == cudaprof.SampleTail {
			return t, fmt.Errorf("trace.sample=%s requires an IKET trace.mode", sample)
		}
		if sample.Kind != cudaprof.SampleAll && !t.IKETEnabled && t.IKETOTLPOut == "" && t.IKETPerfettoOut == "" {
			return t, fmt.Errorf("trace.sample=%s requires IKET tracing", sample)
		}
		if t.IKETEnabled && t.IKETOTLPOut == "" && t.IKETPerfettoOut == "" {
			return t, fmt.Errorf("trace.iket_enabled requires an OTLP or Perfetto output")
		}
		return t, nil
	}
	mode, err := cudaprof.ParseTraceMode(t.Mode)
	if err != nil {
		return t, fmt.Errorf("trace.mode: %w", err)
	}
	t.Telemetry = t.Telemetry || mode.Telemetry()
	if !mode.IKET() {
		if t.IKETEnabled || t.IKETSubStages || t.IKETAllWarps || t.IKETOptions != "" || t.IKETOTLPOut != "" || t.IKETPerfettoOut != "" || t.RequestsEnabled {
			return t, fmt.Errorf("trace.mode=%s compiles IKET out but IKET or request tracing was selected", mode)
		}
		if sample.Kind != cudaprof.SampleAll {
			return t, fmt.Errorf("trace.sample=%s requires an IKET trace.mode", sample)
		}
		switch mode {
		case cudaprof.TraceModeOff:
			if t.StepLogPath != "" {
				return t, fmt.Errorf("trace.mode=off contradicts serve.step_log_path")
			}
		case cudaprof.TraceModeStep:
			if t.Out != "" && t.StepLogPath != "" && t.Out != t.StepLogPath {
				return t, fmt.Errorf("trace.out and serve.step_log_path name different step logs")
			}
			if t.Out != "" {
				t.StepLogPath = t.Out
			}
			if t.StepLogPath == "" {
				return t, fmt.Errorf("trace.mode=step requires trace.out or serve.step_log_path")
			}
			return t, nil
		}
		if t.Out != "" {
			return t, fmt.Errorf("trace.mode=%s has no in-process output for trace.out", mode)
		}
		return t, nil
	}
	if t.IKETAllWarps && mode != cudaprof.TraceModeIKETWarps {
		return t, fmt.Errorf("trace.iket_all_warps contradicts trace.mode=%s", mode)
	}
	if t.IKETSubStages && mode == cudaprof.TraceModeIKETKernel {
		return t, fmt.Errorf("trace.iket_substages contradicts trace.mode=iket-kernel")
	}
	if err := checkModeOptions(mode, t.IKETOptions); err != nil {
		return t, err
	}
	level := "exemplar"
	switch mode {
	case cudaprof.TraceModeIKETKernel:
		level = "kernel"
	case cudaprof.TraceModeIKETWarps:
		level = "all_warps"
	}
	t.IKETOptions = "level=" + level + ";" + t.IKETOptions
	if sample.Kind == cudaprof.SampleRequest || sample.Kind == cudaprof.SampleTail {
		if t.IKETEnabled || t.IKETOTLPOut != "" || t.IKETPerfettoOut != "" {
			return t, fmt.Errorf("trace.sample=%s contradicts continuous IKET tracing or output", sample)
		}
		if sample.Kind == cudaprof.SampleRequest {
			if t.Out != "" {
				t.RequestsDir = t.Out
			}
			if t.RequestsDir == "" {
				return t, fmt.Errorf("trace.sample=request requires trace.out or trace.requests_dir")
			}
			t.RequestsEnabled = true
		} else if t.RequestsEnabled || t.Out != "" {
			return t, fmt.Errorf("trace.sample=tail uses trace.flight_dir and cannot combine request tracing or trace.out")
		}
		return t, nil
	}
	if t.RequestsEnabled {
		return t, fmt.Errorf("trace.requests_enabled under trace.mode=%s requires trace.sample=request", mode)
	}
	if t.Out != "" && t.IKETOTLPOut != "" && t.Out != t.IKETOTLPOut {
		return t, fmt.Errorf("trace.out and trace.iket_otlp_out name different OTLP outputs")
	}
	if t.Out != "" {
		t.IKETOTLPOut = t.Out
	}
	if t.IKETOTLPOut == "" && t.IKETPerfettoOut == "" {
		return t, fmt.Errorf("trace.mode=%s requires an OTLP or Perfetto output", mode)
	}
	t.IKETEnabled = true
	return t, nil
}

func checkModeOptions(mode cudaprof.TraceMode, raw string) error {
	for _, token := range strings.FieldsFunc(raw, func(r rune) bool { return r == ';' || r == ',' }) {
		token = strings.ToLower(strings.TrimSpace(token))
		if token == "" {
			continue
		}
		if mode == cudaprof.TraceModeIKETKernel && (token == "sub" || token == "iket=sub" || token == "iket:sub" || token == "sub_stages=true" || token == "substages=true") {
			return fmt.Errorf("trace.iket_options sub-stages contradict trace.mode=iket-kernel")
		}
		key, value, has := strings.Cut(token, "=")
		if !has {
			key, value, has = strings.Cut(token, ":")
		}
		if !has {
			key, value = "level", token
		}
		if mode == cudaprof.TraceModeIKETKernel && (key == "sub_stages" || key == "substages") && (value == "true" || value == "1" || value == "on" || value == "yes") {
			return fmt.Errorf("trace.iket_options sub-stages contradict trace.mode=iket-kernel")
		}
		if key != "level" && key != "granularity" && key != "mode" && key != "iket" {
			continue
		}
		var kind cudaprof.TraceMode
		switch value {
		case "step", "layer", "layers", "kernel", "kernels":
			kind = cudaprof.TraceModeIKETKernel
		case "exemplar", "stage", "stages", "default", "slowest_warp":
			kind = cudaprof.TraceModeIKETStage
		case "all_warps", "all-warps", "warps", "full":
			kind = cudaprof.TraceModeIKETWarps
		default:
			continue
		}
		if kind != mode {
			return fmt.Errorf("trace.iket_options level=%s contradicts trace.mode=%s", value, mode)
		}
	}
	return nil
}
