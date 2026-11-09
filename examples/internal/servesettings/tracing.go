package servesettings

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
)

// Resolve returns the effective tracing settings without changing the resource.
// An empty mode leaves the existing switches in charge.
func (t Tracing) Resolve() (Tracing, error) {
	sample, err := cudaotlp.ParseTraceSample(t.Sample)
	if err != nil {
		return t, fmt.Errorf("trace.sample: %w", err)
	}
	if sample.Kind == cudaotlp.SampleEvery && sample.N > 1e9 {
		return t, fmt.Errorf("trace.sample every interval outside 1..1000000000")
	}
	if sample.Kind == cudaotlp.SampleEvery && t.BaselineSampleOneInN > 1000000000/sample.N {
		return t, fmt.Errorf("trace.sample and baseline sampling product exceeds 1000000000")
	}
	if t.Mode == "" && t.RequestsEnabled && (t.IKETEnabled || t.IKETOTLPOut != "" || t.IKETPerfettoOut != "") {
		return t, fmt.Errorf("request tracing cannot share continuous IKET buffers")
	}
	if t.Mode == "" {
		if t.Out != "" {
			return t, fmt.Errorf("trace.out requires trace.mode")
		}
		if sample.Kind == cudaotlp.SampleRequest || sample.Kind == cudaotlp.SampleTail {
			return t, fmt.Errorf("trace.sample=%s requires an IKET trace.mode", sample)
		}
		if sample.Kind != cudaotlp.SampleAll && !t.IKETEnabled && t.IKETOTLPOut == "" && t.IKETPerfettoOut == "" {
			return t, fmt.Errorf("trace.sample=%s requires IKET tracing", sample)
		}
		if t.IKETEnabled && t.IKETOTLPOut == "" && t.IKETPerfettoOut == "" {
			return t, fmt.Errorf("trace.iket_enabled requires an OTLP or Perfetto output")
		}
		return t, nil
	}
	mode, err := cudaotlp.ParseTraceMode(t.Mode)
	if err != nil {
		return t, fmt.Errorf("trace.mode: %w", err)
	}
	t.Telemetry = t.Telemetry || mode.Telemetry()
	if !mode.IKET() {
		if t.IKETEnabled || t.IKETSubStages || t.IKETAllWarps || t.IKETOptions != "" || t.IKETOTLPOut != "" || t.IKETPerfettoOut != "" || t.RequestsEnabled {
			return t, fmt.Errorf("trace.mode=%s compiles IKET out but IKET or request tracing was selected", mode)
		}
		if sample.Kind != cudaotlp.SampleAll {
			return t, fmt.Errorf("trace.sample=%s requires an IKET trace.mode", sample)
		}
		switch mode {
		case cudaotlp.TraceModeOff:
			if t.StepLogPath != "" {
				return t, fmt.Errorf("trace.mode=off contradicts serve.step_log_path")
			}
		case cudaotlp.TraceModeStep:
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
	if t.IKETAllWarps && mode != cudaotlp.TraceModeIKETWarps {
		return t, fmt.Errorf("trace.iket_all_warps contradicts trace.mode=%s", mode)
	}
	if t.IKETSubStages && mode == cudaotlp.TraceModeIKETKernel {
		return t, fmt.Errorf("trace.iket_substages contradicts trace.mode=iket-kernel")
	}
	if err := checkModeOptions(mode, t.IKETOptions); err != nil {
		return t, err
	}
	level := "exemplar"
	switch mode {
	case cudaotlp.TraceModeIKETKernel:
		level = "kernel"
	case cudaotlp.TraceModeIKETWarps:
		level = "all_warps"
	}
	t.IKETOptions = "level=" + level + ";" + t.IKETOptions
	if sample.Kind == cudaotlp.SampleRequest || sample.Kind == cudaotlp.SampleTail {
		if t.IKETEnabled || t.IKETOTLPOut != "" || t.IKETPerfettoOut != "" {
			return t, fmt.Errorf("trace.sample=%s contradicts continuous IKET tracing or output", sample)
		}
		if sample.Kind == cudaotlp.SampleRequest {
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

func checkModeOptions(mode cudaotlp.TraceMode, raw string) error {
	for _, token := range strings.FieldsFunc(raw, func(r rune) bool { return r == ';' || r == ',' }) {
		token = strings.ToLower(strings.TrimSpace(token))
		if token == "" {
			continue
		}
		if mode == cudaotlp.TraceModeIKETKernel && (token == "sub" || token == "iket=sub" || token == "iket:sub" || token == "sub_stages=true" || token == "substages=true") {
			return fmt.Errorf("trace.iket_options sub-stages contradict trace.mode=iket-kernel")
		}
		key, value, has := strings.Cut(token, "=")
		if !has {
			key, value, has = strings.Cut(token, ":")
		}
		if !has {
			key, value = "level", token
		}
		if mode == cudaotlp.TraceModeIKETKernel && (key == "sub_stages" || key == "substages") && (value == "true" || value == "1" || value == "on" || value == "yes") {
			return fmt.Errorf("trace.iket_options sub-stages contradict trace.mode=iket-kernel")
		}
		if key != "level" && key != "granularity" && key != "mode" && key != "iket" {
			continue
		}
		var kind cudaotlp.TraceMode
		switch value {
		case "step", "layer", "layers", "kernel", "kernels":
			kind = cudaotlp.TraceModeIKETKernel
		case "exemplar", "stage", "stages", "default", "slowest_warp":
			kind = cudaotlp.TraceModeIKETStage
		case "all_warps", "all-warps", "warps", "full":
			kind = cudaotlp.TraceModeIKETWarps
		default:
			continue
		}
		if kind != mode {
			return fmt.Errorf("trace.iket_options level=%s contradicts trace.mode=%s", value, mode)
		}
	}
	return nil
}
