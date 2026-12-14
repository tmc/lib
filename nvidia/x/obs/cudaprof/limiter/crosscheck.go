package limiter

import (
	"errors"
	"fmt"
	"math"
	"strings"
)

// ByteCounterSource names the hardware counter backing a memory traffic
// measurement. On coherent SoCs such as NVIDIA GB10, no dram__ unit exists
// and lts__t_sectors_srcunit_tex_lookup_miss.sum * 32 B serves as an upper
// bound proxy; callers must preserve this label when reporting byte counts.
type ByteCounterSource string

const (
	// ByteSourceDRAM indicates direct DRAM byte counters (dram__bytes.sum or
	// dram__bytes_read.sum + dram__bytes_write.sum).
	ByteSourceDRAM ByteCounterSource = "dram__bytes"

	// ByteSourceL2MissProxy indicates L2 texture-miss sectors multiplied by
	// 32 bytes (lts__t_sectors_srcunit_tex_lookup_miss.sum * 32). On coherent
	// SoCs like GB10 without a dram__ unit, this is an upper bound on memory
	// traffic.
	ByteSourceL2MissProxy ByteCounterSource = "l2_miss_proxy"

	// ByteSourceNone indicates that neither DRAM nor L2-miss byte counters
	// were present in the metric map.
	ByteSourceNone ByteCounterSource = "none"
)

// CrossCheckFlag identifies a discrepancy between hardware counters and the
// analytic roofline declaration for a kernel.
type CrossCheckFlag string

const (
	// FlagBytesExceedAlg fires when measured_bytes > overshoot_ratio * alg_bytes
	// (default 1.10), indicating unmodeled traffic, spills, poor coalescing,
	// or an under-counted analytic byte model.
	FlagBytesExceedAlg CrossCheckFlag = "measured_bytes_exceed_alg"

	// FlagBytesBelowAlg fires when undershoot_ratio > 0 and
	// measured_bytes < undershoot_ratio * alg_bytes (for example in a
	// positive-control streaming copy check).
	FlagBytesBelowAlg CrossCheckFlag = "measured_bytes_below_alg"

	// FlagOverCeilingTFLOPS fires when achieved_TFLOPS > peak_TFLOPS, which
	// is physically impossible and indicates an inflated FLOPs formula or
	// wrong duration.
	FlagOverCeilingTFLOPS CrossCheckFlag = "achieved_tflops_exceed_peak"

	// FlagNoByteCounter fires when AlgBytes > 0 but no DRAM or L2-miss byte
	// counter is available in Metrics.
	FlagNoByteCounter CrossCheckFlag = "missing_byte_counter"
)

// DefaultByteOvershootRatio is the default threshold above which
// measured_bytes / alg_bytes raises FlagBytesExceedAlg.
const DefaultByteOvershootRatio = 1.10

// CrossCheckInput supplies the analytic roofline declaration and collected
// CUPTI range-profiler metrics for one kernel launch.
type CrossCheckInput struct {
	Kernel string `json:"kernel"`

	// AlgBytes is the declared algorithmic memory traffic in bytes for one
	// launch (must be >= 0).
	AlgBytes float64 `json:"alg_bytes"`

	// AlgFLOPs is the declared algorithmic floating-point operations for one
	// launch (optional, >= 0).
	AlgFLOPs float64 `json:"alg_flops,omitempty"`

	// DurationNs is the measured kernel duration in nanoseconds. If <= 0,
	// CrossCheck falls back to gpu__time_duration.sum / .avg in Metrics.
	DurationNs float64 `json:"duration_ns,omitempty"`

	// PeakTFLOPS is the device compute ceiling in TFLOP/s for the kernel's
	// precision (optional, > 0 enables the over-ceiling check).
	PeakTFLOPS float64 `json:"peak_tflops,omitempty"`

	// Metrics holds native CUPTI range-profiler metric values.
	Metrics map[string]float64 `json:"metrics"`

	// ByteOvershootRatio overrides DefaultByteOvershootRatio (1.10) when > 0.
	ByteOvershootRatio float64 `json:"byte_overshoot_ratio,omitempty"`

	// ByteUndershootRatio, when > 0 (e.g. 0.90), flags measured_bytes below
	// ByteUndershootRatio * AlgBytes.
	ByteUndershootRatio float64 `json:"byte_undershoot_ratio,omitempty"`
}

// CrossCheckReport records the hardware-counter cross-check against an
// analytic roofline declaration.
type CrossCheckReport struct {
	Kernel           string            `json:"kernel"`
	ByteSource       ByteCounterSource `json:"byte_source"`
	ByteMetricNames  []string          `json:"byte_metric_names,omitempty"`
	ByteUpperBound   bool              `json:"byte_upper_bound"`
	MeasuredBytes    float64           `json:"measured_bytes"`
	AlgBytes         float64           `json:"alg_bytes"`
	BytesRatio       float64           `json:"bytes_ratio"`
	DurationNs       float64           `json:"duration_ns,omitempty"`
	MeasuredGBs      float64           `json:"measured_gbs,omitempty"`
	AlgFLOPs         float64           `json:"alg_flops,omitempty"`
	AchievedTFLOPS   float64           `json:"achieved_tflops,omitempty"`
	PeakTFLOPS       float64           `json:"peak_tflops,omitempty"`
	TensorPipePct    float64           `json:"tensor_pipe_pct"`
	TensorMetricName string            `json:"tensor_metric_name,omitempty"`
	Flags            []CrossCheckFlag  `json:"flags,omitempty"`
	Notes            []string          `json:"notes,omitempty"`
}

// Pass reports whether no cross-check discrepancy flags were raised.
func (r *CrossCheckReport) Pass() bool {
	return r != nil && len(r.Flags) == 0
}

// CrossCheck validates a kernel's analytic byte and FLOP declarations against
// collected CUPTI range-profiler metrics. It labels byte measurements as
// either dram__bytes or l2_miss_proxy (upper bound on coherent SoCs such as
// GB10) and extracts sm__pipe_tensor_* activity when present.
func CrossCheck(in CrossCheckInput) (*CrossCheckReport, error) {
	if strings.TrimSpace(in.Kernel) == "" {
		return nil, errors.New("crosscheck: empty kernel name")
	}
	if in.AlgBytes < 0 || math.IsNaN(in.AlgBytes) || math.IsInf(in.AlgBytes, 0) {
		return nil, fmt.Errorf("crosscheck %s: invalid alg_bytes %g", in.Kernel, in.AlgBytes)
	}
	if in.AlgFLOPs < 0 || math.IsNaN(in.AlgFLOPs) || math.IsInf(in.AlgFLOPs, 0) {
		return nil, fmt.Errorf("crosscheck %s: invalid alg_flops %g", in.Kernel, in.AlgFLOPs)
	}
	if in.PeakTFLOPS < 0 || math.IsNaN(in.PeakTFLOPS) || math.IsInf(in.PeakTFLOPS, 0) {
		return nil, fmt.Errorf("crosscheck %s: invalid peak_tflops %g", in.Kernel, in.PeakTFLOPS)
	}
	overshoot := in.ByteOvershootRatio
	if overshoot <= 0 {
		overshoot = DefaultByteOvershootRatio
	}

	rep := &CrossCheckReport{
		Kernel:        in.Kernel,
		ByteSource:    ByteSourceNone,
		AlgBytes:      in.AlgBytes,
		AlgFLOPs:      in.AlgFLOPs,
		PeakTFLOPS:    in.PeakTFLOPS,
		TensorPipePct: -1,
	}

	// 1. Duration (caller-supplied or from CUPTI duration metric).
	dur := in.DurationNs
	if dur <= 0 {
		if _, v, ok := first(in.Metrics, durationMetrics); ok && v > 0 {
			dur = v
		}
	}
	rep.DurationNs = dur

	// 2. Memory traffic: prefer dram__bytes, fall back to GB10 l2_miss_proxy.
	if name, v, ok := first(in.Metrics, dramBytesMetrics); ok {
		rep.ByteSource = ByteSourceDRAM
		rep.ByteMetricNames = []string{name}
		rep.MeasuredBytes = v
	} else if r, okR := in.Metrics[dramReadWrite[0]]; okR {
		if w, okW := in.Metrics[dramReadWrite[1]]; okW {
			rep.ByteSource = ByteSourceDRAM
			rep.ByteMetricNames = append([]string(nil), dramReadWrite...)
			rep.MeasuredBytes = r + w
		}
	}
	if rep.ByteSource == ByteSourceNone {
		if sec, ok := in.Metrics[l2MissMetric]; ok {
			rep.ByteSource = ByteSourceL2MissProxy
			rep.ByteMetricNames = []string{l2MissMetric}
			rep.ByteUpperBound = true
			rep.MeasuredBytes = sec * 32.0
			rep.Notes = append(rep.Notes,
				"byte count uses l2_miss_proxy (lts__t_sectors_srcunit_tex_lookup_miss.sum * 32 B); upper bound on coherent SoCs without dram__ counters")
		} else if r, okR := in.Metrics[l2MissReadWrite[0]]; okR {
			if w, okW := in.Metrics[l2MissReadWrite[1]]; okW {
				rep.ByteSource = ByteSourceL2MissProxy
				rep.ByteMetricNames = append([]string(nil), l2MissReadWrite...)
				rep.ByteUpperBound = true
				rep.MeasuredBytes = (r + w) * 32.0
				rep.Notes = append(rep.Notes,
					"byte count uses l2_miss_proxy (read+write L2 miss sectors * 32 B); upper bound on coherent SoCs without dram__ counters")
			}
		}
	}

	// 3. Tensor pipe activity.
	if name, v, ok := first(in.Metrics, tensorMetrics); ok {
		rep.TensorPipePct = v
		rep.TensorMetricName = name
	}

	// 4. Derived rates and flags.
	if rep.DurationNs > 0 && rep.ByteSource != ByteSourceNone {
		// bytes / ns == GB/s (decimal, 1e9 B/s).
		rep.MeasuredGBs = rep.MeasuredBytes / rep.DurationNs
	}
	if in.AlgBytes > 0 {
		if rep.ByteSource == ByteSourceNone {
			rep.Flags = append(rep.Flags, FlagNoByteCounter)
		} else {
			rep.BytesRatio = rep.MeasuredBytes / in.AlgBytes
			if rep.BytesRatio > overshoot {
				rep.Flags = append(rep.Flags, FlagBytesExceedAlg)
			}
			if in.ByteUndershootRatio > 0 && rep.BytesRatio < in.ByteUndershootRatio {
				rep.Flags = append(rep.Flags, FlagBytesBelowAlg)
			}
		}
	}
	if in.AlgFLOPs > 0 && rep.DurationNs > 0 {
		// FLOPs / (ns * 1e3) == TFLOP/s (1e12 FLOP/s).
		rep.AchievedTFLOPS = in.AlgFLOPs / (rep.DurationNs * 1e3)
		if in.PeakTFLOPS > 0 && rep.AchievedTFLOPS > in.PeakTFLOPS {
			rep.Flags = append(rep.Flags, FlagOverCeilingTFLOPS)
		}
	}
	return rep, nil
}
