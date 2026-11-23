// SPDX-License-Identifier: Apache-2.0

package calibrate

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// Provenance labels separating measured hardware data from analytical or
// synthetic figures.
const (
	EvidenceMeasured   = "MEASURED"
	EvidenceDerived    = "DERIVED"
	EvidenceGenerated  = "GENERATED"
	EvidenceUnmeasured = "UNMEASURED"
)

// VRAMSummary reports analytical or measured weight memory footprints against
// a BF16 baseline.
type VRAMSummary struct {
	BF16Bytes        int64   `json:"bf16_bytes"`
	QuantBytes       int64   `json:"quant_bytes"`
	ScaleBytes       int64   `json:"scale_bytes"`
	TotalQuantBytes  int64   `json:"total_quant_bytes"`
	CompressionRatio float64 `json:"compression_ratio"`
	SavedPct         float64 `json:"saved_pct"`
	EvidenceLabel    string  `json:"evidence_label,omitempty"`
}

// SummarizeVRAM aggregates BF16 vs quantized payload and scale byte counts
// across layers. The returned summary is labeled [EvidenceDerived].
func SummarizeVRAM(layers []*CalibratedLinear) VRAMSummary {
	var s VRAMSummary
	s.EvidenceLabel = EvidenceDerived
	for _, l := range layers {
		if l == nil {
			continue
		}
		s.BF16Bytes += l.BaseBF16Bytes
		s.QuantBytes += l.QuantPayloadBytes
		s.ScaleBytes += l.QuantScaleBytes
	}
	s.TotalQuantBytes = s.QuantBytes + s.ScaleBytes
	if s.TotalQuantBytes > 0 {
		s.CompressionRatio = float64(s.BF16Bytes) / float64(s.TotalQuantBytes)
	}
	if s.BF16Bytes > 0 {
		s.SavedPct = 100.0 * (1.0 - float64(s.TotalQuantBytes)/float64(s.BF16Bytes))
	}
	return s
}

// LatencyBench records an optional device-timed latency and VRAM comparison.
// On hosts without a native GPU measurement, EvidenceLabel must be
// [EvidenceUnmeasured] and timing fields stay zero.
type LatencyBench struct {
	EvidenceLabel  string  `json:"evidence_label"`
	Device         string  `json:"device,omitempty"`
	Arch           string  `json:"arch,omitempty"`
	Driver         string  `json:"driver,omitempty"`
	CUDAVersion    string  `json:"cuda_version,omitempty"`
	Workload       string  `json:"workload,omitempty"`
	BaseMedianUS   float64 `json:"base_median_us,omitempty"`
	QuantMedianUS  float64 `json:"quant_median_us,omitempty"`
	Speedup        float64 `json:"speedup,omitempty"`
	BaseVRAMBytes  uint64  `json:"base_vram_bytes,omitempty"`
	QuantVRAMBytes uint64  `json:"quant_vram_bytes,omitempty"`
	Note           string  `json:"note,omitempty"`
}

// UnmeasuredLatency constructs a [LatencyBench] explicitly marking hardware
// timings as unmeasured on the host.
func UnmeasuredLatency(workload string) LatencyBench {
	return LatencyBench{
		EvidenceLabel: EvidenceUnmeasured,
		Workload:      workload,
		Note:          "native GPU latency/VRAM measurement pending (requires FP4CALIB_NATIVE=1 under gpu-lock)",
	}
}

// HardwareLatencyStatus reports whether b holds a measured hardware benchmark.
// When b is unmeasured it returns an error wrapping [cuda.ErrHardwarePending].
func HardwareLatencyStatus(b LatencyBench) error {
	if b.EvidenceLabel == EvidenceMeasured {
		if b.Device == "" || b.Arch == "" || b.BaseMedianUS <= 0 || b.QuantMedianUS <= 0 {
			return fmt.Errorf("calibrate: incomplete measured latency record for %q", b.Workload)
		}
		return nil
	}
	return fmt.Errorf("calibrate: latency for %q: %w", b.Workload, cuda.ErrHardwarePending)
}

// MethodComparison summarizes one (Method, Format) configuration in a
// calibration sweep report.
type MethodComparison struct {
	Method             Method      `json:"method"`
	Format             Format      `json:"format"`
	ReconstructionRMSE float64     `json:"reconstruction_rmse"`
	WeightedOutputRMSE float64     `json:"weighted_output_rmse"`
	VRAM               VRAMSummary `json:"vram"`
	Eval               *EvalResult `json:"eval,omitempty"`
}

// PipelineReport captures the end-to-end calibration, perplexity/KL, VRAM,
// and optional native latency summary.
type PipelineReport struct {
	Title         string             `json:"title"`
	ModelSource   string             `json:"model_source,omitempty"`
	EvidenceLabel string             `json:"evidence_label,omitempty"`
	Layers        int                `json:"layers"`
	VRAM          VRAMSummary        `json:"vram"`
	Eval          *EvalResult        `json:"eval,omitempty"`
	Comparisons   []MethodComparison `json:"comparisons,omitempty"`
	Latency       LatencyBench       `json:"latency"`
}

// WriteJSON encodes r as indented JSON with a trailing newline.
func (r *PipelineReport) WriteJSON(w io.Writer) error {
	if r == nil {
		return errors.New("calibrate: nil PipelineReport")
	}
	if w == nil {
		return errors.New("calibrate: nil writer")
	}
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	if err := enc.Encode(r); err != nil {
		return fmt.Errorf("calibrate: encode report JSON: %w", err)
	}
	return nil
}

// WriteMarkdown formats r as a GitHub-flavored Markdown report.
func (r *PipelineReport) WriteMarkdown(w io.Writer) error {
	if r == nil {
		return errors.New("calibrate: nil PipelineReport")
	}
	if w == nil {
		return errors.New("calibrate: nil writer")
	}
	title := r.Title
	if title == "" {
		title = "FP4/INT4 Quantization & Calibration Report"
	}
	if _, err := fmt.Fprintf(w, "# %s\n\n", title); err != nil {
		return err
	}
	if r.ModelSource != "" {
		if _, err := fmt.Fprintf(w, "- **Model source**: %s", r.ModelSource); err != nil {
			return err
		}
		if r.EvidenceLabel != "" {
			if _, err := fmt.Fprintf(w, " (`%s`)", r.EvidenceLabel); err != nil {
				return err
			}
		}
		if _, err := io.WriteString(w, "\n"); err != nil {
			return err
		}
	}
	if _, err := fmt.Fprintf(w, "- **Calibrated linear layers**: %d\n", r.Layers); err != nil {
		return err
	}
	vramLabel := r.VRAM.EvidenceLabel
	if vramLabel == "" {
		vramLabel = EvidenceDerived
	}
	if _, err := fmt.Fprintf(w, "- **VRAM footprint** (`%s`): BF16 %d B -> Quant %d B (payload %d B + scales %d B), **%.2fx** compression (%.1f%% saved)\n",
		vramLabel, r.VRAM.BF16Bytes, r.VRAM.TotalQuantBytes, r.VRAM.QuantBytes, r.VRAM.ScaleBytes, r.VRAM.CompressionRatio, r.VRAM.SavedPct); err != nil {
		return err
	}
	if r.Eval != nil {
		if _, err := fmt.Fprintf(w, "- **Quality** (%d tokens): Base PPL %.4f -> Quant PPL %.4f (Delta %+.4f, Ratio %.4fx), Mean KL %.6f nats, Top-1 %.2f%%\n",
			r.Eval.TokensScored, r.Eval.BasePPL, r.Eval.QuantPPL, r.Eval.DeltaPPL, r.Eval.PPLRatio, r.Eval.MeanKL, 100*r.Eval.Top1Agreement); err != nil {
			return err
		}
	}

	if len(r.Comparisons) > 0 {
		if _, err := io.WriteString(w, "\n## Calibration Method Comparison\n\n"); err != nil {
			return err
		}
		if _, err := io.WriteString(w, "| Format | Method | Weight RMSE | Weighted Out RMSE | Compression | Quant PPL | Delta PPL | Mean KL (nats) | Top-1 |\n"); err != nil {
			return err
		}
		if _, err := io.WriteString(w, "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"); err != nil {
			return err
		}
		for _, c := range r.Comparisons {
			if c.Eval != nil {
				if _, err := fmt.Fprintf(w, "| %s | %s | %.6f | %.6f | %.2fx | %.4f | %+.4f | %.6f | %.2f%% |\n",
					c.Format, c.Method, c.ReconstructionRMSE, c.WeightedOutputRMSE, c.VRAM.CompressionRatio,
					c.Eval.QuantPPL, c.Eval.DeltaPPL, c.Eval.MeanKL, 100*c.Eval.Top1Agreement); err != nil {
					return err
				}
			} else {
				if _, err := fmt.Fprintf(w, "| %s | %s | %.6f | %.6f | %.2fx | - | - | - | - |\n",
					c.Format, c.Method, c.ReconstructionRMSE, c.WeightedOutputRMSE, c.VRAM.CompressionRatio); err != nil {
					return err
				}
			}
		}
	}

	latLabel := r.Latency.EvidenceLabel
	if latLabel == "" {
		latLabel = EvidenceUnmeasured
	}
	if _, err := fmt.Fprintf(w, "\n## Hardware Latency & VRAM Benchmark (`%s`)\n\n", latLabel); err != nil {
		return err
	}
	if latLabel == EvidenceMeasured {
		if _, err := fmt.Fprintf(w, "- **Target**: %s (%s), driver %s, CUDA %s\n", r.Latency.Device, r.Latency.Arch, r.Latency.Driver, r.Latency.CUDAVersion); err != nil {
			return err
		}
		if _, err := fmt.Fprintf(w, "- **Workload**: %s\n", r.Latency.Workload); err != nil {
			return err
		}
		if _, err := fmt.Fprintf(w, "- **Median latency**: Base %.3f us -> Quant %.3f us (**%.2fx** speedup)\n", r.Latency.BaseMedianUS, r.Latency.QuantMedianUS, r.Latency.Speedup); err != nil {
			return err
		}
		if r.Latency.BaseVRAMBytes > 0 {
			if _, err := fmt.Fprintf(w, "- **Device VRAM allocated**: Base %d B -> Quant %d B\n", r.Latency.BaseVRAMBytes, r.Latency.QuantVRAMBytes); err != nil {
				return err
			}
		}
	} else {
		note := r.Latency.Note
		if note == "" {
			note = "native GPU latency/VRAM not measured on host"
		}
		if _, err := fmt.Fprintf(w, "- %s\n", note); err != nil {
			return err
		}
	}
	return nil
}
