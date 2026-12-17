// Copyright 2026 The Authors. All rights reserved.

package obsmodel

import (
	"bytes"
	"math"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

func testGB10ModelWithSecondaryRoofs(t *testing.T) *Model {
	t.Helper()
	rec := DeviceCeilingRecord{
		Version:       DeviceCeilingRecordVersion,
		Host:          "spark-31db",
		Device:        gb10Device(t),
		Architecture:  "sm_121a",
		SMCount:       48,
		Commit:        "testcommit",
		Date:          "2026-12-08",
		Residency:     DeviceResident,
		MaxSMClockMHz: 3003,
		BF16Tensor: CeilingMeasurement{
			Value:      88.48,
			Unit:       "TFLOP/s",
			Method:     "cublasGemmEx 8192^3 BF16->FP32",
			Provenance: Measured,
		},
		FP32FMA: CeilingMeasurement{
			Value:      229.02,
			Unit:       "TFLOP/s",
			Method:     "NVRTC fp32_fma_kernel",
			Provenance: Measured,
		},
		DRAMRead: CeilingMeasurement{
			Value:      239.6,
			Unit:       "GB/s",
			Method:     "float4 4GiB streaming read",
			Provenance: Measured,
		},
		DRAMWrite: CeilingMeasurement{
			Value:      196.04,
			Unit:       "GB/s",
			Method:     "float4 512MiB streaming write",
			Provenance: Measured,
		},
		DRAMCopy: CeilingMeasurement{
			Value:      214.45,
			Unit:       "GB/s",
			Method:     "float4 512MiB copy",
			Provenance: Measured,
		},
		DRAMTriad: CeilingMeasurement{
			Value:      218.36,
			Unit:       "GB/s",
			Method:     "float4 768MiB triad",
			Provenance: Measured,
		},
		L2Read: CeilingMeasurement{
			Value:      1944.51,
			Unit:       "GB/s",
			Method:     "float4 8MiB L2 read",
			Provenance: Measured,
		},
	}
	c, err := rec.ToCeiling()
	if err != nil {
		t.Fatalf("ToCeiling: %v", err)
	}
	return NewModelWithCeiling(c)
}

func TestRenderStepRooflineBandwidthSlopesAndGapBar(t *testing.T) {
	m := testGB10ModelWithSecondaryRoofs(t)
	phases := []PhaseSpec{
		{
			Name:       "lm_head+ce",
			Arm:        "go",
			Precision:  BF16Tensor,
			FLOPs:      206.571e12,
			MinBytes:   7.90e9,
			AlgBytes:   44.80e9,
			MeasuredMs: 4765.887,
			RefMs:      5729.3,
		},
		{
			Name:       "norms_rope_swiglu",
			Arm:        "go",
			Precision:  FP32,
			FLOPs:      0.40e12,
			MinBytes:   12.88e9,
			AlgBytes:   170.00e9,
			MeasuredMs: 873.942,
			RefMs:      1614.1,
		},
	}
	rep, err := EvaluateStep(m, 5700.0, phases)
	if err != nil {
		t.Fatalf("EvaluateStep: %v", err)
	}
	arms := []ArmSeries{{Name: "Go", Phases: rep.Phases}}

	var svgBuf bytes.Buffer
	if err := RenderStepRooflineSVG(&svgBuf, "GB10 Bandwidth Test", m, BF16Tensor, arms); err != nil {
		t.Fatalf("RenderStepRooflineSVG: %v", err)
	}
	svg := svgBuf.String()

	// Secondary roof slopes and subtitle must be rendered when populated on Ceiling.
	for _, want := range []string{
		"norms_rope_swiglu [fp32]",
		"fp32 peak 229.02 TFLOP/s",
		"bf16_tensor peak 88.48 TFLOP/s",
		"L2 1944.5 GB/s",
		"Triad 218.4 GB/s",
		"Copy 214.4 GB/s",
		"194.5 GB/s",
		"81.2% DRAM BW",
		"89.1% triad",
	} {
		if !strings.Contains(svg, want) {
			t.Errorf("SVG missing %q", want)
		}
	}

	// Render HTML without hints: columns, Gap to SOL bar, and bandwidth saturation.
	var htmlBuf bytes.Buffer
	if err := RenderStepRooflineHTML(&htmlBuf, "GB10 Bandwidth Test", m, BF16Tensor, rep, arms); err != nil {
		t.Fatalf("RenderStepRooflineHTML: %v", err)
	}
	htmlOut := htmlBuf.String()
	for _, want := range []string{
		"<th>Precision</th>",
		"<td>fp32</td>",
		"<td>bf16_tensor</td>",
		"<th>Achieved GB/s</th>",
		"<th>% Peak DRAM BW</th>",
		"<th>Gap to SOL (ms)</th>",
		"<th>Recoverable (ms)</th>",
		`class="bar-fill"`,
		`class="bw-sat"`,
		"194.5",
		"81.2%",
		"89.1% triad",
	} {
		if !strings.Contains(htmlOut, want) {
			t.Errorf("HTML missing %q", want)
		}
	}
	if strings.Contains(htmlOut, "<th>SASS Hints</th>") {
		t.Errorf("HTML without hints should not render SASS Hints column")
	}

	// Render HTML with SASS hints: badge + collapsible drawer.
	var hintBuf bytes.Buffer
	hints := map[string][]PhaseHint{
		"lm_head+ce": {
			{
				Kernel:      "qwen3_bf16_cce_fwd_lse_dh",
				RuleID:      "depbar-drain-zero",
				Severity:    "warning",
				StallReason: "long_scoreboard+barrier",
				StallPct:    34.0,
				Summary:     "11 DEPBAR.LE 0 drains entire async pipeline",
				Suggestion:  "use cp.async.wait_group 1",
			},
		},
	}
	if err := RenderStepRooflineHTMLWithHints(&hintBuf, "GB10 With Hints", m, BF16Tensor, rep, arms, hints); err != nil {
		t.Fatalf("RenderStepRooflineHTMLWithHints: %v", err)
	}
	hintHTML := hintBuf.String()
	for _, want := range []string{
		"<th>SASS Hints</th>",
		"1 SASS hint(s)",
		"depbar-drain-zero",
		"use cp.async.wait_group 1",
		"long_scoreboard+barrier 34.0%",
	} {
		if !strings.Contains(hintHTML, want) {
			t.Errorf("HTML with hints missing %q", want)
		}
	}
}

func TestRenderStepRooflineSecondarySlopesOmittedWhenZero(t *testing.T) {
	c := Ceiling{
		Architecture:      "sm_121",
		Residency:         DeviceResident,
		Device:            gb10Device(t),
		DeviceName:        gb10Device(t),
		MaxSMClockMHz:     3003,
		PeakTFLOPS:        40.0,
		PeakMemoryGBps:    239.6,
		ComputeProvenance: Measured,
		MemoryProvenance:  Measured,
		PrecisionPeaks: map[Precision]PrecisionPeak{
			BF16Tensor: {PeakTFLOPS: 88.48, Provenance: Measured, Citation: "test"},
		},
	}
	m := NewModelWithCeiling(c)
	var svgBuf bytes.Buffer
	if err := RenderStepRooflineSVG(&svgBuf, "Minimal Ceiling", m, BF16Tensor, nil); err != nil {
		t.Fatalf("RenderStepRooflineSVG: %v", err)
	}
	svg := svgBuf.String()
	for _, absent := range []string{"Triad ", "Copy ", "L2 "} {
		if strings.Contains(svg, absent) {
			t.Errorf("SVG should omit %q when secondary ceilings are zero", absent)
		}
	}
}

func TestPlacePointLabelRightEdgeClampingAndRedMutation(t *testing.T) {
	const (
		padL  = 80.0
		padT  = 60.0
		plotH = 405.0
		width = 920.0
		charW = 6.2
	)
	tests := []struct {
		name       string
		cx, cy     float64
		label      string
		wantAnchor string
	}{
		{
			name:       "mid-plot stays right of dot",
			cx:         442.5,
			cy:         398.1,
			label:      "norms_rope_swiglu (16.26x)",
			wantAnchor: "start",
		},
		{
			name:       "right-edge lm_head+ce flips left",
			cx:         868.0,
			cy:         198.0,
			label:      "lm_head+ce (2.04x)",
			wantAnchor: "end",
		},
		{
			name:       "near-top flips below dot",
			cx:         600.0,
			cy:         64.0,
			label:      "attn_fwd (1.14x)",
			wantAnchor: "start",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			x, y, anchor := placePointLabel(tc.cx, tc.cy, tc.label, padL, padT, plotH, width)
			if anchor != tc.wantAnchor {
				t.Errorf("anchor = %q, want %q", anchor, tc.wantAnchor)
			}
			estW := float64(len(tc.label)) * charW
			rightEdge := x + estW
			if anchor == "end" {
				rightEdge = x
			}
			if rightEdge > width {
				t.Errorf("label %q right edge %.1f clips past %.1f", tc.label, rightEdge, width)
			}
			if y < padT || y > padT+plotH {
				t.Errorf("label %q y=%.1f outside plot [%v, %v]", tc.label, y, padT, padT+plotH)
			}
		})
	}

	// RED check: prove that unclamped placement for lm_head+ce at cx=868.0
	// genuinely clips past 920px (the bug this fix eliminates).
	const rightEdgeLabel = "lm_head+ce (2.04x)"
	unclampedRight := 868.0 + 8.0 + float64(len(rightEdgeLabel))*charW
	if unclampedRight <= width {
		t.Fatalf("RED precondition failed: unclamped right edge %.1f did not exceed %.1f", unclampedRight, width)
	}

	// End-to-end SVG check: parse all phase <text> labels and verify none clip past 920px.
	m := testGB10ModelWithSecondaryRoofs(t)
	ps, err := EvaluatePhase(m, PhaseSpec{
		Name:       "lm_head+ce",
		Arm:        "go",
		Precision:  BF16Tensor,
		FLOPs:      206.571e12,
		MinBytes:   7.90e9,
		AlgBytes:   44.80e9,
		MeasuredMs: 4765.887,
	})
	if err != nil {
		t.Fatal(err)
	}
	var svgBuf bytes.Buffer
	if err := RenderStepRooflineSVG(&svgBuf, "Clamp Check", m, BF16Tensor, []ArmSeries{{Name: "Go", Phases: []PhaseSOL{ps}}}); err != nil {
		t.Fatal(err)
	}
	re := regexp.MustCompile(`<text x="([0-9.]+)" y="([0-9.]+)" text-anchor="(start|end)" font-size="10"[^>]*>([^<]+)</text>`)
	matches := re.FindAllStringSubmatch(svgBuf.String(), -1)
	if len(matches) == 0 {
		t.Fatalf("expected at least one phase label in SVG")
	}
	for _, m := range matches {
		x, err := strconv.ParseFloat(m[1], 64)
		if err != nil {
			t.Fatal(err)
		}
		anchor := m[3]
		text := m[4]
		rightEdge := x
		if anchor == "start" {
			rightEdge = x + float64(len(text))*charW
		}
		if rightEdge > width || math.IsNaN(rightEdge) {
			t.Errorf("SVG label %q (x=%.1f, anchor=%s) clips past %.0fpx (rightEdge=%.1f)", text, x, anchor, width, rightEdge)
		}
	}
}
