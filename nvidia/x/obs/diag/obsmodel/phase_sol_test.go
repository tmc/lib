// Copyright 2026 The Authors. All rights reserved.

package obsmodel

import (
	"bytes"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"math"
	"strings"
	"testing"
)

func gb10Device(t *testing.T) string {
	t.Helper()
	a, ok := devicetable.Lookup("sm_121")
	if !ok || a.Probe == nil {
		t.Fatal("missing GB10 probe")
	}
	return a.Probe.Device
}

func testGB10Model(t *testing.T) *Model {
	t.Helper()
	rec := DeviceCeilingRecord{
		Version:       DeviceCeilingRecordVersion,
		Host:          "dgx",
		Device:        gb10Device(t),
		Architecture:  "sm_121a",
		SMCount:       48,
		Commit:        "testcommit",
		Date:          "2026-12-07",
		Residency:     DeviceResident,
		MaxSMClockMHz: 3003,
		BF16Tensor: CeilingMeasurement{
			Value:      99.00,
			Unit:       "TFLOP/s",
			Method:     "cublasGemmEx 8192^3 BF16->FP32",
			Provenance: Measured,
		},
		FP32FMA: CeilingMeasurement{
			Value:      40.0,
			Unit:       "TFLOP/s",
			Method:     "unverified placeholder",
			Provenance: Unverified,
		},
		DRAMRead: CeilingMeasurement{
			Value:      239.6,
			Unit:       "GB/s",
			Method:     "float4 4GiB streaming read",
			Provenance: Measured,
		},
		DRAMWrite: CeilingMeasurement{
			Value:      220.0,
			Unit:       "GB/s",
			Method:     "float4 512MiB streaming write",
			Provenance: Measured,
		},
		DRAMCopy: CeilingMeasurement{
			Value:      219.3,
			Unit:       "GB/s",
			Method:     "float4 512MiB copy",
			Provenance: Measured,
		},
		L2Read: CeilingMeasurement{
			Value:      1200.0,
			Unit:       "GB/s",
			Method:     "float4 8MiB L2 read",
			Provenance: Measured,
		},
		LaunchLatency: CeilingMeasurement{
			Value:      3.5,
			Unit:       "us",
			Method:     "empty kernel async gap",
			Provenance: Measured,
		},
	}
	encoded, err := rec.Encode()
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}
	decoded, err := DecodeDeviceCeilingRecord(encoded)
	if err != nil {
		t.Fatalf("DecodeDeviceCeilingRecord: %v", err)
	}
	c, err := decoded.ToCeiling()
	if err != nil {
		t.Fatalf("ToCeiling: %v", err)
	}
	return NewModelWithCeiling(c)
}

func TestPhaseSOLTrafficInflationAndStepRollup(t *testing.T) {
	m := testGB10Model(t)
	phases := []PhaseSpec{
		{
			Name:       "lm_head+ce",
			Arm:        "go",
			Precision:  BF16Tensor,
			FLOPs:      206.571e12,
			MinBytes:   7.90e9,
			AlgBytes:   814.82e9, // 2-pass materialized BF16 logits
			MeasuredMs: 5144.0,
			RefMs:      5729.4,
		},
		{
			Name:       "attn_bwd",
			Arm:        "go",
			Precision:  BF16Tensor,
			FLOPs:      209.157e12,
			MinBytes:   25.97e9,
			AlgBytes:   25.97e9,
			MeasuredMs: 3791.9,
			RefMs:      2545.8,
		},
		{
			Name:       "attn_fwd",
			Arm:        "go",
			Precision:  BF16Tensor,
			FLOPs:      83.663e12,
			MinBytes:   12.99e9,
			AlgBytes:   12.99e9,
			MeasuredMs: 1045.4,
			RefMs:      947.8,
		},
	}

	const wallMs = 12188.5
	rep, err := EvaluateStep(m, wallMs, phases)
	if err != nil {
		t.Fatalf("EvaluateStep: %v", err)
	}

	// Explicit residual row: WallMs - SumMeasuredMs (never absorbed into a phase).
	wantSum := 5144.0 + 3791.9 + 1045.4
	if math.Abs(rep.SumMeasuredMs-wantSum) > 1e-6 {
		t.Fatalf("SumMeasuredMs = %v, want %v", rep.SumMeasuredMs, wantSum)
	}
	if math.Abs(rep.ResidualMs-(wallMs-wantSum)) > 1e-6 {
		t.Fatalf("ResidualMs = %v, want %v", rep.ResidualMs, wallMs-wantSum)
	}

	// Verify LM head + CE shows both min_bytes phase SOL (~2086.6 ms, compute-bound)
	// AND algorithm traffic inflation (~103.1x, alg_sol_ms = 3400.7 ms memory-bound!).
	ce := rep.Phases[0]
	if math.Abs(ce.SOLMs-2086.5757) > 0.1 {
		t.Errorf("lm_head+ce SOLMs = %.2f, want ~2086.58 (compute-bound, max not sum)", ce.SOLMs)
	}
	if ce.Limiter != ComputeLimited {
		t.Errorf("lm_head+ce Limiter = %q, want %q", ce.Limiter, ComputeLimited)
	}
	if ce.TrafficInflation < 100.0 {
		t.Errorf("lm_head+ce TrafficInflation = %.1fx, want >100x", ce.TrafficInflation)
	}
	if ce.AlgSOLMs <= ce.SOLMs {
		t.Errorf("lm_head+ce AlgSOLMs (%.1f) should exceed phase SOLMs (%.1f)", ce.AlgSOLMs, ce.SOLMs)
	}

	// RecoverableMs ranking: attn_bwd (3791.9 - 2545.8 = 1246.1) > attn_fwd (97.6) > lm_head+ce (-585.4 vs PyTorch ref).
	if rep.Ranked[0].Name != "attn_bwd" {
		t.Errorf("top ranked vs PyTorch ref = %q, want attn_bwd", rep.Ranked[0].Name)
	}

	// Render SVG + HTML comparison with Go and PyTorch arms.
	pyPhases := make([]PhaseSOL, 0, len(phases))
	for _, sp := range phases {
		sp.Arm = "pytorch"
		sp.MeasuredMs = sp.RefMs
		ps, err := EvaluatePhase(m, sp)
		if err != nil {
			t.Fatalf("EvaluatePhase(py): %v", err)
		}
		pyPhases = append(pyPhases, ps)
	}
	arms := []ArmSeries{
		{Name: "Go", Phases: rep.Phases},
		{Name: "PyTorch", Phases: pyPhases},
	}
	var svg, htmlBuf bytes.Buffer
	if err := RenderStepRooflineSVG(&svg, "GB10 Qwen3 Step", m, BF16Tensor, arms); err != nil {
		t.Fatalf("RenderStepRooflineSVG: %v", err)
	}
	if !strings.Contains(svg.String(), "<svg") || !strings.Contains(svg.String(), "lm_head+ce") || !strings.Contains(svg.String(), "PyTorch") {
		t.Fatalf("SVG missing expected elements")
	}
	if err := RenderStepRooflineHTML(&htmlBuf, "GB10 Qwen3 Step", m, BF16Tensor, rep, arms); err != nil {
		t.Fatalf("RenderStepRooflineHTML: %v", err)
	}
	if !strings.Contains(htmlBuf.String(), "Residual (wall - sum)") || !strings.Contains(htmlBuf.String(), "103.1x") {
		t.Fatalf("HTML report missing residual row or traffic inflation")
	}
}

// TestPhaseSOLRedMutations proves that the SOL evaluator's invariants catch
// three mandatory defects (RED mutations):
//  1. Summing compute + memory time instead of taking max(compute, memory).
//  2. Halving a compute-bound phase's declared FLOP count.
//  3. Exceeding the hardware compute ceiling (AchievedTFLOPS > PeakTFLOPS).
func TestPhaseSOLRedMutations(t *testing.T) {
	m := testGB10Model(t)
	spec := PhaseSpec{
		Name:       "attn_bwd",
		Precision:  BF16Tensor,
		FLOPs:      209.157e12,
		MinBytes:   25.97e9,
		MeasuredMs: 3791.9,
	}

	base, err := EvaluatePhase(m, spec)
	if err != nil {
		t.Fatalf("EvaluatePhase(base): %v", err)
	}
	wantSOL := math.Max(base.ComputeSOLMs, base.MemorySOLMs)
	if math.Abs(base.SOLMs-wantSOL) > 1e-9 {
		t.Fatalf("base SOLMs=%v != max(%v, %v)", base.SOLMs, base.ComputeSOLMs, base.MemorySOLMs)
	}
	if base.AboveCeiling {
		t.Fatalf("valid kernel should not be flagged AboveCeiling")
	}

	// Mutation 1: sum instead of max must diverge from max(compute, mem) by >100 ms.
	origCombine := solCombine
	solCombine = func(a, b float64) float64 { return a + b }
	sumMut, err := EvaluatePhase(m, spec)
	solCombine = origCombine
	if err != nil {
		t.Fatalf("EvaluatePhase(sumMut): %v", err)
	}
	if math.Abs(sumMut.SOLMs-wantSOL) < 100.0 {
		t.Fatalf("sum-vs-max mutation did not fire: got SOLMs=%v vs wantMax=%v", sumMut.SOLMs, wantSOL)
	}

	// Mutation 2: halving declared FLOPs must cut SOLMs and AchievedTFLOPS in half.
	halfSpec := spec
	halfSpec.FLOPs /= 2
	halfMut, err := EvaluatePhase(m, halfSpec)
	if err != nil {
		t.Fatalf("EvaluatePhase(halfMut): %v", err)
	}
	if math.Abs(halfMut.SOLMs-base.SOLMs/2) > 1e-6 || math.Abs(halfMut.AchievedTFLOPS-base.AchievedTFLOPS/2) > 1e-6 {
		t.Fatalf("half-FLOPs mutation did not halve SOL/TFLOPS: got (%v, %v), want (%v, %v)",
			halfMut.SOLMs, halfMut.AchievedTFLOPS, base.SOLMs/2, base.AchievedTFLOPS/2)
	}
	if math.Abs(halfMut.SOLMs-base.SOLMs) < 1000.0 {
		t.Fatalf("half-FLOPs mutation was not caught by SOL comparison")
	}

	// Mutation 3: impossible measured time (AchievedTFLOPS > PeakTFLOPS) must flag AboveCeiling.
	impossible := spec
	impossible.MeasuredMs = 1000.0 // 209.16 TFLOP/s > 99.00 TFLOP/s ceiling
	overMut, err := EvaluatePhase(m, impossible)
	if err != nil {
		t.Fatalf("EvaluatePhase(overMut): %v", err)
	}
	if !overMut.AboveCeiling {
		t.Fatalf("over-ceiling kernel (%.1f TF/s > %.1f TF/s) was not flagged AboveCeiling",
			overMut.AchievedTFLOPS, overMut.PeakTFLOPS)
	}
}

func TestEvaluatePhaseInvalidWork(t *testing.T) {
	m := testGB10Model(t)
	for _, tt := range []struct {
		name   string
		change func(*PhaseSpec)
	}{
		{"flops", func(s *PhaseSpec) { s.FLOPs = math.Inf(1) }},
		{"minimum", func(s *PhaseSpec) { s.MinBytes = math.NaN() }},
		{"traffic", func(s *PhaseSpec) { s.AlgBytes = math.Inf(1) }},
		{"elapsed", func(s *PhaseSpec) { s.MeasuredMs = math.NaN() }},
		{"reference", func(s *PhaseSpec) { s.RefMs = math.Inf(1) }},
		{"below minimum", func(s *PhaseSpec) { s.AlgBytes = s.MinBytes - 1 }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			spec := PhaseSpec{Name: "copy", MinBytes: 1024, MeasuredMs: 1}
			tt.change(&spec)
			if _, err := EvaluatePhase(m, spec); err == nil {
				t.Errorf("EvaluatePhase accepted %+v", spec)
			}
		})
	}
	spec := PhaseSpec{Name: "copy", MinBytes: 1024, MeasuredMs: 1}
	for _, n := range []float64{0, spec.MinBytes} {
		spec.AlgBytes = n
		got, err := EvaluatePhase(m, spec)
		if err != nil || got.AlgBytes != spec.MinBytes {
			t.Errorf("AlgBytes %v: got %v, %v; want %v, nil", spec.AlgBytes, got.AlgBytes, err, spec.MinBytes)
		}
	}
}
