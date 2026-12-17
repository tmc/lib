// Copyright 2026 The Authors. All rights reserved.

package obsmodel

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"slices"
)

// PhaseSpec declares the analytic work and measured device time of one
// kernel or training phase.
//
// MinBytes is the phase's unavoidable minimum HBM traffic (independent of
// algorithm); AlgBytes is the current algorithm's declared HBM traffic (when
// zero, AlgBytes defaults to MinBytes). It cannot be less than MinBytes.
// Keeping both side-by-side exposes
// traffic-inflating algorithms (such as 2-pass materialized cross-entropy).
type PhaseSpec struct {
	Name       string    `json:"name"`
	Arm        string    `json:"arm,omitempty"`
	Precision  Precision `json:"precision"`
	FLOPs      float64   `json:"flops"`
	MinBytes   float64   `json:"min_bytes"`
	AlgBytes   float64   `json:"alg_bytes,omitempty"`
	MeasuredMs float64   `json:"measured_ms"`
	RefMs      float64   `json:"ref_ms,omitempty"`
}

// PhaseSOL holds the analytic Speed-of-Light (SOL) evaluation for one phase.
//
// SOLMs is always max(ComputeSOLMs, MemorySOLMs) — never their sum.
// RecoverableMs is MeasuredMs - max(SOLMs, RefMs).
type PhaseSOL struct {
	Name      string    `json:"name"`
	Arm       string    `json:"arm,omitempty"`
	Precision Precision `json:"precision"`
	FLOPs     float64   `json:"flops"`
	MinBytes  float64   `json:"min_bytes"`
	AlgBytes  float64   `json:"alg_bytes"`

	// TrafficInflation is AlgBytes / MinBytes (>= 1.0 for valid declarations).
	TrafficInflation float64 `json:"traffic_inflation"`

	ComputeSOLMs   float64 `json:"compute_sol_ms"`
	MemorySOLMs    float64 `json:"memory_sol_ms"`
	SOLMs          float64 `json:"sol_ms"`
	AlgMemorySOLMs float64 `json:"alg_memory_sol_ms"`
	AlgSOLMs       float64 `json:"alg_sol_ms"`

	MeasuredMs      float64 `json:"measured_ms"`
	RefMs           float64 `json:"ref_ms,omitempty"`
	MeasuredOverSOL float64 `json:"measured_over_sol"`
	RecoverableMs   float64 `json:"recoverable_ms"`

	MinIntensity    float64 `json:"min_intensity_flop_per_byte"`
	AlgIntensity    float64 `json:"alg_intensity_flop_per_byte"`
	AchievedTFLOPS  float64 `json:"achieved_tflops"`
	AchievedMinGBps float64 `json:"achieved_min_gbps"`
	AchievedAlgGBps float64 `json:"achieved_alg_gbps"`

	PeakTFLOPS     float64      `json:"peak_tflops"`
	PeakMemoryGBps float64      `json:"peak_memory_gbps"`
	Limiter        LimitingAxis `json:"limiter"`
	AboveCeiling   bool         `json:"above_ceiling"`
}

// StepSOLReport is a whole-step roll-up of per-phase analytic SOL evaluations.
// ResidualMs = WallMs - SumMeasuredMs is always reported explicitly (never
// solved-for or absorbed into any phase).
type StepSOLReport struct {
	Device              string     `json:"device,omitempty"`
	Architecture        string     `json:"architecture,omitempty"`
	WallMs              float64    `json:"wall_ms"`
	SumMeasuredMs       float64    `json:"sum_measured_ms"`
	ResidualMs          float64    `json:"residual_ms"`
	StepSOLMs           float64    `json:"step_sol_ms"`
	StepMeasuredOverSOL float64    `json:"step_measured_over_sol"`
	Phases              []PhaseSOL `json:"phases"`
	Ranked              []PhaseSOL `json:"ranked"`
}

// solCombine combines compute and memory floor times. It is a package-level
// variable only so unit tests can prove that mutating max -> sum turns the
// SOL invariant test RED.
var solCombine = math.Max

// EvaluatePhase evaluates spec against m's compute peak for spec.Precision and
// memory bandwidth ceiling.
func EvaluatePhase(m *Model, spec PhaseSpec) (PhaseSOL, error) {
	if m == nil {
		return PhaseSOL{}, errors.New("cudaroofline: nil model")
	}
	if spec.Name == "" {
		return PhaseSOL{}, errors.New("cudaroofline: phase name is required")
	}
	for _, v := range []float64{spec.FLOPs, spec.MinBytes, spec.AlgBytes, spec.RefMs} {
		if v < 0 || math.IsNaN(v) || math.IsInf(v, 0) {
			return PhaseSOL{}, fmt.Errorf("cudaroofline: phase %q work and reference time must be finite and non-negative", spec.Name)
		}
	}
	if !finitePositive(spec.MeasuredMs) {
		return PhaseSOL{}, fmt.Errorf("cudaroofline: phase %q measured time must be finite and positive", spec.Name)
	}
	if spec.AlgBytes != 0 && spec.AlgBytes < spec.MinBytes {
		return PhaseSOL{}, fmt.Errorf("cudaroofline: phase %q AlgBytes %v below MinBytes %v", spec.Name, spec.AlgBytes, spec.MinBytes)
	}
	if spec.FLOPs == 0 && spec.MinBytes == 0 {
		return PhaseSOL{}, fmt.Errorf("cudaroofline: phase %q must declare positive FLOPs or MinBytes", spec.Name)
	}
	p := spec.Precision
	if p == "" {
		p = FP32
	}
	peakTFLOPS, _, err := m.PeakTFLOPSFor(p)
	if err != nil {
		return PhaseSOL{}, fmt.Errorf("cudaroofline: phase %q: %w", spec.Name, err)
	}
	bwGBps := m.Ceiling.PeakMemoryGBps
	if !finitePositive(bwGBps) {
		return PhaseSOL{}, errors.New("cudaroofline: PeakMemoryGBps must be finite and positive")
	}

	algBytes := spec.AlgBytes
	if algBytes == 0 {
		algBytes = spec.MinBytes
	}

	// Unit conversions:
	//   peakTFLOPS * 1e12 FLOP/s = peakTFLOPS * 1e9 FLOP/ms
	//   bwGBps * 1e9 B/s         = bwGBps * 1e6 B/ms
	computeSOLMs := spec.FLOPs / (peakTFLOPS * 1e9)
	memSOLMs := spec.MinBytes / (bwGBps * 1e6)
	solMs := solCombine(computeSOLMs, memSOLMs)

	algMemSOLMs := algBytes / (bwGBps * 1e6)
	algSOLMs := solCombine(computeSOLMs, algMemSOLMs)

	achievedTFLOPS := spec.FLOPs / (spec.MeasuredMs * 1e9)
	achievedMinGBps := spec.MinBytes / (spec.MeasuredMs * 1e6)
	achievedAlgGBps := algBytes / (spec.MeasuredMs * 1e6)

	var minAI, algAI, inflation float64
	if spec.MinBytes > 0 {
		minAI = spec.FLOPs / spec.MinBytes
		inflation = algBytes / spec.MinBytes
	}
	if algBytes > 0 {
		algAI = spec.FLOPs / algBytes
	}

	limiter := ComputeLimited
	if memSOLMs > computeSOLMs {
		limiter = MemoryLimited
	}
	above := achievedTFLOPS > peakTFLOPS || achievedMinGBps > bwGBps

	floorRef := solMs
	if spec.RefMs > floorRef {
		floorRef = spec.RefMs
	}
	recoverable := spec.MeasuredMs - floorRef

	var ratio float64
	if solMs > 0 {
		ratio = spec.MeasuredMs / solMs
	}

	return PhaseSOL{
		Name:             spec.Name,
		Arm:              spec.Arm,
		Precision:        p,
		FLOPs:            spec.FLOPs,
		MinBytes:         spec.MinBytes,
		AlgBytes:         algBytes,
		TrafficInflation: inflation,
		ComputeSOLMs:     computeSOLMs,
		MemorySOLMs:      memSOLMs,
		SOLMs:            solMs,
		AlgMemorySOLMs:   algMemSOLMs,
		AlgSOLMs:         algSOLMs,
		MeasuredMs:       spec.MeasuredMs,
		RefMs:            spec.RefMs,
		MeasuredOverSOL:  ratio,
		RecoverableMs:    recoverable,
		MinIntensity:     minAI,
		AlgIntensity:     algAI,
		AchievedTFLOPS:   achievedTFLOPS,
		AchievedMinGBps:  achievedMinGBps,
		AchievedAlgGBps:  achievedAlgGBps,
		PeakTFLOPS:       peakTFLOPS,
		PeakMemoryGBps:   bwGBps,
		Limiter:          limiter,
		AboveCeiling:     above,
	}, nil
}

// EvaluateStep evaluates every phase in phases against m and rolls them up
// into a [StepSOLReport] with an explicit residual row (WallMs - SumMeasuredMs)
// and a ranking sorted descending by RecoverableMs.
func EvaluateStep(m *Model, wallMs float64, phases []PhaseSpec) (*StepSOLReport, error) {
	if m == nil {
		return nil, errors.New("cudaroofline: nil model")
	}
	if wallMs <= 0 || math.IsNaN(wallMs) || math.IsInf(wallMs, 0) {
		return nil, fmt.Errorf("cudaroofline: wallMs %v must be finite and positive", wallMs)
	}
	if len(phases) == 0 {
		return nil, errors.New("cudaroofline: at least one phase is required")
	}

	rep := &StepSOLReport{
		Device:       m.Ceiling.Device,
		Architecture: m.Ceiling.Architecture,
		WallMs:       wallMs,
		Phases:       make([]PhaseSOL, 0, len(phases)),
	}
	for _, sp := range phases {
		ps, err := EvaluatePhase(m, sp)
		if err != nil {
			return nil, err
		}
		rep.Phases = append(rep.Phases, ps)
		rep.SumMeasuredMs += ps.MeasuredMs
		rep.StepSOLMs += ps.SOLMs
	}
	rep.ResidualMs = rep.WallMs - rep.SumMeasuredMs
	if rep.StepSOLMs > 0 {
		rep.StepMeasuredOverSOL = rep.WallMs / rep.StepSOLMs
	}
	rep.Ranked = slices.Clone(rep.Phases)
	slices.SortFunc(rep.Ranked, func(a, b PhaseSOL) int {
		if c := cmp.Compare(b.RecoverableMs, a.RecoverableMs); c != 0 {
			return c
		}
		return cmp.Compare(a.Name, b.Name)
	})
	return rep, nil
}
