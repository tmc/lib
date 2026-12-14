// Copyright 2026 The Authors. All rights reserved.

package harness

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
)

// MaxRooflineResidualMS is the maximum allowed unexplained host-gap residual
// (wall_ms - sum(7 device phases)) for a valid 8-phase roofline roll-up.
const MaxRooflineResidualMS = 20.0

// Step2AttnNorm is the exact Step 5 -> Step 2 attention sum(d_i^2)
// normalization ratio (13,616,470,712 / 12,809,414,288) used to align
// Python's 1-step compiled profile with Go's Step-2 production batch.
const Step2AttnNorm = 13616470712.0 / 12809414288.0

// GoStepProfile holds the 7 GPU phase timers and total wall time emitted by
// cmd/swepretrain --profile on a single training step.
type GoStepProfile struct {
	WallMS     float64 `json:"wall_ms"`
	LMHeadCEMS float64 `json:"lm_head_ce_ms"`
	AttnBwdMS  float64 `json:"attn_bwd_ms"`
	AttnFwdMS  float64 `json:"attn_fwd_ms"`
	ProjGEMMMS float64 `json:"proj_gemm_ms"`
	ElemMS     float64 `json:"elem_ms"`
	OptMS      float64 `json:"opt_ms"`
	EmbedMS    float64 `json:"embed_ms"`
}

// PyStepBuckets holds the reference Python compiled 1-step bucket timers.
type PyStepBuckets struct {
	LMHeadCEMS      float64 `json:"lm_head_ce_ms"`
	AttnBwdMS       float64 `json:"attn_bwd_ms"`
	AttnFwdMS       float64 `json:"attn_fwd_ms"`
	MLPProjGEMMsMS  float64 `json:"mlp_proj_gemms_ms"`
	LayerElemwiseMS float64 `json:"layer_elemwise_ms"`
	OptimizerMS     float64 `json:"optimizer_ms"`
}

// DefaultPyStepBuckets returns the measured GB10 compiled Python Qwen3-130M
// 1-step reference buckets (commit 5e2639e + patch be7e4ae7).
func DefaultPyStepBuckets() PyStepBuckets {
	return PyStepBuckets{
		LMHeadCEMS:      5729.3,
		AttnBwdMS:       2394.9,
		AttnFwdMS:       891.6,
		MLPProjGEMMsMS:  1178.8,
		LayerElemwiseMS: 1614.1,
		OptimizerMS:     76.8,
	}
}

// RooflinePhase matches the per-phase JSON schema consumed by cudaprof roofline.
type RooflinePhase struct {
	Name       string  `json:"name"`
	Arm        string  `json:"arm"`
	Precision  string  `json:"precision"`
	FLOPs      float64 `json:"flops"`
	MinBytes   float64 `json:"min_bytes"`
	AlgBytes   float64 `json:"alg_bytes"`
	MeasuredMS float64 `json:"measured_ms"`
	RefMS      float64 `json:"ref_ms,omitempty"`
}

// RooflineRefArm is a comparison arm overlaid on the cudaprof roofline plot.
type RooflineRefArm struct {
	Name   string          `json:"name"`
	Color  string          `json:"color"`
	Phases []RooflinePhase `json:"phases"`
}

// RooflineDoc is the top-level JSON document accepted by cudaprof roofline.
type RooflineDoc struct {
	Title   string           `json:"title"`
	WallMS  float64          `json:"wall_ms"`
	Phases  []RooflinePhase  `json:"phases"`
	RefArms []RooflineRefArm `json:"ref_arms,omitempty"`
}

// LoadGoProfileStep reads the profile object for targetStep from a
// swepretrain --profile JSONL stream.
func LoadGoProfileStep(r io.Reader, targetStep int) (GoStepProfile, error) {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
	for sc.Scan() {
		line := sc.Bytes()
		if len(line) == 0 {
			continue
		}
		var rec struct {
			Step    int            `json:"step"`
			Profile *GoStepProfile `json:"profile"`
		}
		if err := json.Unmarshal(line, &rec); err != nil {
			continue
		}
		if rec.Step == targetStep && rec.Profile != nil {
			return *rec.Profile, nil
		}
	}
	if err := sc.Err(); err != nil {
		return GoStepProfile{}, fmt.Errorf("harness: scan profile jsonl: %w", err)
	}
	return GoStepProfile{}, fmt.Errorf("harness: step %d with profile not found", targetStep)
}

// LoadGoProfileStepFile opens path and calls [LoadGoProfileStep].
func LoadGoProfileStepFile(path string, targetStep int) (GoStepProfile, error) {
	f, err := os.Open(path)
	if err != nil {
		return GoStepProfile{}, fmt.Errorf("harness: open %s: %w", path, err)
	}
	defer f.Close()
	return LoadGoProfileStep(f, targetStep)
}

// ResidualMS returns wall_ms minus the sum of the 7 measured device phases.
func (p GoStepProfile) ResidualMS() float64 {
	sum := p.LMHeadCEMS + p.AttnBwdMS + p.AttnFwdMS + p.ProjGEMMMS + p.ElemMS + p.OptMS + p.EmbedMS
	return p.WallMS - sum
}

// BuildRoofline8Phase constructs the full 8-phase cudaprof roofline document
// (7 explicit device phases + host_gaps residual) for the Qwen3-130M production
// step (L=6, D=512, I=1792, H=KV=8, hd=64, V=128256, B=16, T=32768).
//
// ceAlgGB is the Go LM-head+CE algorithm DRAM traffic in GB (814.82 for 2-pass
// materialized BF16 logits, 44.80 for fused CCE).
func BuildRoofline8Phase(title string, gp GoStepProfile, py PyStepBuckets, ceAlgGB float64) (*RooflineDoc, float64, error) {
	if gp.WallMS <= 0 {
		return nil, 0, fmt.Errorf("harness: non-positive wall_ms %.3f", gp.WallMS)
	}
	if ceAlgGB <= 0 {
		return nil, 0, fmt.Errorf("harness: non-positive ceAlgGB %.3f", ceAlgGB)
	}
	if title == "" {
		title = "GB10 Qwen3-130M Full 8-Phase Production Step"
	}

	phases := []RooflinePhase{
		{
			Name:       "lm_head+ce",
			Arm:        "go",
			Precision:  "bf16_tensor",
			FLOPs:      206.571e12,
			MinBytes:   7.90e9,
			AlgBytes:   ceAlgGB * 1e9,
			MeasuredMS: round3(gp.LMHeadCEMS),
			RefMS:      round3(py.LMHeadCEMS),
		},
		{
			Name:       "attn_bwd",
			Arm:        "go",
			Precision:  "bf16_tensor",
			FLOPs:      209.157e12,
			MinBytes:   25.97e9,
			AlgBytes:   25.97e9,
			MeasuredMS: round3(gp.AttnBwdMS),
			RefMS:      round3(py.AttnBwdMS * Step2AttnNorm),
		},
		{
			Name:       "attn_fwd",
			Arm:        "go",
			Precision:  "bf16_tensor",
			FLOPs:      83.663e12,
			MinBytes:   12.99e9,
			AlgBytes:   12.99e9,
			MeasuredMS: round3(gp.AttnFwdMS),
			RefMS:      round3(py.AttnFwdMS * Step2AttnNorm),
		},
		{
			Name:       "mlp_proj_gemms",
			Arm:        "go",
			Precision:  "bf16_tensor",
			FLOPs:      71.743e12,
			MinBytes:   114.29e9,
			AlgBytes:   114.29e9,
			MeasuredMS: round3(gp.ProjGEMMMS),
			RefMS:      round3(py.MLPProjGEMMsMS),
		},
		{
			Name:       "norms_rope_swiglu",
			Arm:        "go",
			Precision:  "fp32",
			FLOPs:      0.40e12,
			MinBytes:   12.88e9,
			AlgBytes:   170.00e9,
			MeasuredMS: round3(gp.ElemMS),
			RefMS:      round3(py.LayerElemwiseMS),
		},
		{
			Name:       "optimizer",
			Arm:        "go",
			Precision:  "fp32",
			FLOPs:      0.15e12,
			MinBytes:   4.42e9,
			AlgBytes:   4.42e9,
			MeasuredMS: round3(gp.OptMS),
			RefMS:      round3(py.OptimizerMS),
		},
		{
			Name:       "embed",
			Arm:        "go",
			Precision:  "fp32",
			FLOPs:      0.001e12,
			MinBytes:   1.13e9,
			AlgBytes:   1.13e9,
			MeasuredMS: round3(gp.EmbedMS),
			RefMS:      0,
		},
	}

	var pyPhases []RooflinePhase
	for _, ph := range phases {
		if ph.RefMS <= 0 {
			continue
		}
		p2 := ph
		p2.Arm = "pytorch"
		p2.MeasuredMS = ph.RefMS
		p2.RefMS = 0
		if p2.Name == "lm_head+ce" {
			p2.AlgBytes = 814.82e9
		}
		pyPhases = append(pyPhases, p2)
	}

	doc := &RooflineDoc{
		Title:  title,
		WallMS: round3(gp.WallMS),
		Phases: phases,
		RefArms: []RooflineRefArm{
			{
				Name:   "PyTorch Compiled (Step-2 norm)",
				Color:  "#dc2626",
				Phases: pyPhases,
			},
		},
	}
	resMS := gp.ResidualMS()
	return doc, resMS, nil
}

func round3(v float64) float64 {
	return math.Round(v*1000) / 1000
}
