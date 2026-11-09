package cudaotlp

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
)

// DeltaComparison describes an offline comparison of mean decode steps.
type DeltaComparison struct {
	Trusted bool
	Arms    []DeltaArm
}

// DeltaArm is one engine's step budget, with durations in milliseconds.
// Missing operation measurements should be omitted from Ops.
type DeltaArm struct {
	Name, Engine                                                                            string
	Concurrency, SteadyDecodeSteps, PrefillSteps                                            int
	KernelsPerStep, WallMS, BusyMS, IdleMS, UncapturedMS, TPOTP50MS, GemmMS, PrefillUSToken float64
	Valid                                                                                   bool
	Ops                                                                                     map[string]float64
	GEMMShapes                                                                              []DeltaGEMMShape
}

// DeltaGEMMShape records a measured GEMM shape. Dimensions must come from
// capture metadata, not guesses from a demangled kernel name.
type DeltaGEMMShape struct {
	M, N, K                 int
	CallsPerStep, MSPerStep float64
	KernelName              string
}

// DeltaSpans builds a synthetic waterfall of mean step budgets. Timestamps
// describe relative budgets, not the original capture's execution chronology.
func DeltaSpans(c DeltaComparison) ([]Span, error) {
	data, err := json.Marshal(c)
	if err != nil {
		return nil, fmt.Errorf("cudaotlp: delta comparison: %w", err)
	}
	sum := sha256.Sum256(data)
	trace := hex.EncodeToString(sum[:16])
	id := func(n int) string {
		h := sha256.Sum256([]byte(fmt.Sprintf("%s/%d", trace, n)))
		return hex.EncodeToString(h[:8])
	}
	root := Span{TraceID: trace, SpanID: id(0), Name: "cudaprof.delta", Start: 1, End: 1, Attrs: map[string]any{"span_kind": "delta_comparison", "trusted": c.Trusted, "arm_count": len(c.Arms), "synthetic_timeline": true}}
	if len(c.Arms) > 0 {
		root.Attrs["baseline_arm"] = c.Arms[0].Name
	}
	spans := []Span{root}
	duration := func(ms float64) (uint64, error) {
		if ms < 0 || math.IsNaN(ms) || math.IsInf(ms, 0) || ms*1e6 >= float64(^uint64(0)-1) {
			return 0, fmt.Errorf("cudaotlp: invalid delta duration %v", ms)
		}
		return uint64(ms * 1e6), nil
	}
	for _, a := range c.Arms {
		ns, err := duration(a.WallMS)
		if err != nil {
			return nil, err
		}
		arm := Span{TraceID: trace, SpanID: id(len(spans)), ParentID: root.SpanID, Name: "cudaprof.delta.arm." + a.Name, Start: 1, End: 1 + ns, Attrs: map[string]any{"span_kind": "delta_arm", "arm": a.Name, "engine": a.Engine, "concurrency": a.Concurrency, "steady_decode_steps": a.SteadyDecodeSteps, "prefill_steps": a.PrefillSteps, "kernels_per_step": a.KernelsPerStep, "wall_ms_per_step": a.WallMS, "busy_ms_per_step": a.BusyMS, "idle_ms_per_step": a.IdleMS, "uncaptured_ms_per_step": a.UncapturedMS, "servebench_tpot_p50_ms": a.TPOTP50MS, "gemm_sum_ms_per_step": a.GemmMS, "prefill_us_per_tok": a.PrefillUSToken, "valid": a.Valid}}
		index := len(spans)
		spans = append(spans, arm)
		cursor := uint64(1)
		for _, category := range []string{"gemm", "attention", "rmsnorm", "rope_kv", "swiglu", "logits", "embed", "other", "idle", "uncaptured"} {
			ms, ok := a.Ops[category]
			if category == "idle" {
				ms, ok = a.IdleMS, true
			}
			if category == "uncaptured" {
				ms, ok = a.UncapturedMS, true
			}
			if !ok {
				continue
			}
			n, err := duration(ms)
			if err != nil {
				return nil, err
			}
			if n > ^uint64(0)-cursor {
				return nil, fmt.Errorf("cudaotlp: delta duration overflow")
			}
			spans = append(spans, Span{TraceID: trace, SpanID: id(len(spans)), ParentID: arm.SpanID, Name: "cudaprof.delta.op." + category, Start: cursor, End: cursor + n, Attrs: map[string]any{"span_kind": "delta_op", "ms_per_step": ms, "category": category}})
			if category == "gemm" {
				parent := spans[len(spans)-1].SpanID
				shapeStart := cursor
				for _, shape := range a.GEMMShapes {
					if shape.M <= 0 || shape.N <= 0 || shape.K <= 0 {
						return nil, fmt.Errorf("cudaotlp: invalid GEMM shape")
					}
					duration, err := duration(shape.MSPerStep)
					if err != nil {
						return nil, err
					}
					if duration > cursor+n-shapeStart {
						return nil, fmt.Errorf("cudaotlp: GEMM shapes exceed operation budget")
					}
					spans = append(spans, Span{TraceID: trace, SpanID: id(len(spans)), ParentID: parent, Name: "cudaprof.delta.gemm_shape", Start: shapeStart, End: shapeStart + duration, Attrs: map[string]any{"span_kind": "delta_gemm_shape", "gemm.m": shape.M, "gemm.n": shape.N, "gemm.k": shape.K, "calls_per_step": shape.CallsPerStep, "ms_per_step": shape.MSPerStep, "kernel_name": shape.KernelName}})
					shapeStart += duration
				}
			}
			cursor += n
		}
		spans[index].End = max(spans[index].End, cursor)
		spans[0].End = max(spans[0].End, spans[index].End)
	}
	return spans, nil
}
