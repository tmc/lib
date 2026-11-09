package cudaotlp

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/cudaoccupancy"
)

// RooflineCeiling records the caller-supplied compute and memory limits.
// Provenance must identify whether each limit was measured or unverified.
type RooflineCeiling struct {
	Architecture, Residency, MemoryProvenance, ComputeProvenance string
	PeakMemoryGBps, PeakTFLOPS                                   float64
}

// KernelCost describes analytical work and compiled resources for one launch.
// Resource must be nil when no compiled resource evidence is available.
type KernelCost struct {
	Bytes, FLOPs                        uint64
	Resource                            *cudaoccupancy.KernelResource
	ThreadsPerBlock, DynamicSharedBytes int
}

// EnrichKernelSpan attaches analytical throughput and theoretical occupancy to
// s. The caller supplies the ceiling for the actual memory residency and
// precision. roofline.bound is memory_bound, compute_bound,
// launch_latency_bound, or above_ceiling when analytical throughput exceeds a
// supplied limit. A caller lacking a suitable compute ceiling may replace it
// with unclassified. These labels describe the analytical model and supplied
// ceilings, not measured hardware occupancy. No measured occupancy or measured DRAM traffic is inferred.
func EnrichKernelSpan(s *Span, cost KernelCost, ceiling RooflineCeiling) error {
	if s == nil {
		return fmt.Errorf("cudaotlp: nil kernel span")
	}
	if s.End <= s.Start {
		return fmt.Errorf("cudaotlp: kernel span has no positive duration")
	}
	if ceiling.PeakMemoryGBps <= 0 || ceiling.PeakTFLOPS <= 0 || math.IsNaN(ceiling.PeakMemoryGBps) || math.IsNaN(ceiling.PeakTFLOPS) || math.IsInf(ceiling.PeakMemoryGBps, 0) || math.IsInf(ceiling.PeakTFLOPS, 0) || ceiling.MemoryProvenance == "" || ceiling.ComputeProvenance == "" {
		return fmt.Errorf("cudaotlp: invalid roofline ceiling")
	}
	if cost.Bytes == 0 {
		return fmt.Errorf("cudaotlp: kernel cost has no bytes")
	}
	var occupancy cudaoccupancy.Report
	var err error
	if cost.Resource != nil {
		if cost.Resource.Registers <= 0 || cost.ThreadsPerBlock <= 0 || cost.DynamicSharedBytes < 0 {
			return fmt.Errorf("cudaotlp: incomplete kernel resource evidence")
		}
		occupancy, err = cost.Resource.Calculate(ceiling.Architecture, cost.ThreadsPerBlock, cost.DynamicSharedBytes)
		if err != nil {
			return fmt.Errorf("cudaotlp: occupancy: %w", err)
		}
	}
	gbps := float64(cost.Bytes) / float64(s.End-s.Start)
	tflops := float64(cost.FLOPs) / float64(s.End-s.Start) / 1000
	bound := "memory_bound"
	if float64(cost.FLOPs)/float64(cost.Bytes) > ceiling.PeakTFLOPS*1000/ceiling.PeakMemoryGBps {
		bound = "compute_bound"
	}
	if gbps > ceiling.PeakMemoryGBps || tflops > ceiling.PeakTFLOPS {
		bound = "above_ceiling"
	}
	if s.Attrs == nil {
		s.Attrs = map[string]any{}
	}
	a := s.Attrs
	a["roofline.bytes"] = cost.Bytes
	a["roofline.flops"] = cost.FLOPs
	a["roofline.model"] = "analytical_global_accesses"
	a["roofline.arithmetic_intensity"] = float64(cost.FLOPs) / float64(cost.Bytes)
	a["roofline.achieved_dram_gbps"] = gbps
	a["roofline.dram_bw_utilization_pct"] = 100 * gbps / ceiling.PeakMemoryGBps
	a["roofline.compute_utilization_pct"] = 100 * tflops / ceiling.PeakTFLOPS
	a["roofline.memory_residency"] = string(ceiling.Residency)
	a["roofline.memory_ceiling_provenance"] = string(ceiling.MemoryProvenance)
	a["roofline.compute_ceiling_provenance"] = string(ceiling.ComputeProvenance)
	a["roofline.bound"] = bound
	if s.End-s.Start < 3000 && 100*gbps/ceiling.PeakMemoryGBps < 15 {
		a["roofline.bound"] = "launch_latency_bound"
	}
	a["occupancy.available"] = cost.Resource != nil
	if cost.Resource != nil {
		a["occupancy.registers_per_thread"] = cost.Resource.Registers
		a["occupancy.static_smem_bytes"] = cost.Resource.StaticSharedMem
		a["occupancy.dynamic_smem_bytes"] = cost.DynamicSharedBytes
		a["occupancy.theoretical_warps_per_sm"] = occupancy.TheoreticalWarps
		a["occupancy.theoretical_pct"] = 100 * occupancy.Occupancy
		a["occupancy.evidence"] = "compiled_resources"
	}
	return nil
}

// RollupKernelBytes sums enriched kernel bytes into their layer and step
// ancestors. Each kernel contributes once per ancestor, regardless of how many
// IKET child spans it has. Aggregates retain the analytical model label.
func RollupKernelBytes(spans []Span, peakMemoryGBps float64) error {
	if peakMemoryGBps <= 0 || math.IsNaN(peakMemoryGBps) || math.IsInf(peakMemoryGBps, 0) {
		return fmt.Errorf("cudaotlp: invalid rollup bandwidth ceiling")
	}
	indexes := map[string]int{}
	for i := range spans {
		if _, ok := indexes[spans[i].SpanID]; ok {
			return fmt.Errorf("cudaotlp: duplicate span ID")
		}
		indexes[spans[i].SpanID] = i
	}
	totals := map[int]uint64{}
	for _, s := range spans {
		if s.Attrs["span_kind"] != SpanKindKernel {
			continue
		}
		bytes, ok := s.Attrs["roofline.bytes"].(uint64)
		if !ok {
			continue
		}
		seen := map[string]bool{s.SpanID: true}
		parent := s.ParentID
		for parent != "" {
			if seen[parent] {
				return fmt.Errorf("cudaotlp: cyclic span hierarchy")
			}
			seen[parent] = true
			i, ok := indexes[parent]
			if !ok {
				break
			}
			kind := spans[i].Attrs["span_kind"]
			if kind == SpanKindLayer || kind == SpanKindStep {
				if bytes > ^uint64(0)-totals[i] {
					return fmt.Errorf("cudaotlp: byte rollup overflow")
				}
				totals[i] += bytes
			}
			parent = spans[i].ParentID
		}
	}
	for i, bytes := range totals {
		s := &spans[i]
		if s.End <= s.Start {
			continue
		}
		if s.Attrs == nil {
			s.Attrs = map[string]any{}
		}
		s.Attrs["step.dram_bytes"] = bytes
		s.Attrs["step.dram_bytes_model"] = "analytical_global_accesses"
		gbps := float64(bytes) / float64(s.End-s.Start)
		s.Attrs["step.achieved_dram_gbps"] = gbps
		s.Attrs["step.dram_bw_utilization_pct"] = 100 * gbps / peakMemoryGBps
	}
	return nil
}
