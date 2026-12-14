package qwen3

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
)

// planSMLimit builds a validated single-partition CUDA green-context plan
// holding exactly smLimit SMs on a device with totalSMs SMs and granularity g.
func planSMLimit(arch string, totalSMs int, g graph.Granularity, smLimit int) (graph.Plan, error) {
	if smLimit <= 0 {
		return graph.Plan{}, fmt.Errorf("qwen3: sm_limit %d must be > 0", smLimit)
	}
	if totalSMs <= 0 {
		return graph.Plan{}, fmt.Errorf("qwen3: invalid device SM count %d", totalSMs)
	}
	if g.Min <= 0 || g.Alignment <= 0 {
		return graph.Plan{}, fmt.Errorf("qwen3: invalid SM split granularity %+v", g)
	}
	granule := g.Granule()
	maxUsable := (totalSMs / granule) * granule
	if g.Groups > 0 {
		maxUsable = min(maxUsable, g.Groups*granule)
	}
	if smLimit > maxUsable {
		return graph.Plan{}, fmt.Errorf("qwen3: sm_limit %d exceeds max partitionable SMs %d (device total %d, granule %d)",
			smLimit, maxUsable, totalSMs, granule)
	}
	if smLimit%granule != 0 {
		return graph.Plan{}, fmt.Errorf("qwen3: sm_limit %d must be a multiple of device SM granule %d (max %d)",
			smLimit, granule, maxUsable)
	}
	spec := graph.Spec{
		Role:     graph.RoleCompute,
		MinSMs:   smLimit,
		Fraction: float64(smLimit) / float64(totalSMs),
	}
	plan, err := graph.ComputePlan(arch, totalSMs, g, []graph.Spec{spec})
	if err != nil {
		return graph.Plan{}, fmt.Errorf("qwen3: plan sm_limit=%d: %w", smLimit, err)
	}
	if len(plan.Partitions) != 1 || plan.Partitions[0].SMs != smLimit {
		return graph.Plan{}, fmt.Errorf("qwen3: green partition planned %d SMs, want %d", plan.Partitions[0].SMs, smLimit)
	}
	return plan, nil
}

// openStreamForSMLimit creates a CUDA stream on dev. When smLimit == 0 it
// returns a standard stream using all device SMs. When smLimit > 0 it opens a
// single-partition CUDA green context restricted to smLimit SMs and returns a
// non-blocking green stream; the caller must close the stream before closing
// the returned *graph.Partitions.
func openStreamForSMLimit(dev *cuda.Device, smLimit int) (*cuda.Stream, *graph.Partitions, error) {
	if smLimit < 0 {
		return nil, nil, fmt.Errorf("qwen3: invalid sm_limit %d (must be >= 0)", smLimit)
	}
	if smLimit == 0 {
		s, err := dev.NewStream()
		return s, nil, err
	}
	if err := graph.Supported(); err != nil {
		return nil, nil, fmt.Errorf("qwen3: sm_limit=%d requires CUDA green contexts: %w", smLimit, err)
	}
	maj, minor, err := dev.ComputeCapability()
	if err != nil {
		return nil, nil, fmt.Errorf("qwen3: compute capability: %w", err)
	}
	arch := fmt.Sprintf("sm_%d%d", maj, minor)

	totalSMs, g, err := graph.DeviceGranularity(dev.Raw())
	if err != nil {
		return nil, nil, fmt.Errorf("qwen3: device sm granularity: %w", err)
	}
	if g.Min <= 0 || g.Alignment <= 0 {
		dg, derr := graph.DefaultGranularity(arch)
		if derr != nil {
			return nil, nil, fmt.Errorf("qwen3: default granularity for %s: %w", arch, derr)
		}
		g = dg
	}
	// qwen3 kernels do not launch thread-block clusters, so IgnoreCoscheduling
	// allows partitioning across all SM groups on GB10 (6 x 8 = 48 SMs).
	g.IgnoreCoscheduling = true
	g, err = graph.DeviceSplit(dev.Raw(), g)
	if err != nil {
		return nil, nil, fmt.Errorf("qwen3: simulate SM split: %w", err)
	}

	plan, err := planSMLimit(arch, totalSMs, g, smLimit)
	if err != nil {
		return nil, nil, err
	}
	parts, err := graph.Open(dev.Raw(), plan)
	if err != nil {
		return nil, nil, fmt.Errorf("qwen3: open green context (%d SMs): %w", smLimit, err)
	}
	s, err := dev.NewGreenStream(parts.GreenCtx(0))
	if err != nil {
		_ = parts.Close()
		return nil, nil, fmt.Errorf("qwen3: green stream (%d SMs): %w", smLimit, err)
	}
	return s, parts, nil
}
