package ncclx

import (
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
)

// PlanGreenComm plans a device of totalSMs SMs as two green contexts: a
// kernel partition (partition 0, [graph.RoleCompute]) for a persistent
// megakernel and a collective partition (partition 1,
// [graph.RoleFabric]) of at least commSMs SMs for NCCL. The kernel
// partition takes the rest of the SMs the driver's groups allow; with
// coscheduled groups that can be fewer than totalSMs-commSMs (on GB10, 24
// of 48 rather than 40), and g.IgnoreCoscheduling lifts the limit.
func PlanGreenComm(arch string, totalSMs, commSMs int, g graph.Granularity) (graph.Plan, error) {
	if commSMs <= 0 || commSMs >= totalSMs {
		return graph.Plan{}, fmt.Errorf("nccldev: %d collective SMs of %d", commSMs, totalSMs)
	}
	frac := float64(commSMs) / float64(totalSMs)
	return graph.ComputePlan(arch, totalSMs, g, []graph.Spec{
		{Role: graph.RoleCompute, Fraction: 1 - frac},
		{Role: graph.RoleFabric, MinSMs: commSMs, Fraction: frac},
	})
}

// A GreenCommPartition is a device split by [PlanGreenComm] into a kernel
// green context and a collective green context, each with a stream.
// Launch NCCL collectives on [GreenCommPartition.CommStream] and the
// persistent kernel on [GreenCommPartition.KernelStream].
type GreenCommPartition struct {
	Plan  graph.Plan
	parts *graph.Partitions
}

// OpenGreenComm creates the green contexts of plan, which must come from
// [PlanGreenComm]. The caller must have called [driver.Init].
func OpenGreenComm(dev driver.Device, plan graph.Plan) (*GreenCommPartition, error) {
	if len(plan.Partitions) != 2 || plan.Partitions[0].Spec.Role != graph.RoleCompute || plan.Partitions[1].Spec.Role != graph.RoleFabric {
		return nil, fmt.Errorf("nccldev: plan is not a kernel and collective split")
	}
	p, err := graph.Open(dev, plan)
	if err != nil {
		return nil, fmt.Errorf("nccldev: %w", err)
	}
	return &GreenCommPartition{Plan: plan, parts: p}, nil
}

// KernelStream returns the kernel partition's stream.
func (g *GreenCommPartition) KernelStream() driver.Stream { return g.parts.Stream(0) }

// CommStream returns the collective partition's stream.
func (g *GreenCommPartition) CommStream() driver.Stream { return g.parts.Stream(1) }

// KernelContext returns the kernel partition's context, in which to load
// the persistent kernel's module.
func (g *GreenCommPartition) KernelContext() (driver.Context, error) {
	return driver.CtxFromGreenCtx(g.parts.GreenCtx(0))
}

// CommContext returns the collective partition's context.
func (g *GreenCommPartition) CommContext() (driver.Context, error) {
	return driver.CtxFromGreenCtx(g.parts.GreenCtx(1))
}

// Close destroys the streams and green contexts. No work may be pending
// on them.
func (g *GreenCommPartition) Close() error { return g.parts.Close() }
