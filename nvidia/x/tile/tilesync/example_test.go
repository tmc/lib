package tilesync_test

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda/graph"
	"github.com/tmc/lib/nvidia/x/tile/tilesync"
)

func Example() {
	m, err := tilesync.NewStreamK(8, 2)
	if err != nil {
		panic(err)
	}
	counts, err := m.TargetCounts()
	if err != nil {
		panic(err)
	}

	g := graph.Granularity{Min: 8, Alignment: 8, Groups: 6, IgnoreCoscheduling: true}
	plan, err := graph.ComputePlan("sm_121a", tilesync.DefaultGB10SMs, g, []graph.Spec{
		{Role: graph.RoleCompute, Fraction: 0.5},
		{Role: graph.RoleDecode, Fraction: 0.5},
	})
	if err != nil {
		panic(err)
	}

	err = tilesync.CheckAdmission(tilesync.Admission{
		Mode:         tilesync.ProgressDisjointGreenSMs,
		GreenPlan:    &plan,
		ProducerRole: graph.RoleCompute,
		ConsumerRole: graph.RoleDecode,
		SpinLimit:    tilesync.DefaultSpinLimit,
	}, m)
	fmt.Printf("tiles=%d target=%d admitted=%v\n", len(counts), counts[0], err == nil)
	// Output:
	// tiles=8 target=2 admitted=true
}

func ExampleCheckAdmission() {
	m, _ := tilesync.NewOneToOne(48)

	sharedErr := tilesync.CheckAdmission(tilesync.Admission{
		Mode:      tilesync.ProgressSharedContext,
		TotalSMs:  tilesync.DefaultGB10SMs,
		SpinLimit: tilesync.DefaultSpinLimit,
	}, m)

	g := graph.Granularity{Min: 8, Alignment: 8, Groups: 6, IgnoreCoscheduling: true}
	plan, _ := graph.ComputePlan("sm_121a", tilesync.DefaultGB10SMs, g, []graph.Spec{
		{Role: graph.RoleCompute, Fraction: 2.0 / 3.0},
		{Role: graph.RoleDecode, Fraction: 1.0 / 3.0},
	})
	disjointErr := tilesync.CheckAdmission(tilesync.Admission{
		Mode:         tilesync.ProgressDisjointGreenSMs,
		GreenPlan:    &plan,
		ProducerRole: graph.RoleCompute,
		ConsumerRole: graph.RoleDecode,
		SpinLimit:    tilesync.DefaultSpinLimit,
	}, m)

	fmt.Printf("shared_denied=%v disjoint_admitted=%v\n",
		errors.Is(sharedErr, tilesync.ErrAdmissionDenied),
		disjointErr == nil)
	// Output:
	// shared_denied=true disjoint_admitted=true
}

func ExampleSimulate() {
	m, _ := tilesync.NewOneToOne(tilesync.DefaultGB10SMs)

	_, sharedErr := tilesync.Simulate(tilesync.SimConfig{
		Mode:      tilesync.ProgressSharedContext,
		TotalSMs:  tilesync.DefaultGB10SMs,
		Order:     tilesync.ScheduleConsumerFirst,
		SpinLimit: 32,
	}, m)

	res, disjointErr := tilesync.Simulate(tilesync.SimConfig{
		Mode:        tilesync.ProgressDisjointGreenSMs,
		TotalSMs:    tilesync.DefaultGB10SMs,
		ProducerSMs: 24,
		ConsumerSMs: 24,
		Order:       tilesync.ScheduleConsumerFirst,
		SpinLimit:   32,
	}, m)

	fmt.Printf("shared_starved=%v disjoint_ok=%v completed=%d/%d\n",
		errors.Is(sharedErr, tilesync.ErrSpinExhausted),
		disjointErr == nil,
		res.ProducersCompleted,
		res.ConsumersCompleted)
	// Output:
	// shared_starved=true disjoint_ok=true completed=48/48
}
