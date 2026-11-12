package cudasteprun_test

import (
	"fmt"
	"time"

	"github.com/tmc/lib/nvidia/x/cudasteprun"
)

// A step of three launches in two classes is measured on the host model. The
// times are the model's, not a GPU's: they show what each mode reports.
func ExamplePlan_Measure() {
	sim := cudasteprun.NewSim(8)
	sim.SubmitCost, sim.StampCost, sim.ReplayCost = 10*time.Microsecond, 2*time.Microsecond, 15*time.Microsecond
	launch := func(class string, d time.Duration) cudasteprun.Launch {
		return cudasteprun.Launch{Class: class, Args: []any{cudasteprun.SimOp{Duration: d}}}
	}
	plan, err := cudasteprun.NewPlan(sim, cudasteprun.Step{Launches: []cudasteprun.Launch{
		launch("matmul", 4*time.Microsecond),
		launch("norm", 3*time.Microsecond),
		launch("matmul", 2*time.Microsecond),
	}})
	if err != nil {
		fmt.Println(err)
		return
	}
	defer plan.Close()

	rep, err := plan.Measure(cudasteprun.Config{Rounds: 6})
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, m := range rep.Modes {
		fmt.Printf("%-6s device %v, wall %v, %d samples\n", m.Mode, m.Device.Median, m.Wall.Median, m.Samples)
	}
	p := rep.Mode(cudasteprun.Events).Partition
	for _, c := range p.Classes {
		fmt.Printf("%s: %v in %d launches\n", c.Class, c.Time, c.Launches)
	}
	fmt.Printf("unattributed %v, sum %v of span %v\n", p.Unattributed, p.Sum(), p.Span)
	for _, c := range rep.Comparisons {
		fmt.Printf("%v against %v: %v, %v\n", c.Mode, c.Base, c.Diff, c.Verdict.Outcome)
	}
	// Output:
	// queued device 32µs, wall 34µs, 12 samples
	// graph  device 24µs, wall 26µs, 12 samples
	// events device 36µs, wall 38µs, 12 samples
	// matmul: 25µs in 2 launches
	// norm: 11µs in 1 launches
	// unattributed 0s, sum 36µs of span 36µs
	// graph against queued: -8µs, FASTER
	// events against queued: 4µs, SLOWER
}

// The fourth launch writes four bytes past the end of its 16-byte output. It
// writes the same bytes every run, so the outputs agree between runs; the
// guard declared after the output is what catches it.
func ExamplePlan_Repeatable() {
	sim := cudasteprun.NewSim(32)
	out := cudasteprun.Buffer{Name: "out", Ptr: 0, Bytes: 16}
	guard := cudasteprun.Buffer{Name: "after-out", Ptr: 16, Bytes: 16}
	fill := func(class string, n int) cudasteprun.Launch {
		return cudasteprun.Launch{Class: class, Args: []any{cudasteprun.SimOp{Run: func(mem []byte) {
			for i := 0; i < n; i++ {
				mem[i]++
			}
		}}}}
	}
	var step cudasteprun.Step
	for i := 0; i < 6; i++ {
		step.Launches = append(step.Launches, fill("fill", 16))
	}
	step.Launches[3] = fill("long-fill", 20)

	plan, err := cudasteprun.NewPlan(sim, step)
	if err != nil {
		fmt.Println(err)
		return
	}
	defer plan.Close()
	v, err := plan.Repeatable(cudasteprun.Check{Outputs: []cudasteprun.Buffer{out}, Guards: []cudasteprun.Buffer{guard}})
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(v)
	// Output:
	// guard buffer modified: first after launch 3 (step 0, launch 3, class long-fill): buffer after-out, 4 bytes at offset 0 (bisection over prefixes; 4 prefixes, 2 trials each, 22 launches, 14 buffer reads)
}
