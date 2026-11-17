package timing_test

import (
	"context"
	"math/rand/v2"

	"github.com/tmc/lib/nvidia/x/host/timing"
)

// A fakeGPU models a device in microseconds. A foreground step is a run
// of kernel launches whose time varies uniformly by ±jitter, and a
// rare step, with probability spike, takes up to twice as long. While the
// background runs, the step loses share of its speed to the SMs the
// background holds, and each launch waits for a background block to end,
// a uniform fraction of the block's lifetime, because a running block
// cannot be asked to leave.
type fakeGPU struct {
	rng     *rand.Rand
	step    float64 // alone step time
	jitter  float64 // relative half-width of the step's noise
	kernels int     // launches per step
	weights int64
	spike   float64 // probability that a step takes 1 to 2 times longer

	block   float64 // background block lifetime
	share   float64 // foreground slowdown from the SMs the background holds
	rate    float64 // background units per microsecond alone
	keep    float64 // share of its solo rate the background keeps beside the step
	running bool
	work    timing.Work

	steps       int    // foreground steps run
	kinds       []bool // per step, whether the background was running
	starts, ups int    // Start calls and Stop calls
}

func newFake(seed uint64) *fakeGPU {
	return &fakeGPU{
		rng:     rand.New(rand.NewPCG(seed, 1)),
		step:    7000,
		jitter:  0.01,
		kernels: 100,
		weights: 8 << 30,
		block:   2,
		share:   0.002,
		rate:    400,
		keep:    0.25,
	}
}

func (f *fakeGPU) gpu(name string) timing.GPU {
	return timing.GPU{Name: name, L2Bytes: 128 << 20, Foreground: fg{f}, Background: bg{f}}
}

type fg struct{ f *fakeGPU }

func (s fg) WeightBytes() int64 { return s.f.weights }

func (s fg) Step(context.Context) (float64, error) {
	f := s.f
	t := f.step * (1 + f.jitter*(2*f.rng.Float64()-1))
	if f.spike > 0 && f.rng.Float64() < f.spike {
		t *= 1 + f.rng.Float64()
	}
	if f.running {
		t *= 1 + f.share
		for range f.kernels {
			t += f.block * f.rng.Float64()
		}
		f.work.Units += t * f.rate * f.keep
		f.work.Time += t
	}
	f.steps++
	f.kinds = append(f.kinds, f.running)
	return t, nil
}

type bg struct{ f *fakeGPU }

func (b bg) Start(context.Context) error {
	b.f.running, b.f.work = true, timing.Work{}
	b.f.starts++
	return nil
}

func (b bg) Stop(context.Context) (timing.Work, error) {
	b.f.running = false
	b.f.ups++
	return b.f.work, nil
}

func (b bg) Solo(context.Context) (timing.Work, error) {
	const window = 1000
	return timing.Work{Units: window * b.f.rate * (1 - 0.02*b.f.rng.Float64()), Time: window}, nil
}
