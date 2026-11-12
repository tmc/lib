package cudahostemu

import (
	"fmt"
	"strings"
	"time"
)

// A BlockOrder is the order in which a launch runs its blocks, or, in a
// concurrent launch, starts them.
type BlockOrder int

const (
	GridOrder    BlockOrder = iota // x fastest, then y, then z
	ReverseOrder                   // grid order reversed
	ShuffleOrder                   // a permutation drawn from Schedule.Seed
)

func (o BlockOrder) String() string {
	switch o {
	case GridOrder:
		return "grid"
	case ReverseOrder:
		return "reverse"
	case ShuffleOrder:
		return "shuffle"
	}
	return fmt.Sprintf("BlockOrder(%d)", int(o))
}

// A Schedule chooses how the emulator runs a launch, so that a test can
// put a kernel's grid barriers and bounded waits under adversarial block
// orders and replay a failing one. The zero Schedule is the emulator's
// default: blocks one after another in grid order, on the host's clock.
//
// A Schedule applies to launches through eg_emu_launch, CUDAHOSTEMU_LAUNCH,
// run_grid and run_cluster_grid. It becomes -D flags (see [Schedule.Flags]
// and the schedule-control comment in cudahostemu.h), so a failing
// schedule replays from its flags, which [Run]'s errors name.
type Schedule struct {
	// Order is the order of blocks, or of whole clusters.
	Order BlockOrder

	// Seed draws ShuffleOrder's permutation and the schedule points'
	// perturbations.
	Seed uint64

	// Points perturbs each thread at schedule points (spin-wait polls,
	// __syncthreads and atomics) with yields and short sleeps drawn from
	// Seed. The same seed gives the same draws, not the same interleaving.
	Points bool

	// Concurrent runs every block of a non-cluster launch at once, as a
	// cooperative grid runs, so that grid barriers complete. The program
	// must keep per-block shared memory in CUDAHOSTEMU_SHARED or dynamic
	// shared memory; a concurrent launch fails if there is static
	// __shared__ storage.
	Concurrent bool

	// Stall, in a concurrent launch, holds back block StallBlock (linear,
	// x fastest) until every other block has exited.
	Stall      bool
	StallBlock int

	// Fibers runs the launch on the fiber engine (EG_EMU_FIBERS): on
	// arm64 the lanes of each warp run as fibers on one host thread and
	// switch only where they synchronize or wait; elsewhere threads come
	// from a pool kept between launches, not started per launch. Results
	// do not change for a program free of data races.
	Fibers bool

	// ClockStep, if positive, makes eg_emu_now_ns a virtual clock that
	// every read advances by ClockStep, the rule of
	// [github.com/tmc/lib/nvidia/x/virtualclock].
	ClockStep time.Duration
}

// Flags returns the compiler flags that select s.
func (s Schedule) Flags() []string {
	var f []string
	if s.Order != GridOrder {
		f = append(f, fmt.Sprintf("-DEG_EMU_BLOCK_ORDER=%d", int(s.Order)))
	}
	if s.Seed != 0 {
		f = append(f, fmt.Sprintf("-DEG_EMU_SEED=%dull", s.Seed))
	}
	if s.Points {
		f = append(f, "-DEG_EMU_SCHED_POINTS=1")
	}
	if s.Concurrent {
		f = append(f, "-DEG_EMU_CONCURRENT=1")
	}
	if s.Stall {
		f = append(f, fmt.Sprintf("-DEG_EMU_STALL_BLOCK=%d", s.StallBlock))
	}
	if s.Fibers {
		f = append(f, "-DEG_EMU_FIBERS=1")
	}
	if s.ClockStep > 0 {
		f = append(f, fmt.Sprintf("-DEG_EMU_CLOCK_STEP_NS=%dull", int64(s.ClockStep)))
	}
	return f
}

func (s Schedule) check() error {
	switch {
	case s.Order < GridOrder || s.Order > ShuffleOrder:
		return fmt.Errorf("cudahostemu: unknown block order %v", s.Order)
	case s.Stall && !s.Concurrent:
		return fmt.Errorf("cudahostemu: a stalled block needs a concurrent schedule")
	case s.Stall && s.StallBlock < 0:
		return fmt.Errorf("cudahostemu: stalled block %d", s.StallBlock)
	case s.ClockStep < 0:
		return fmt.Errorf("cudahostemu: negative clock step %v", s.ClockStep)
	}
	return nil
}

// String returns s's flags, the form in which to replay it.
func (s Schedule) String() string {
	f := s.Flags()
	if len(f) == 0 {
		return "default"
	}
	return strings.Join(f, " ")
}
