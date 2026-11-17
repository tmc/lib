package mega

import (
	"errors"
	"fmt"
	"reflect"
	"slices"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// A Buffer names a range of device memory.
type Buffer struct {
	Name  string
	Ptr   driver.DevicePtr
	Bytes int
}

// A Launch is one bound launch: a configured launcher, the arguments it is
// launched with, and the class its device time is attributed to.
type Launch struct {
	// Class is the caller's label, such as "gemm" or "norm". Launches
	// sharing a class are reported together.
	Class string

	// Launcher is the configured kernel launch. A [Device] sets its stream.
	// It is nil only for a launch run on a [Sim].
	Launcher *cuda.Launcher

	// Args are the kernel's arguments, as [cudalaunch.Launcher.Launch]
	// takes them.
	Args []any
}

// A Step is an ordered list of bound launches that an engine issues as one
// unit of work.
type LaunchStep struct {
	Launches []Launch

	// Output is the buffer an engine reads back after each step. It is
	// required by the modes that read and ignored by the others.
	Output Buffer
}

// A Device runs launches on one stream of one device. All of its work is
// queued in call order. [NewDevice] returns the CUDA implementation and [Sim]
// a host model; a Device is not safe for concurrent use.
type Device interface {
	// Launch queues l and returns without waiting for it.
	Launch(l Launch) error

	// Stamp queues a device timestamp in the numbered slot, replacing what
	// the slot held. The timestamp is taken when the work queued before it
	// completes.
	Stamp(slot int) error

	// Elapsed returns the device time between two stamps, both of which
	// have completed.
	Elapsed(from, to int) (time.Duration, error)

	// Wait blocks until all queued work has completed.
	Wait() error

	// Read waits for queued work and copies b to dst, which holds b.Bytes.
	Read(b Buffer, dst []byte) error

	// Write waits for queued work and copies src, of b.Bytes, to b.
	Write(b Buffer, src []byte) error

	// Graph builds a replayable graph that runs launches in order.
	Graph(launches []Launch) (Replayer, error)

	// Clock returns the host's monotonic time. Wall-clock results are
	// differences of it.
	Clock() time.Duration
}

// A Replayer is a step built as a graph once and replayed. It runs the arguments it was
// built with until SetArgs replaces them.
type Replayer interface {
	// Replay queues one run of the graph.
	Replay() error

	// SetArgs replaces the arguments of launch i in later replays. No
	// replay may be in flight.
	SetArgs(i int, args ...any) error

	Close() error
}

// A Plan is a step prepared for measurement on one device.
//
// A Plan owns a copy of its step. Changing the Step value, or a slice in it,
// after [NewPlan] changes nothing the Plan runs; [Plan.SetArgs] is the one
// way to change an argument, and it changes it in every mode. That rule
// exists for the graph modes, which would otherwise replay the arguments
// captured when the graph was built while the other modes ran the new ones.
type Plan struct {
	dev   Device
	step  LaunchStep
	graph Replayer
}

// NewPlan returns a plan that runs step on dev. The caller keeps the kernels,
// modules and device memory the step uses live until [Plan.Close].
//
// NewPlan refuses an argument that is a Go pointer, other than a
// [interface{ Ptr() driver.DevicePtr }]: a graph copies what the pointer refers to
// when it is built, so a later write through the pointer would reach the
// modes that launch directly and not the graph. Pass such values by value.
func NewPlan(dev Device, step LaunchStep) (*Plan, error) {
	if dev == nil {
		return nil, errors.New("cudasteprun: nil device")
	}
	if len(step.Launches) == 0 {
		return nil, errors.New("cudasteprun: step has no launches")
	}
	p := &Plan{dev: dev, step: LaunchStep{Launches: slices.Clone(step.Launches), Output: step.Output}}
	for i := range p.step.Launches {
		l := &p.step.Launches[i]
		if l.Class == "" {
			return nil, fmt.Errorf("cudasteprun: launch %d has no class", i)
		}
		if err := checkArgs(l.Args); err != nil {
			return nil, fmt.Errorf("cudasteprun: launch %d (%s): %w", i, l.Class, err)
		}
		l.Args = slices.Clone(l.Args)
	}
	return p, nil
}

func checkArgs(args []any) error {
	for j, a := range args {
		if a == nil {
			return fmt.Errorf("argument %d is nil", j)
		}
		if _, ok := a.(interface{ Ptr() driver.DevicePtr }); ok {
			continue
		}
		switch reflect.TypeOf(a).Kind() {
		case reflect.Pointer, reflect.UnsafePointer:
			return fmt.Errorf("argument %d is a Go pointer (%T): pass the value, which a graph can capture", j, a)
		}
	}
	return nil
}

// Len returns the number of launches in the plan's step.
func (p *Plan) Len() int { return len(p.step.Launches) }

// SetArgs replaces the arguments of launch i for every later run, in every
// mode. If the plan has built its graph, the graph's node is updated in place
// and the graph is not rebuilt.
//
// The kernel, grid and block of the launch do not change, and neither a Device
// nor CUDA checks that the new values mean what the caller intends: an update
// with the wrong buffer is accepted and runs. SetArgs waits for queued work
// first, since a graph must not be updated while a replay is in flight.
func (p *Plan) SetArgs(i int, args ...any) error {
	if i < 0 || i >= len(p.step.Launches) {
		return fmt.Errorf("cudasteprun: set arguments of launch %d of %d", i, len(p.step.Launches))
	}
	if err := checkArgs(args); err != nil {
		return fmt.Errorf("cudasteprun: launch %d (%s): %w", i, p.step.Launches[i].Class, err)
	}
	args = slices.Clone(args)
	if p.graph != nil {
		if err := p.dev.Wait(); err != nil {
			return fmt.Errorf("cudasteprun: wait before update: %w", err)
		}
		if err := p.graph.SetArgs(i, args...); err != nil {
			return fmt.Errorf("cudasteprun: update graph launch %d (%s): %w", i, p.step.Launches[i].Class, err)
		}
	}
	p.step.Launches[i].Args = args
	return nil
}

// Close waits for queued work and releases the plan's graph, if it built one.
// It does not close the device.
func (p *Plan) Close() error {
	if p.graph == nil {
		return nil
	}
	err := p.dev.Wait()
	if cerr := p.graph.Close(); err == nil {
		err = cerr
	}
	p.graph = nil
	if err != nil {
		return fmt.Errorf("cudasteprun: close: %w", err)
	}
	return nil
}

func (p *Plan) buildGraph() error {
	if p.graph != nil {
		return nil
	}
	g, err := p.dev.Graph(p.step.Launches)
	if err != nil {
		return fmt.Errorf("cudasteprun: build graph: %w", err)
	}
	p.graph = g
	return nil
}

func checkBuffer(b Buffer) error {
	if b.Bytes <= 0 {
		return fmt.Errorf("buffer %q has %d bytes", b.Name, b.Bytes)
	}
	return nil
}
