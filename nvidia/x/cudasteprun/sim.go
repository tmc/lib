package cudasteprun

import (
	"errors"
	"fmt"
	"slices"
	"time"
)

// A SimOp is the single argument of a launch run on a [Sim]: the device time
// the launch takes and what it does to device memory.
type SimOp struct {
	Duration time.Duration
	Run      func(mem []byte) // may be nil
}

// A Sim is a [Device] that runs on the host, for tests of code that builds and
// measures plans. It models one stream: the device runs operations in order,
// each starting when the previous one has finished and the host has submitted
// it, and every host call advances the host's clock by a fixed cost. It models
// no kernel, cache, or driver, and its times predict nothing about a GPU.
//
// A launch on a Sim has a nil Launcher and one argument, a [SimOp]. A
// [Buffer]'s Ptr is an offset into Mem.
type Sim struct {
	// Mem is the device memory.
	Mem []byte

	// Host time taken by each call that submits a launch, queues a
	// timestamp, replays a graph, or copies a buffer.
	SubmitCost, StampCost, ReplayCost, CopyCost time.Duration

	host   time.Duration // host clock
	free   time.Duration // when the device finishes its queued work
	stamps []time.Duration
}

// NewSim returns a Sim with size bytes of zeroed device memory and no host
// costs.
func NewSim(size int) *Sim { return &Sim{Mem: make([]byte, size)} }

func simOp(l Launch) (SimOp, error) {
	if len(l.Args) != 1 {
		return SimOp{}, fmt.Errorf("cudasteprun: sim launch has %d arguments, want one SimOp", len(l.Args))
	}
	op, ok := l.Args[0].(SimOp)
	if !ok {
		return SimOp{}, fmt.Errorf("cudasteprun: sim launch argument is %T, want SimOp", l.Args[0])
	}
	return op, nil
}

func (s *Sim) run(op SimOp) {
	s.free = max(s.free, s.host) + op.Duration
	if op.Run != nil {
		op.Run(s.Mem)
	}
}

// Launch implements [Device].
func (s *Sim) Launch(l Launch) error {
	op, err := simOp(l)
	if err != nil {
		return err
	}
	s.host += s.SubmitCost
	s.run(op)
	return nil
}

// Stamp implements [Device].
func (s *Sim) Stamp(slot int) error {
	if slot < 0 {
		return fmt.Errorf("cudasteprun: stamp slot %d", slot)
	}
	for len(s.stamps) <= slot {
		s.stamps = append(s.stamps, -1)
	}
	s.host += s.StampCost
	s.stamps[slot] = max(s.free, s.host)
	return nil
}

// Elapsed implements [Device].
func (s *Sim) Elapsed(from, to int) (time.Duration, error) {
	for _, slot := range []int{from, to} {
		if slot < 0 || slot >= len(s.stamps) || s.stamps[slot] < 0 {
			return 0, fmt.Errorf("cudasteprun: stamp slot %d not recorded", slot)
		}
	}
	return s.stamps[to] - s.stamps[from], nil
}

// Wait implements [Device].
func (s *Sim) Wait() error {
	s.host = max(s.host, s.free)
	return nil
}

func (s *Sim) span(b Buffer, n int) ([]byte, error) {
	if b.Bytes != n {
		return nil, fmt.Errorf("cudasteprun: buffer %q is %d bytes, host slice is %d", b.Name, b.Bytes, n)
	}
	if b.Bytes < 0 || uint64(b.Ptr) > uint64(len(s.Mem)) || uint64(b.Bytes) > uint64(len(s.Mem))-uint64(b.Ptr) {
		return nil, fmt.Errorf("cudasteprun: buffer %q is outside sim memory", b.Name)
	}
	return s.Mem[b.Ptr : int(b.Ptr)+b.Bytes], nil
}

// Read implements [Device].
func (s *Sim) Read(b Buffer, dst []byte) error {
	mem, err := s.span(b, len(dst))
	if err != nil {
		return err
	}
	s.Wait()
	s.host += s.CopyCost
	copy(dst, mem)
	return nil
}

// Write implements [Device].
func (s *Sim) Write(b Buffer, src []byte) error {
	mem, err := s.span(b, len(src))
	if err != nil {
		return err
	}
	s.Wait()
	s.host += s.CopyCost
	copy(mem, src)
	return nil
}

// Clock implements [Device]. It returns the simulated host time.
func (s *Sim) Clock() time.Duration { return s.host }

// Graph implements [Device]. A replay costs one ReplayCost and then runs the
// operations back to back.
func (s *Sim) Graph(launches []Launch) (Replayer, error) {
	g := &simGraph{sim: s}
	for i, l := range launches {
		op, err := simOp(l)
		if err != nil {
			return nil, fmt.Errorf("launch %d: %w", i, err)
		}
		g.ops = append(g.ops, op)
	}
	return g, nil
}

type simGraph struct {
	sim    *Sim
	ops    []SimOp
	closed bool
}

func (g *simGraph) Replay() error {
	if g.closed {
		return errors.New("cudasteprun: sim graph is closed")
	}
	g.sim.host += g.sim.ReplayCost
	for _, op := range slices.Clone(g.ops) {
		g.sim.run(op)
	}
	return nil
}

func (g *simGraph) SetArgs(i int, args ...any) error {
	if g.closed {
		return errors.New("cudasteprun: sim graph is closed")
	}
	op, err := simOp(Launch{Args: args})
	if err != nil {
		return err
	}
	g.ops[i] = op
	return nil
}

func (g *simGraph) Close() error {
	g.closed = true
	return nil
}
