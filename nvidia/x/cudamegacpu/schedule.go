package cudamegacpu

import (
	"encoding/binary"
	"errors"
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/tmc/lib/nvidia/x/cudamega"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

// RunSchedule executes a schedule image of p, the bytes
// [cudamega.Schedule.Bytes] returns, the way the worker
// [cudamega.Program.ScheduleSource] emits does: one OS thread per worker
// thread, each CTA walking its own list in order, thread zero spinning on
// each wait, claimers draining queues through an atomic head.
//
// It reads the image as words and does not decode it through cudamega, and
// it does not call [cudamega.Schedule.Verify]: a schedule Verify would
// refuse runs here as it would on the device, and ends in the abort code the
// device would write. The geometry is the executor's admission, which must
// equal both the program's grid and the image's list count.
//
// Result.StartOrder is the schedule worker's layout: the ticket counter, the
// entry arrivals and release words, then each descriptor's one-based start
// ticket in image order, zero for a descriptor that never started.
//
// Like [Executor.Run], this shares the statement of the program with the
// worker under test; [Reference] is the independent oracle.
func (e *Executor) RunSchedule(p *cudamega.Program, image []byte, input []uint32, epoch uint64, abort uint32) (Result, error) {
	if e == nil {
		return Result{}, fmt.Errorf("cudamegacpu: nil executor")
	}
	if p == nil {
		return Result{}, fmt.Errorf("cudamegacpu: nil program")
	}
	if epoch == 0 {
		return Result{}, fmt.Errorf("cudamegacpu: zero epoch: abort code %d", stepdesc.AbortBadExtent)
	}
	steps := p.Steps()
	for _, s := range steps {
		op := s.Operation
		if _, typed := op.MoE(); typed || op.Kind == cudamega.MoEGateUp || op.Kind == cudamega.MoECombine {
			return Result{}, fmt.Errorf("cudamegacpu: task %q: schedules carry no MoE operations; typed programs require RunMoE", s.Task.ID)
		}
		if op.Body == nil && op.Kind != cudamega.Add && op.Kind != cudamega.Multiply {
			return Result{}, fmt.Errorf("cudamegacpu: task %q: schedules carry scalar operations only", s.Task.ID)
		}
	}
	inv, err := p.Invocation(uint64(len(input)))
	if err != nil {
		return Result{}, fmt.Errorf("cudamegacpu: invocation: %w", err)
	}
	layout, err := p.Storage(uint64(len(input)))
	if err != nil {
		return Result{}, fmt.Errorf("cudamegacpu: %w", err)
	}
	grid, a := p.Grid(), e.admission
	if a.ResidentCTAs != grid.CTAs || a.WorkerThreads != grid.ThreadsPerCTA {
		return Result{}, fmt.Errorf("cudamegacpu: launched %dx%d, generated for %dx%d: abort code %d",
			a.ResidentCTAs, a.WorkerThreads, grid.CTAs, grid.ThreadsPerCTA, stepdesc.AbortBadLaunch)
	}
	r := &scheduleRun{
		steps:   steps,
		layout:  layout,
		input:   input,
		ctas:    grid.CTAs,
		threads: grid.ThreadsPerCTA,
		spin:    grid.SpinLimit,
	}
	if r.spin == 0 {
		r.spin = cudamega.DefaultSpinLimit
	}
	if err := r.decode(image); err != nil {
		return Result{}, fmt.Errorf("cudamegacpu: %w: abort code %d", err, stepdesc.AbortBadLaunch)
	}
	r.scratch = make([]uint32, inv.ScratchWords)
	r.completed = make([]atomic.Uint32, len(steps))
	r.heads = make([]atomic.Uint32, len(r.queues)/2)
	r.startOrder = make([]uint64, 3+len(r.descs)/cudamega.DescWords)
	r.abort.Store(abort)
	r.cta = make([]scheduleCTA, r.ctas)
	for i := range r.cta {
		r.cta[i].barrier = newBarrier(r.threads)
	}

	errs := make([]error, int(r.ctas*r.threads))
	var wg sync.WaitGroup
	for cta := range r.ctas {
		for tid := range r.threads {
			wg.Add(1)
			go func() {
				defer wg.Done()
				// See Executor.run: a locked OS thread is the forward
				// progress a spinning worker needs.
				runtime.LockOSThread()
				defer runtime.UnlockOSThread()
				i := int(cta*r.threads + tid)
				if errs[i] = r.worker(cta, tid); errs[i] != nil {
					r.fail()
				}
			}()
		}
	}
	wg.Wait()
	if err := errors.Join(errs...); err != nil {
		return Result{}, fmt.Errorf("cudamegacpu: %w", err)
	}
	r.startOrder[0] = r.ticket.Load()
	r.startOrder[1] = r.arrivals.Load()
	r.startOrder[2] = r.released.Load()
	return Result{Scratch: r.scratch, StartOrder: r.startOrder, Abort: r.abort.Load()}, nil
}

// A scheduleRun is the state one execution of a schedule image shares across
// its workers: the buffers schedule_worker takes as parameters.
type scheduleRun struct {
	steps   []cudamega.Step
	layout  []cudamega.TaskStorage
	input   []uint32
	ctas    uint32
	threads uint32
	spin    uint64

	// starts, queues and descs are the image's list offsets, queue words
	// and descriptor words, exactly as uploaded.
	starts, queues, descs []int32

	scratch    []uint32
	completed  []atomic.Uint32
	heads      []atomic.Uint32
	abort      atomic.Uint32
	failed     atomic.Bool
	startOrder []uint64
	ticket     atomic.Uint64
	arrivals   atomic.Uint64
	released   atomic.Uint64
	cta        []scheduleCTA
}

// A scheduleCTA is one CTA's shared memory: the descriptor thread zero
// copied, and the words it tells the other threads.
//
// The entry verdict and the per-descriptor verdict are separate words, as
// they are on the device: thread zero writes stop for the first descriptor
// while a slower thread may still be reading entryStop.
type scheduleCTA struct {
	barrier   *barrier
	d         cudamega.Desc
	entryStop bool
	stop      bool
	claimed   uint32
}

// decode frames the image the way schedule_worker's prologue does. It is
// stricter only where the device would read out of bounds.
func (r *scheduleRun) decode(image []byte) error {
	const header = cudamega.ScheduleHeader
	if len(image)%4 != 0 || len(image) < 4*(header+1) {
		return fmt.Errorf("schedule image of %d bytes", len(image))
	}
	w := make([]int32, len(image)/4)
	for i := range w {
		w[i] = int32(binary.LittleEndian.Uint32(image[4*i:]))
	}
	if w[0] != cudamega.ScheduleMagic || w[1] != int32(r.ctas) || w[2] < 0 || w[3] < 0 {
		return fmt.Errorf("schedule image header %d %d %d %d is not one for %d CTAs", w[0], w[1], w[2], w[3], r.ctas)
	}
	lists, queues, total := int64(w[1]), int64(w[2]), int64(w[3])
	if int64(len(w)) != header+lists+1+2*queues+total*cudamega.DescWords {
		return fmt.Errorf("schedule image has %d words, its header implies more or fewer", len(w))
	}
	r.starts = w[header : header+lists+1]
	r.queues = w[header+lists+1 : header+lists+1+2*queues]
	r.descs = w[header+lists+1+2*queues:]
	for c := range lists {
		if r.starts[c] < 0 || r.starts[c+1] < r.starts[c] || int64(r.starts[c+1]) > total {
			return fmt.Errorf("schedule list %d spans [%d,%d) of %d descriptors", c, r.starts[c], r.starts[c+1], total)
		}
	}
	return nil
}

func (r *scheduleRun) fail() {
	r.failed.Store(true)
	for i := range r.cta {
		r.cta[i].barrier.breakWait()
	}
}

func (r *scheduleRun) wait(c *scheduleCTA) error {
	if !c.barrier.wait() {
		return fmt.Errorf("worker group canceled")
	}
	return nil
}

// worker is one thread of schedule_worker.
func (r *scheduleRun) worker(cta, tid uint32) error {
	c := &r.cta[cta]
	if tid == 0 {
		r.entry(cta, c)
	}
	if err := r.wait(c); err != nil {
		return err
	}
	if c.entryStop {
		return nil
	}
	for g := int(r.starts[cta]); g < int(r.starts[cta+1]); g++ {
		if tid == 0 {
			r.admit(g, c)
		}
		if err := r.wait(c); err != nil {
			return err
		}
		if c.stop {
			return nil
		}
		d := c.d
		if d[cudamega.DescOp] == cudamega.OpTile {
			r.tile(int(d[cudamega.DescTask]), uint32(d[cudamega.DescTile]), uint32(d[cudamega.DescTiles]), tid)
		} else {
			q := d[cudamega.DescQueue]
			tiles := uint32(r.queues[2*q+1])
			for {
				if tid == 0 {
					c.claimed = r.heads[q].Add(1) - 1
				}
				if err := r.wait(c); err != nil {
					return err
				}
				t := c.claimed
				if err := r.wait(c); err != nil {
					return err
				}
				if t >= tiles {
					break
				}
				r.tile(int(d[cudamega.DescTask]), t, tiles, tid)
			}
		}
		if err := r.wait(c); err != nil {
			return err
		}
		if tid == 0 && d[cudamega.DescSignal] >= 0 {
			r.completed[d[cudamega.DescSignal]].Add(1)
		}
		if err := r.wait(c); err != nil {
			return err
		}
	}
	return nil
}

// entry is thread zero's half of the entry protocol: refuse a nonzero
// counter or queue head, arrive, and wait for every CTA to arrive.
func (r *scheduleRun) entry(cta uint32, c *scheduleCTA) {
	for i := int(cta); i < len(r.completed); i += int(r.ctas) {
		if r.completed[i].Load() != 0 {
			r.abort.CompareAndSwap(0, stepdesc.AbortStaleCompletion)
		}
	}
	for i := int(cta); i < len(r.heads); i += int(r.ctas) {
		if r.heads[i].Load() != 0 {
			r.abort.CompareAndSwap(0, stepdesc.AbortStaleCompletion)
		}
	}
	arrival := r.arrivals.Add(1)
	if arrival > uint64(r.ctas) {
		r.abort.CompareAndSwap(0, stepdesc.AbortStaleCompletion)
	}
	if arrival == uint64(r.ctas) {
		r.released.Store(1)
	}
	for spins := uint64(0); r.released.Load() == 0; spins++ {
		if r.failed.Load() {
			break
		}
		if spins+1 >= r.spin {
			r.abort.CompareAndSwap(0, stepdesc.AbortSpinExhausted)
			break
		}
		runtime.Gosched()
	}
	c.entryStop = r.abort.Load() != 0 || r.failed.Load()
}

// admit is thread zero's half of starting descriptor g: copy it, check its
// words, and spin on each wait.
func (r *scheduleRun) admit(g int, c *scheduleCTA) {
	copy(c.d[:], r.descs[g*cudamega.DescWords:])
	d := &c.d
	stop := r.abort.Load() != 0 || r.failed.Load()
	tasks := int32(len(r.steps))
	op, task, waits := d[cudamega.DescOp], d[cudamega.DescTask], d[cudamega.DescWaits]
	signal, queue := d[cudamega.DescSignal], d[cudamega.DescQueue]
	nq := int32(len(r.queues) / 2)
	bad := task < 0 || task >= tasks || waits < 0 || waits > cudamega.MaxWaits || signal < -1 || signal >= tasks
	switch op {
	case cudamega.OpTile:
		bad = bad || d[cudamega.DescTiles] < 1 || d[cudamega.DescTile] < 0 || d[cudamega.DescTile] >= d[cudamega.DescTiles]
	case cudamega.OpClaim:
		bad = bad || queue < 0 || queue >= nq || r.queues[2*queue+1] < 0 || signal >= 0 && r.queues[2*queue+1] == 0
	default:
		bad = true
	}
	if bad {
		r.abort.CompareAndSwap(0, stepdesc.AbortBadLaunch)
		stop = true
	}
	for k := 0; !stop && k < int(waits); k++ {
		slot, target := d[cudamega.DescWait+2*k], uint32(d[cudamega.DescWait+2*k+1])
		if slot < 0 || slot >= tasks {
			r.abort.CompareAndSwap(0, stepdesc.AbortBadLaunch)
			stop = true
			break
		}
		for spins := uint64(0); ; {
			published := r.completed[slot].Load()
			if published > target {
				r.abort.CompareAndSwap(0, stepdesc.AbortBadCompletion)
				stop = true
				break
			}
			if published == target {
				break
			}
			if r.abort.Load() != 0 || r.failed.Load() {
				stop = true
				break
			}
			if spins++; spins > r.spin {
				r.abort.CompareAndSwap(0, stepdesc.AbortSpinExhausted)
				stop = true
				break
			}
			runtime.Gosched()
		}
	}
	if !stop {
		r.startOrder[3+g] = r.ticket.Add(1)
	}
	c.stop = stop
}

// tile performs this thread's elements of tile of tiles of task i: elements
// e with e/threads equal to tile modulo tiles.
func (r *scheduleRun) tile(i int, tile, tiles, tid uint32) {
	s := r.steps[i]
	out := r.layout[i]
	to := r.scratch[out.Offset : out.Offset+out.Elements]
	from := r.operands(i)
	values := make([]uint32, len(from))
	stride := uint64(tiles) * uint64(r.threads)
	for e := uint64(tile)*uint64(r.threads) + uint64(tid); e < uint64(len(to)); e += stride {
		for j := range from {
			values[j] = from[j][e]
		}
		switch {
		case s.Operation.Body != nil:
			to[e] = s.Operation.Body.Evaluate(values)
		case s.Operation.Kind == cudamega.Add:
			to[e] = values[0] + s.Operation.Scalar
		default:
			to[e] = values[0] * s.Operation.Scalar
		}
	}
}

// operands returns step i's data operands in Body order: the named Inputs,
// else the first dependency, else the program input.
func (r *scheduleRun) operands(i int) [][]uint32 {
	s := r.steps[i]
	ids := s.Task.Inputs
	if len(ids) == 0 {
		if len(s.Deps) == 0 {
			return [][]uint32{r.input}
		}
		ids = []string{r.steps[s.Deps[0]].Task.ID}
	}
	var out [][]uint32
	for _, id := range ids {
		for _, d := range s.Deps {
			if r.steps[d].Task.ID == id {
				l := r.layout[d]
				out = append(out, r.scratch[l.Offset:l.Offset+l.Elements])
				break
			}
		}
	}
	return out
}
