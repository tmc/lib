package cudamega

import (
	"encoding/binary"
	"fmt"
	"strings"
)

// A Placement deals a program's task tiles to the CTAs of its grid as one
// ordered descriptor list per CTA.
//
// [Waves] and [PerSM] are the two placements. Both produce a [Schedule], and
// one worker, [Program.ScheduleSource], walks either: which placement is
// faster for a program is a measurement, not something this package decides.
type Placement interface {
	Place(p *Program) (*Schedule, error)
}

// Waves is the program's own task-to-CTA mapping written as lists: CTA c's
// list holds, in program order, one tile of every task whose [Owner]
// contains c, and that tile is c's position in the owner range. It is the
// mapping [Program.Source] emits, so under the default [WavePolicy] every
// CTA performs a share of every task.
var Waves Placement = waves{}

type waves struct{}

// PerSM deals tiles round-robin over the grid's CTAs: the kth tile dealt,
// counted across every task in Order, goes to CTA k mod the CTA count. Each CTA's list is
// therefore in Order, and Order is refused unless it is a topological order
// of the program.
//
// Tasks named in Claim are not dealt. Each gets one [Queue] of Tiles tiles,
// and Claim[id] claimer descriptors are dealt in its place; at run time
// claimers drain the queue with an atomic head, so the work a CTA does for
// such a task is decided by arrival, not by the host.
type PerSM struct {
	// Order lists every task ID once. Empty means program order.
	Order []string
	// Tiles is how many tiles each task is cut into. Zero means the grid's
	// CTA count.
	Tiles int
	// Claim maps a task ID to its number of claimer descriptors, at least
	// one each.
	Claim map[string]int
}

// A Schedule is the per-CTA descriptor lists a schedule worker walks, and the
// claimer queues its claim descriptors drain.
//
// Everything the worker needs to order a task is in the descriptor words; a
// Schedule has no side tables. [Schedule.Bytes] is its upload image and
// [ParseSchedule] its inverse.
type Schedule struct {
	Lists  [][]Desc // one per CTA, in execution order
	Queues []Queue  // claimer queues, in the order Claim descriptors name them
}

// A Queue is a claimer queue: task Task's tiles 0 through Tiles-1, claimed in
// order by whichever claimer gets there first. The host may rewrite Tiles
// before each launch without re-placing; that is what makes it the place
// for runtime-sized work. Zero tiles is no work, which [Schedule.Verify]
// refuses for a task that other tasks consume.
type Queue struct {
	Task  int32
	Tiles int32
}

// DescWords is the size of a descriptor in 32-bit words.
const DescWords = 32

// A Desc is one task descriptor, the layout the device reads. Its words are
// indexed by the Desc constants; word 31 is reserved and zero.
type Desc [DescWords]int32

// Word indices of a [Desc].
const (
	DescOp     = 0 // OpTile or OpClaim
	DescTask   = 1 // program step index
	DescTile   = 2 // tile index, or -1 for a claim
	DescTiles  = 3 // the task's tile count, or -1 for a claim (the queue's count)
	DescSignal = 4 // completion counter this descriptor increments, or -1
	DescQueue  = 5 // claimer queue index, or -1 for a tile
	DescWaits  = 6 // number of waits, at most MaxWaits
	// DescWait is the first wait. Wait k is the counter in word DescWait+2k
	// and the target that counter must reach in word DescWait+2k+1.
	DescWait = 7
)

// MaxWaits is the most dependencies a descriptor can wait on.
const MaxWaits = (DescWords - 1 - DescWait) / 2

// Descriptor opcodes, the values of word [DescOp].
const (
	OpTile  = 1 // perform tile DescTile of DescTiles
	OpClaim = 2 // claim and perform tiles from queue DescQueue until it is empty
)

// ScheduleMagic is the first word of a schedule image.
const ScheduleMagic = 0x3147454d // "MEG1"

// ScheduleHeader is the number of fixed words before the list offsets of a
// schedule image.
const ScheduleHeader = 4

// Bytes returns the schedule's image as little-endian int32 words:
//
//	ScheduleMagic, lists, queues, descriptors
//	lists+1 list offsets, in descriptors; list c is [off[c], off[c+1])
//	queues pairs of (task, tiles)
//	descriptors of DescWords words each, list by list
//
// It is the buffer the schedule worker reads and the bytes cudamegacpu
// executes, and two schedules are the same schedule exactly when their bytes
// are equal.
func (s *Schedule) Bytes() []byte {
	total := 0
	for _, l := range s.Lists {
		total += len(l)
	}
	w := make([]int32, 0, ScheduleHeader+len(s.Lists)+1+2*len(s.Queues)+total*DescWords)
	w = append(w, ScheduleMagic, int32(len(s.Lists)), int32(len(s.Queues)), int32(total), 0)
	at := 0
	for _, l := range s.Lists {
		at += len(l)
		w = append(w, int32(at))
	}
	for _, q := range s.Queues {
		w = append(w, q.Task, q.Tiles)
	}
	for _, l := range s.Lists {
		for _, d := range l {
			w = append(w, d[:]...)
		}
	}
	b := make([]byte, 4*len(w))
	for i, v := range w {
		binary.LittleEndian.PutUint32(b[4*i:], uint32(v))
	}
	return b
}

// ParseSchedule decodes an image [Schedule.Bytes] produced. It checks the
// framing only; [Schedule.Verify] checks the contents.
func ParseSchedule(b []byte) (*Schedule, error) {
	if len(b)%4 != 0 || len(b) < 4*(ScheduleHeader+1) {
		return nil, fmt.Errorf("schedule image of %d bytes is not a whole header of words", len(b))
	}
	w := make([]int32, len(b)/4)
	for i := range w {
		w[i] = int32(binary.LittleEndian.Uint32(b[4*i:]))
	}
	if w[0] != ScheduleMagic {
		return nil, fmt.Errorf("schedule image begins with %#x, not %#x", uint32(w[0]), uint32(ScheduleMagic))
	}
	lists, queues, total := int64(w[1]), int64(w[2]), int64(w[3])
	if lists < 1 || queues < 0 || total < 0 {
		return nil, fmt.Errorf("schedule image has %d lists, %d queues, %d descriptors", lists, queues, total)
	}
	if want := ScheduleHeader + lists + 1 + 2*queues + total*DescWords; want != int64(len(w)) {
		return nil, fmt.Errorf("schedule image has %d words, its header implies %d", len(w), want)
	}
	off := w[ScheduleHeader : ScheduleHeader+lists+1]
	if off[0] != 0 || int64(off[lists]) != total {
		return nil, fmt.Errorf("schedule list offsets span [%d,%d), not [0,%d)", off[0], off[lists], total)
	}
	s := &Schedule{Lists: make([][]Desc, lists)}
	qw := w[ScheduleHeader+lists+1:]
	for i := range queues {
		s.Queues = append(s.Queues, Queue{Task: qw[2*i], Tiles: qw[2*i+1]})
	}
	dw := qw[2*queues:]
	for c := range s.Lists {
		if off[c+1] < off[c] {
			return nil, fmt.Errorf("schedule list %d ends before it begins", c)
		}
		s.Lists[c] = make([]Desc, off[c+1]-off[c])
		for j := range s.Lists[c] {
			copy(s.Lists[c][j][:], dw[(int(off[c])+j)*DescWords:])
		}
	}
	return s, nil
}

// Verify reports whether s is a schedule of p that every co-resident CTA can
// finish. The admission contract is the one [Program.ScheduleSource]'s
// worker enforces at entry: one list per CTA of p's grid, every list's CTA
// resident for the whole launch, each list walked in order, and each wait a
// blocking spin.
//
// It refuses:
//   - a list count other than p's CTA count;
//   - a malformed descriptor: unknown opcode or task, a tile outside its
//     count, a nonzero reserved word;
//   - a tile placed twice or dropped, a task placed nowhere, a task mixing
//     tiles and claims, a queue no claimer drains, two queues for one task,
//     a queue of no tiles for a task other tasks consume;
//   - a descriptor of a waited-on task that signals nothing, and a signal
//     no descriptor waits on;
//   - waits that are not exactly the task's program dependencies;
//   - a wait target other than the number of descriptors that signal its
//     counter: above it the wait never ends, below it the consumer can read
//     a tile that is not yet written;
//   - a circular wait, found by running the lists to a fixed point.
//
// Verify is a host-side argument about the bytes. It has not been checked
// against a running GPU: the schedule worker has been compiled but never
// launched, and cudamegacpu, which executes the same bytes, shares this
// package's statement of the program.
func (s *Schedule) Verify(p *Program) error {
	if s == nil || p == nil {
		return fmt.Errorf("nil schedule or program")
	}
	if err := p.schedulable(); err != nil {
		return err
	}
	steps := p.steps
	if len(s.Lists) != int(p.grid.CTAs) {
		return fmt.Errorf("schedule has %d lists, program admits %d co-resident CTAs", len(s.Lists), p.grid.CTAs)
	}
	consumed := p.consumed()
	queued := map[int32]bool{}
	for q, e := range s.Queues {
		if e.Task < 0 || int(e.Task) >= len(steps) || e.Tiles < 0 {
			return fmt.Errorf("queue %d names task %d with %d tiles", q, e.Task, e.Tiles)
		}
		if queued[e.Task] {
			return fmt.Errorf("queue %d is a second queue for task %q", q, steps[e.Task].Task.ID)
		}
		queued[e.Task] = true
		if e.Tiles == 0 && consumed[e.Task] {
			return fmt.Errorf("queue %d holds no tiles of task %q, which other tasks consume", q, steps[e.Task].Task.ID)
		}
	}
	var (
		kind     = make([]int32, len(steps))
		tiles    = make([]int32, len(steps))
		descs    = make([]int, len(steps))
		signals  = make([]int, len(steps))
		waitedOn = make([]bool, len(steps))
		placed   = map[[2]int32]bool{}
		drained  = make([]bool, len(s.Queues))
	)
	for c, list := range s.Lists {
		for j, d := range list {
			at := fmt.Sprintf("cta %d descriptor %d", c, j)
			task := d[DescTask]
			if task < 0 || int(task) >= len(steps) {
				return fmt.Errorf("%s: task %d is not a program step", at, task)
			}
			id := steps[task].Task.ID
			at = fmt.Sprintf("%s (task %q)", at, id)
			if d[DescWords-1] != 0 {
				return fmt.Errorf("%s: reserved word is %d", at, d[DescWords-1])
			}
			op := d[DescOp]
			if op != OpTile && op != OpClaim {
				return fmt.Errorf("%s: opcode %d", at, op)
			}
			if kind[task] != 0 && kind[task] != op {
				return fmt.Errorf("%s: task mixes tile and claim descriptors", at)
			}
			kind[task] = op
			descs[task]++
			switch op {
			case OpTile:
				n, t := d[DescTiles], d[DescTile]
				if n < 1 || t < 0 || t >= n || d[DescQueue] != -1 {
					return fmt.Errorf("%s: tile %d of %d with queue %d", at, t, n, d[DescQueue])
				}
				if tiles[task] != 0 && tiles[task] != n {
					return fmt.Errorf("%s: tile count %d, another descriptor says %d", at, n, tiles[task])
				}
				tiles[task] = n
				if placed[[2]int32{task, t}] {
					return fmt.Errorf("%s: tile %d placed twice", at, t)
				}
				placed[[2]int32{task, t}] = true
			case OpClaim:
				q := d[DescQueue]
				if d[DescTile] != -1 || d[DescTiles] != -1 || q < 0 || int(q) >= len(s.Queues) || s.Queues[q].Task != task {
					return fmt.Errorf("%s: claim of queue %d with tile words %d, %d", at, q, d[DescTile], d[DescTiles])
				}
				drained[q] = true
			}
			switch sig := d[DescSignal]; {
			case sig == task:
				signals[task]++
			case sig != -1:
				return fmt.Errorf("%s: signals counter %d, not its own task's", at, sig)
			}
			n := d[DescWaits]
			if n < 0 || n > MaxWaits {
				return fmt.Errorf("%s: %d waits", at, n)
			}
			for k := DescWait + 2*int(n); k < DescWords-1; k++ {
				if d[k] != 0 {
					return fmt.Errorf("%s: unused wait word %d is %d", at, k, d[k])
				}
			}
			deps := steps[task].Deps
			if int(n) != len(deps) {
				return fmt.Errorf("%s: %d waits for %d dependencies", at, n, len(deps))
			}
			seen := map[int32]bool{}
			for k := range int(n) {
				slot := d[DescWait+2*k]
				if seen[slot] {
					return fmt.Errorf("%s: waits on counter %d twice", at, slot)
				}
				seen[slot] = true
				ok := false
				for _, dep := range deps {
					ok = ok || int32(dep) == slot
				}
				if !ok {
					return fmt.Errorf("%s: waits on counter %d, which is not a dependency", at, slot)
				}
				waitedOn[slot] = true
			}
		}
	}
	for i, st := range steps {
		id := st.Task.ID
		switch kind[i] {
		case 0:
			return fmt.Errorf("task %q is placed nowhere", id)
		case OpTile:
			for t := range tiles[i] {
				if !placed[[2]int32{int32(i), t}] {
					return fmt.Errorf("task %q tile %d of %d is dropped", id, t, tiles[i])
				}
			}
		}
		if waitedOn[i] && signals[i] != descs[i] {
			return fmt.Errorf("task %q: %d of its %d descriptors signal, and its consumers wait for all of them", id, signals[i], descs[i])
		}
		if !waitedOn[i] && signals[i] > 0 {
			return fmt.Errorf("task %q signals counter %d, which no descriptor waits on", id, i)
		}
	}
	for q, ok := range drained {
		if !ok {
			return fmt.Errorf("queue %d (task %q) is drained by no claimer", q, steps[s.Queues[q].Task].Task.ID)
		}
	}
	for c, list := range s.Lists {
		for j, d := range list {
			for k := range int(d[DescWaits]) {
				slot, target := d[DescWait+2*k], d[DescWait+2*k+1]
				at := fmt.Sprintf("cta %d descriptor %d (task %q) waits for counter %d at %d", c, j, steps[d[DescTask]].Task.ID, slot, target)
				switch n := int32(signals[slot]); {
				case target > n:
					return fmt.Errorf("%s, above its %d producers: the wait never ends", at, n)
				case target < n:
					return fmt.Errorf("%s, below its %d producers: the consumer can read an unwritten tile", at, n)
				}
			}
		}
	}
	return s.deadlock(steps)
}

// deadlock runs every list to a fixed point. Counters only grow and every
// wait is a threshold, so a descriptor that can run never stops being able
// to: if any interleaving of co-resident CTAs finishes, this one does.
func (s *Schedule) deadlock(steps []Step) error {
	head := make([]int, len(s.Lists))
	count := make([]int32, len(steps))
	ready := func(d *Desc) bool {
		for k := range int(d[DescWaits]) {
			if count[d[DescWait+2*k]] < d[DescWait+2*k+1] {
				return false
			}
		}
		return true
	}
	for progress := true; progress; {
		progress = false
		for c, list := range s.Lists {
			for head[c] < len(list) && ready(&list[head[c]]) {
				if sig := list[head[c]][DescSignal]; sig >= 0 {
					count[sig]++
				}
				head[c]++
				progress = true
			}
		}
	}
	var blocked []string
	for c, list := range s.Lists {
		if head[c] == len(list) {
			continue
		}
		d := &list[head[c]]
		for k := range int(d[DescWaits]) {
			slot, target := d[DescWait+2*k], d[DescWait+2*k+1]
			if count[slot] < target {
				blocked = append(blocked, fmt.Sprintf("cta %d descriptor %d (task %q) waits for counter %d at %d of %d",
					c, head[c], steps[d[DescTask]].Task.ID, slot, count[slot], target))
				break
			}
		}
	}
	if blocked != nil {
		return fmt.Errorf("circular wait under co-residency: %s", strings.Join(blocked, "; "))
	}
	return nil
}

// Place returns p's owner ranges as lists. See [Waves].
func (waves) Place(p *Program) (*Schedule, error) {
	if err := p.schedulable(); err != nil {
		return nil, err
	}
	ctas := int(p.grid.CTAs)
	producers := make([]int32, len(p.steps))
	for i, st := range p.steps {
		producers[i] = int32(st.Owner.Count())
	}
	consumed := p.consumed()
	s := &Schedule{Lists: make([][]Desc, ctas)}
	for c := range s.Lists {
		for i, st := range p.steps {
			if !st.Owner.Contains(uint32(c)) {
				continue
			}
			d, err := p.desc(i, OpTile, int32(uint32(c)-st.Owner.Lo), producers[i], -1, producers, consumed)
			if err != nil {
				return nil, err
			}
			s.Lists[c] = append(s.Lists[c], d)
		}
	}
	return s, nil
}

// Place deals p's tiles over the lists of its grid's CTAs. See [PerSM].
func (o PerSM) Place(p *Program) (*Schedule, error) {
	if err := p.schedulable(); err != nil {
		return nil, err
	}
	ctas := int(p.grid.CTAs)
	tiles := o.Tiles
	if tiles == 0 {
		tiles = ctas
	}
	if tiles < 1 || tiles > 1<<20 {
		return nil, fmt.Errorf("cannot cut tasks into %d tiles", tiles)
	}
	index := make(map[string]int, len(p.steps))
	for i, st := range p.steps {
		index[st.Task.ID] = i
	}
	order := make([]int, 0, len(p.steps))
	if len(o.Order) == 0 {
		for i := range p.steps {
			order = append(order, i)
		}
	}
	at := make(map[int]int, len(p.steps))
	for _, id := range o.Order {
		i, ok := index[id]
		if !ok {
			return nil, fmt.Errorf("order names unknown task %q", id)
		}
		if _, dup := at[i]; dup {
			return nil, fmt.Errorf("order names task %q twice", id)
		}
		at[i] = len(order)
		order = append(order, i)
	}
	if len(order) != len(p.steps) {
		return nil, fmt.Errorf("order names %d of %d tasks", len(order), len(p.steps))
	}
	for k, i := range order {
		for _, d := range p.steps[i].Deps {
			if len(o.Order) != 0 && at[d] > k {
				return nil, fmt.Errorf("order places task %q before its dependency %q", p.steps[i].Task.ID, p.steps[d].Task.ID)
			}
		}
	}
	producers := make([]int32, len(p.steps))
	for i := range producers {
		producers[i] = int32(tiles)
	}
	for id, n := range o.Claim {
		i, ok := index[id]
		if !ok {
			return nil, fmt.Errorf("claim names unknown task %q", id)
		}
		if n < 1 || n > 1<<16 {
			return nil, fmt.Errorf("task %q has %d claimers", id, n)
		}
		producers[i] = int32(n)
	}
	consumed := p.consumed()
	s := &Schedule{Lists: make([][]Desc, ctas)}
	k := 0
	deal := func(d Desc) {
		s.Lists[k%ctas] = append(s.Lists[k%ctas], d)
		k++
	}
	for _, i := range order {
		if n := o.Claim[p.steps[i].Task.ID]; n > 0 {
			q := int32(len(s.Queues))
			s.Queues = append(s.Queues, Queue{Task: int32(i), Tiles: int32(tiles)})
			for range n {
				d, err := p.desc(i, OpClaim, -1, -1, q, producers, consumed)
				if err != nil {
					return nil, err
				}
				deal(d)
			}
			continue
		}
		for t := range tiles {
			d, err := p.desc(i, OpTile, int32(t), int32(tiles), -1, producers, consumed)
			if err != nil {
				return nil, err
			}
			deal(d)
		}
	}
	return s, nil
}

// desc returns step i's descriptor. Each dependency is waited on at the
// number of descriptors placed for it, producers[dep], and the step signals
// its own counter only if some step depends on it.
func (p *Program) desc(i int, op, tile, tiles, queue int32, producers []int32, consumed []bool) (Desc, error) {
	st := p.steps[i]
	if len(st.Deps) > MaxWaits {
		return Desc{}, fmt.Errorf("task %q has %d dependencies, a descriptor waits on at most %d", st.Task.ID, len(st.Deps), MaxWaits)
	}
	var d Desc
	d[DescOp], d[DescTask], d[DescTile], d[DescTiles], d[DescQueue] = op, int32(i), tile, tiles, queue
	d[DescSignal] = -1
	if consumed[i] {
		d[DescSignal] = int32(i)
	}
	d[DescWaits] = int32(len(st.Deps))
	for k, dep := range st.Deps {
		d[DescWait+2*k], d[DescWait+2*k+1] = int32(dep), producers[dep]
	}
	return d, nil
}

// consumed reports, for each step, whether some step depends on it.
func (p *Program) consumed() []bool {
	c := make([]bool, len(p.steps))
	for _, st := range p.steps {
		for _, d := range st.Deps {
			c[d] = true
		}
	}
	return c
}

// schedulable refuses a program the schedule worker cannot run: one whose
// tasks are not scalar elementwise operations.
func (p *Program) schedulable() error {
	if p == nil {
		return fmt.Errorf("nil program")
	}
	for _, st := range p.steps {
		op := st.Operation
		if op.moe != nil || op.typedMoE != nil || op.Body == nil && op.Kind != Add && op.Kind != Multiply {
			return fmt.Errorf("task %q: schedules carry scalar operations only", st.Task.ID)
		}
	}
	return nil
}
