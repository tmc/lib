package equiv

import "fmt"

// A Runner is a Kernel that can also execute one thread on concrete
// values. Check uses it to replay counterexamples: a Refuted verdict
// needs both the solver's model and a concrete replay that shows the
// violation.
type Runner interface {
	Run(th *ConcreteThread, load func(addr uint64, n int) uint64, maxSteps int) ([]Event, error)
}

// A ConcreteThread is a Thread with concrete values.
type ConcreteThread struct {
	CTAID, NCTAID, TID, NTID uint32
	Params                   []uint64
}

// An Event is one memory access of a concrete run.
type Event struct {
	Store bool
	Addr  uint64
	Bytes int // total bytes
	Lanes int
	Value []uint64 // per lane
	Site  string
}

const maxReplaySteps = 1 << 26

// world is a concrete instance of the contract: the element count, each
// side's buffer addresses and grid, and the contents of the In buffers.
type world struct {
	n    uint64
	ptr  [2]map[int]uint64
	grid [2]uint32
	mem  map[int]map[uint64]byte // In arg → offset → byte
}

// worldTerms lists the terms a replay needs from a model, in the order
// world reads them.
func (ck *checker) worldTerms() []*Term {
	ts := []*Term{ck.n}
	for _, sd := range ck.sides {
		ts = append(ts, sd.grid)
		for _, i := range ck.bufArgs() {
			ts = append(ts, sd.ptr[i])
		}
	}
	return ts
}

func (ck *checker) bufArgs() []int {
	var idx []int
	for i, a := range ck.c.Args {
		if a.Role != Count {
			idx = append(idx, i)
		}
	}
	return idx
}

func (ck *checker) world(vals []uint64) *world {
	w := &world{n: vals[0], mem: make(map[int]map[uint64]byte)}
	k := 1
	for s := range ck.sides {
		w.grid[s] = uint32(vals[k])
		k++
		w.ptr[s] = make(map[int]uint64)
		for _, i := range ck.bufArgs() {
			w.ptr[s][i] = vals[k]
			k++
		}
	}
	return w
}

// locate returns the buffer of side s holding the n bytes at addr.
func (ck *checker) locate(w *world, s int, addr uint64, n int) (arg int, off uint64, ok bool) {
	for _, i := range ck.bufArgs() {
		p := w.ptr[s][i]
		size := w.n * uint64(ck.c.Args[i].ElemBytes)
		if addr >= p && addr-p <= size && addr-p+uint64(n) <= size {
			return i, addr - p, true
		}
	}
	return 0, 0, false
}

// setMem records n little-endian bytes of v at addr of side s.
func (ck *checker) setMem(w *world, s int, addr uint64, n int, v uint64) {
	i, off, ok := ck.locate(w, s, addr, n)
	if !ok || ck.c.Args[i].Role != In {
		return
	}
	m := w.mem[i]
	if m == nil {
		m = make(map[uint64]byte)
		w.mem[i] = m
	}
	for j := 0; j < n; j++ {
		m[off+uint64(j)] = byte(v >> (8 * j))
	}
}

func (ck *checker) loader(w *world, s int) func(addr uint64, n int) uint64 {
	return func(addr uint64, n int) uint64 {
		var v uint64
		for j := n - 1; j >= 0; j-- {
			a := addr + uint64(j)
			var byt byte
			if i, off, ok := ck.locate(w, s, a, 1); ok {
				byt = w.mem[i][off]
			}
			v = v<<8 | uint64(byt)
		}
		return v
	}
}

func (ck *checker) concrete(w *world, s int, ctaid, tid uint32) *ConcreteThread {
	sd := ck.sides[s]
	th := &ConcreteThread{CTAID: ctaid, NCTAID: w.grid[s], TID: tid, NTID: uint32(sd.l.Block)}
	for _, p := range sd.l.Params {
		switch {
		case p < 0:
			th.Params = append(th.Params, 0)
		case ck.c.Args[p].Role == Count:
			th.Params = append(th.Params, w.n)
		default:
			th.Params = append(th.Params, w.ptr[s][p])
		}
	}
	return th
}

func sideIndex(name string) int {
	if name == "cand" {
		return 1
	}
	return 0
}

// replayAccess runs thread (ctaid, tid) of side s and reports the first
// access outside its role's buffers or not naturally aligned.
func (ck *checker) replayAccess(w *world, s int, ctaid, tid uint32) (string, error) {
	sd := ck.sides[s]
	r, ok := sd.k.(Runner)
	if !ok {
		return "", fmt.Errorf("%s cannot run concretely", sd.k.Name())
	}
	evs, err := r.Run(ck.concrete(w, s, ctaid, tid), ck.loader(w, s), maxReplaySteps)
	for _, e := range evs {
		role := In
		kind := "load"
		if e.Store {
			role, kind = Out, "store"
		}
		i, off, ok := ck.locate(w, s, e.Addr, e.Bytes)
		switch {
		case !ok || ck.c.Args[i].Role != role:
			return fmt.Sprintf("replay: %s %s at address %#x is outside every %s buffer", kind, e.Site, e.Addr, roleName(role)), nil
		case e.Addr%uint64(e.Bytes) != 0 || off%uint64(ck.c.Args[i].ElemBytes) != 0:
			return fmt.Sprintf("replay: %s %s at %s+%d is misaligned for %d bytes", kind, e.Site, ck.c.Args[i].Name, off, e.Bytes), nil
		}
	}
	if err != nil {
		return "", err
	}
	return "", nil
}

func roleName(r Role) string {
	if r == In {
		return "input"
	}
	return "output"
}

// storesTo runs a whole launch of side s, or just the given threads, and
// returns the value each written output element got.
func (ck *checker) storesTo(w *world, s int, threads [][2]uint32) (map[uint64]uint64, error) {
	sd := ck.sides[s]
	r, ok := sd.k.(Runner)
	if !ok {
		return nil, fmt.Errorf("%s cannot run concretely", sd.k.Name())
	}
	eb := uint64(ck.c.Args[ck.out].ElemBytes)
	out := make(map[uint64]uint64)
	for _, t := range threads {
		evs, err := r.Run(ck.concrete(w, s, t[0], t[1]), ck.loader(w, s), maxReplaySteps)
		if err != nil {
			return nil, err
		}
		for _, e := range evs {
			if !e.Store {
				continue
			}
			lb := uint64(e.Bytes / e.Lanes)
			for l, v := range e.Value {
				a := e.Addr + uint64(l)*lb
				i, off, ok := ck.locate(w, s, a, int(lb))
				if ok && i == ck.out && lb == eb {
					out[off/eb] = v
				}
			}
		}
	}
	return out, nil
}

func (ck *checker) allThreads(w *world, s int) ([][2]uint32, bool) {
	sd := ck.sides[s]
	total := uint64(w.grid[s]) * uint64(sd.l.Block)
	if total > 1<<20 {
		return nil, false
	}
	var ts [][2]uint32
	for c := uint32(0); c < w.grid[s]; c++ {
		for t := uint32(0); t < uint32(sd.l.Block); t++ {
			ts = append(ts, [2]uint32{c, t})
		}
	}
	return ts, true
}
