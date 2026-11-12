package cudasteprun

import (
	"bytes"
	"errors"
	"fmt"
)

// A Check declares the device memory [Plan.Repeatable] restores and compares.
//
// The check can only make the initial state identical for memory it is told
// about. A buffer the step reads or writes that appears in none of the three
// lists keeps whatever the previous run left in it, and a run that depends on
// such a buffer may differ, or agree, for that reason alone.
type Check struct {
	// Outputs are compared between runs: a run of the same launches from
	// the same initial state must leave the same bytes in each.
	Outputs []Buffer

	// Guards are buffers the step must not write, such as the memory next
	// to an output. Each is compared with its initial contents, so a guard
	// catches an overrun that writes the same bytes every run, which no
	// comparison between runs can.
	Guards []Buffer

	// State lists further buffers to restore before each run, such as
	// inputs the step overwrites and scratch memory. They are not compared.
	State []Buffer

	// Steps is how many times in a row the step is run. Zero means 1.
	Steps int

	// Trials is how many times each prefix is run. Zero means 2. More
	// trials make an intermittent difference likelier to show.
	Trials int

	// Exhaustive tests every prefix in turn in place of bisecting. It
	// costs a number of launches quadratic in the sequence length and does
	// not rely on a difference staying visible once introduced.
	Exhaustive bool
}

// Kinds of finding in a [Verdict].
const (
	KindDiffers = "output differs between runs"
	KindGuard   = "guard buffer modified"
)

// A Verdict is the result of [Plan.Repeatable].
type Verdict struct {
	// Repeatable is true if no trial of the whole sequence showed a
	// difference. That is an observation of Trials runs, not a proof.
	Repeatable bool

	// Kind is KindDiffers or KindGuard when Repeatable is false.
	Kind string

	// Index is the position in the whole sequence of the first launch
	// after which the finding appears; Step and Launch locate it as the
	// Launch'th launch of the Step'th run of the step, and Class is its
	// class.
	Index, Step, Launch int
	Class               string

	// Buffer is the first declared buffer showing the finding, outputs
	// before guards, and Offset and Length are the first run of differing
	// bytes in it.
	Buffer         string
	Offset, Length int

	// Trials is the number of runs per prefix, Prefixes the number of
	// prefixes tested, and Launches and Reads the device work the check
	// cost. Method names the search.
	Trials, Prefixes int
	Launches, Reads  int
	Method           string
}

func (v Verdict) String() string {
	cost := fmt.Sprintf("%s; %d prefixes, %d trials each, %d launches, %d buffer reads", v.Method, v.Prefixes, v.Trials, v.Launches, v.Reads)
	if v.Repeatable {
		return fmt.Sprintf("no difference in %d runs of the sequence (%s)", v.Trials, cost)
	}
	return fmt.Sprintf("%s: first after launch %d (step %d, launch %d, class %s): buffer %s, %d bytes at offset %d (%s)",
		v.Kind, v.Index, v.Step, v.Launch, v.Class, v.Buffer, v.Length, v.Offset, cost)
}

type finding struct {
	kind           string
	buffer         string
	offset, length int
}

type repeater struct {
	p        *Plan
	c        Check
	restore  []Buffer // outputs, guards, state
	initial  [][]byte // parallel to restore
	launches int
	reads    int
	prefixes int
}

// Repeatable runs the step sequence more than once from the same initial
// state and reports the first launch after which a declared output differs
// between runs or a guard buffer has changed.
//
// It saves the contents of every declared buffer first, writes them back
// before each run, and restores them before returning, so each run starts
// from the bytes the buffers held when Repeatable was called. Before
// trusting that, it runs the sequence once and requires the restored
// buffers to read back as saved. Runs launch
// directly and wait once, with no read between launches, so that a prefix
// has the timing of the real sequence.
//
// By default the first launch is found by bisection over prefixes of the
// sequence: a prefix of k launches is run Trials times, and the search keeps
// the shortest prefix that shows a finding next to a prefix one shorter that
// does not. For n launches that is at most Trials*n*(1+ceil(log2 n))
// launches, plus n for one run that checks the restore, and one read of
// every compared buffer per run; Verdict reports what it cost. Bisection assumes a difference stays visible once introduced. If a
// later launch can overwrite it, or the difference is intermittent, the
// launch reported is still one after which a finding appeared and before
// which none did in Trials runs, but an earlier one may exist: use
// Exhaustive, more Trials, or both.
//
// The comparison is of bytes. A step that is legitimately nondeterministic,
// for example one that sums floating-point values with atomics, fails it.
func (p *Plan) Repeatable(c Check) (Verdict, error) {
	if len(c.Outputs)+len(c.Guards) == 0 {
		return Verdict{}, errors.New("cudasteprun: repeatable: no outputs or guards to compare")
	}
	if c.Steps == 0 {
		c.Steps = 1
	}
	if c.Trials == 0 {
		c.Trials = 2
	}
	if c.Steps < 0 || c.Trials < 1 || len(c.Outputs) > 0 && c.Trials < 2 {
		return Verdict{}, fmt.Errorf("cudasteprun: repeatable: %d steps and %d trials", c.Steps, c.Trials)
	}
	r := &repeater{p: p, c: c}
	for _, list := range [][]Buffer{c.Outputs, c.Guards, c.State} {
		for _, b := range list {
			if err := checkBuffer(b); err != nil {
				return Verdict{}, fmt.Errorf("cudasteprun: repeatable: %w", err)
			}
			r.restore = append(r.restore, b)
		}
	}
	for _, b := range r.restore {
		buf := make([]byte, b.Bytes)
		if err := p.dev.Read(b, buf); err != nil {
			return Verdict{}, fmt.Errorf("cudasteprun: repeatable: save %s: %w", b.Name, err)
		}
		r.reads++
		r.initial = append(r.initial, buf)
	}
	v, err := r.search()
	if rerr := r.writeInitial(); err == nil && rerr != nil {
		err = rerr
	}
	if err != nil {
		return Verdict{}, fmt.Errorf("cudasteprun: repeatable: %w", err)
	}
	v.Trials, v.Prefixes, v.Launches, v.Reads = c.Trials, r.prefixes, r.launches, r.reads
	return v, nil
}

func (r *repeater) search() (Verdict, error) {
	n := r.c.Steps * len(r.p.step.Launches)

	// Check the restore itself before relying on it: run the sequence once
	// so the buffers no longer hold their saved bytes, then require that
	// writing the saved bytes back and reading returns them. Checked on
	// untouched buffers, a restore that did nothing would pass.
	if err := r.run(n); err != nil {
		return Verdict{}, err
	}
	if f, err := r.prefix(0); err != nil {
		return Verdict{}, err
	} else if f != nil {
		return Verdict{}, fmt.Errorf("restored state does not read back: buffer %s differs at offset %d", f.buffer, f.offset)
	}

	v := Verdict{Method: "bisection over prefixes"}
	var found *finding
	hi := n
	if r.c.Exhaustive {
		v.Method = "every prefix in turn"
		for k := 1; k <= n && found == nil; k++ {
			f, err := r.prefix(k)
			if err != nil {
				return Verdict{}, err
			}
			found, hi = f, k
		}
	} else {
		f, err := r.prefix(n)
		if err != nil {
			return Verdict{}, err
		}
		found = f
		for lo := 0; found != nil && hi-lo > 1; {
			mid := lo + (hi-lo)/2
			f, err := r.prefix(mid)
			if err != nil {
				return Verdict{}, err
			}
			if f != nil {
				found, hi = f, mid
			} else {
				lo = mid
			}
		}
	}
	if found == nil {
		v.Repeatable = true
		return v, nil
	}
	per := len(r.p.step.Launches)
	v.Kind, v.Buffer, v.Offset, v.Length = found.kind, found.buffer, found.offset, found.length
	v.Index = hi - 1
	v.Step, v.Launch = v.Index/per, v.Index%per
	v.Class = r.p.step.Launches[v.Launch].Class
	return v, nil
}

func (r *repeater) writeInitial() error {
	for i, b := range r.restore {
		if err := r.p.dev.Write(b, r.initial[i]); err != nil {
			return fmt.Errorf("restore %s: %w", b.Name, err)
		}
	}
	return nil
}

// run queues the first k launches of the sequence and waits for them.
func (r *repeater) run(k int) error {
	launches := r.p.step.Launches
	for i := range k {
		l := launches[i%len(launches)]
		if err := r.p.dev.Launch(l); err != nil {
			return fmt.Errorf("launch %d (%s): %w", i, l.Class, err)
		}
		r.launches++
	}
	if err := r.p.dev.Wait(); err != nil {
		return fmt.Errorf("wait: %w", err)
	}
	return nil
}

// prefix runs the first k launches of the sequence Trials times, each from the
// initial state, and returns the first finding, or nil.
func (r *repeater) prefix(k int) (*finding, error) {
	r.prefixes++
	dev := r.p.dev
	nout := len(r.c.Outputs)
	var first [][]byte
	for trial := range r.c.Trials {
		if err := r.writeInitial(); err != nil {
			return nil, err
		}
		if err := r.run(k); err != nil {
			return nil, err
		}
		got := make([][]byte, nout+len(r.c.Guards))
		for i, b := range r.restore[:len(got)] {
			got[i] = make([]byte, b.Bytes)
			if err := dev.Read(b, got[i]); err != nil {
				return nil, fmt.Errorf("read %s: %w", b.Name, err)
			}
			r.reads++
		}
		// Guards first: a changed guard is a finding on its own and
		// explains an output that differs because of it.
		for i := nout; i < len(got); i++ {
			if f := diff(KindGuard, r.restore[i].Name, r.initial[i], got[i]); f != nil {
				return f, nil
			}
		}
		if trial == 0 {
			first = got
			if k == 0 {
				for i := range nout {
					if f := diff(KindDiffers, r.restore[i].Name, r.initial[i], got[i]); f != nil {
						return f, nil
					}
				}
			}
			continue
		}
		for i := range nout {
			if f := diff(KindDiffers, r.restore[i].Name, first[i], got[i]); f != nil {
				return f, nil
			}
		}
	}
	return nil, nil
}

// diff returns the first run of bytes at which a and b differ, or nil.
func diff(kind, name string, a, b []byte) *finding {
	if bytes.Equal(a, b) {
		return nil
	}
	off := 0
	for a[off] == b[off] {
		off++
	}
	end := off
	for end < len(a) && a[end] != b[end] {
		end++
	}
	return &finding{kind: kind, buffer: name, offset: off, length: end - off}
}
