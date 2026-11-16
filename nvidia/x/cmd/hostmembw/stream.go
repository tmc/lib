package main

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"slices"
	"sync"
	"time"
)

// A Config describes a measurement.
type Config struct {
	Bytes   int64 // buffer size, a positive multiple of 16
	Threads int   // measuring threads
	Runs    int   // timed passes of each kernel
	Node    int   // NUMA node, or -1 for none
	CPUs    []int // CPUs of Node to set each thread's affinity to; nil sets none
}

// A Result is a measurement.
type Result struct {
	Method  string
	Node    int
	Threads int
	Bytes   int64
	Runs    int
	// Pinned reports whether each thread's CPU affinity was set to the
	// node's CPUs. Every thread is locked to its OS thread either way.
	Pinned bool
	// Affinity lists the CPUs the threads were pinned to, or says why
	// none were.
	Affinity string
	Read     Rates
	Copy     Rates
}

// Rates holds one kernel's rate per pass, in pass order, in GB/s, and
// their median, minimum and maximum.
type Rates struct {
	GBps             []float64
	Median, Min, Max float64
}

// method is the Result.Method text.
const method = "one buffer written by the measuring threads before timing; " +
	"read: each thread sums its contiguous share as uint64 words (4 accumulators), counted bytes = buffer, sum checked every pass; " +
	"copy: copy() of the buffer's first half to its second half, each thread a contiguous share, counted bytes = buffer (read + write, no write-allocate), second half checked after the passes; " +
	"rate = counted bytes / wall time from starting the threads to the last finishing, GB/s = 1e9 B/s; " +
	"memory binding is the caller's (numactl), not set here"

// Measure runs cfg's passes with sum as the read kernel and returns their
// rates. It returns an error if any read pass sums to other than the
// buffer's contents, or the copy leaves the second half wrong.
func Measure(cfg Config, sum func([]uint64) uint64) (Result, error) {
	if cfg.Bytes < 16 || cfg.Bytes%16 != 0 {
		return Result{}, fmt.Errorf("bytes %d not a positive multiple of 16", cfg.Bytes)
	}
	if cfg.Threads < 1 {
		return Result{}, fmt.Errorf("threads %d < 1", cfg.Threads)
	}
	if cfg.Runs < 1 {
		return Result{}, fmt.Errorf("runs %d < 1", cfg.Runs)
	}
	if cfg.CPUs != nil && len(cfg.CPUs) == 0 {
		return Result{}, fmt.Errorf("node %d has no CPUs", cfg.Node)
	}

	res := Result{Method: method, Node: cfg.Node, Threads: cfg.Threads, Bytes: cfg.Bytes, Runs: cfg.Runs, Affinity: "not set: no -node"}
	p, err := startPool(cfg.Threads, cfg.CPUs)
	if err != nil {
		return Result{}, err
	}
	defer p.stop()
	if cfg.CPUs != nil {
		if p.pinErr != nil {
			res.Affinity = "not set: " + p.pinErr.Error()
		} else {
			res.Pinned = true
			res.Affinity = "cpus " + formatCPUList(cfg.CPUs)
		}
	}

	n := int(cfg.Bytes / 8)
	buf := make([]uint64, n)
	p.run(func(k int) {
		lo, hi := share(n, cfg.Threads, k)
		for i := lo; i < hi; i++ {
			buf[i] = uint64(i)
		}
	})

	partial := make([]uint64, cfg.Threads)
	want := triangle(uint64(n))
	for r := range cfg.Runs {
		d := p.run(func(k int) {
			lo, hi := share(n, cfg.Threads, k)
			partial[k] = sum(buf[lo:hi])
		})
		var got uint64
		for _, s := range partial {
			got += s
		}
		if got != want {
			return Result{}, fmt.Errorf("read pass %d summed %d words to %#x, want %#x", r, n, got, want)
		}
		res.Read.GBps = append(res.Read.GBps, gbps(cfg.Bytes, d))
	}

	h := n / 2
	src, dst := buf[:h], buf[h:2*h]
	for range cfg.Runs {
		d := p.run(func(k int) {
			lo, hi := share(h, cfg.Threads, k)
			copy(dst[lo:hi], src[lo:hi])
		})
		res.Copy.GBps = append(res.Copy.GBps, gbps(cfg.Bytes, d))
	}
	if got, want := sum(dst), triangle(uint64(h)); got != want {
		return Result{}, fmt.Errorf("copied half sums to %#x, want %#x", got, want)
	}

	for _, r := range []*Rates{&res.Read, &res.Copy} {
		if r.Median, r.Min, r.Max, err = summarize(r.GBps); err != nil {
			return Result{}, err
		}
	}
	return res, nil
}

// sumWords returns the sum of s, modulo 2^64.
func sumWords(s []uint64) uint64 {
	var a, b, c, d uint64
	for len(s) >= 4 {
		a += s[0]
		b += s[1]
		c += s[2]
		d += s[3]
		s = s[4:]
	}
	for _, v := range s {
		a += v
	}
	return a + b + c + d
}

// triangle returns 0+1+...+(n-1), modulo 2^64.
func triangle(n uint64) uint64 {
	if n%2 == 0 {
		return n / 2 * (n - 1)
	}
	return n * ((n - 1) / 2)
}

// share returns the bounds of thread k's share of n words split t ways.
func share(n, t, k int) (lo, hi int) {
	return n * k / t, n * (k + 1) / t
}

func gbps(bytes int64, d time.Duration) float64 {
	return float64(bytes) / float64(d.Nanoseconds())
}

// summarize returns the median, minimum and maximum of rates. The median
// of an even count is the mean of the middle two. It returns an error if
// rates is empty or holds a rate that is not positive and finite.
func summarize(rates []float64) (median, min, max float64, err error) {
	if len(rates) == 0 {
		return 0, 0, 0, errors.New("no rates")
	}
	for i, r := range rates {
		if !(r > 0) || math.IsInf(r, 0) {
			return 0, 0, 0, fmt.Errorf("rate %d is %v, not positive and finite", i, r)
		}
	}
	s := slices.Clone(rates)
	slices.Sort(s)
	n := len(s)
	median = s[n/2]
	if n%2 == 0 {
		median = (s[n/2-1] + s[n/2]) / 2
	}
	return median, s[0], s[n-1], nil
}

// A pool is a set of goroutines, each locked to its own OS thread.
type pool struct {
	jobs   []chan func(int)
	wg     sync.WaitGroup
	pinErr error // why affinity was not set, if it was asked for and is unsupported
}

// startPool starts t threads. With cpus non-nil it sets each thread's
// affinity to cpus; if the system cannot, p.pinErr says why and the
// threads run unpinned. Any other failure to set it is an error.
func startPool(t int, cpus []int) (*pool, error) {
	p := &pool{jobs: make([]chan func(int), t)}
	errc := make(chan error, t)
	for k := range t {
		p.jobs[k] = make(chan func(int))
		go func() {
			runtime.LockOSThread()
			var err error
			if cpus != nil {
				err = setAffinity(cpus)
			}
			errc <- err
			for f := range p.jobs[k] {
				f(k)
				p.wg.Done()
			}
		}()
	}
	var errs []error
	for range t {
		if err := <-errc; err != nil {
			errs = append(errs, err)
		}
	}
	if len(errs) > 0 {
		if errors.Is(errs[0], errAffinityUnsupported) {
			p.pinErr = errs[0]
		} else {
			p.stop()
			return nil, errors.Join(errs...)
		}
	}
	return p, nil
}

// run runs f(k) on every thread k and returns the time from starting the
// first to the last finishing.
func (p *pool) run(f func(int)) time.Duration {
	p.wg.Add(len(p.jobs))
	t0 := time.Now()
	for _, c := range p.jobs {
		c <- f
	}
	p.wg.Wait()
	return time.Since(t0)
}

func (p *pool) stop() {
	for _, c := range p.jobs {
		close(c)
	}
}
