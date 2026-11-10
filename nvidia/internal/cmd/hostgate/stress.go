package main

import (
	"fmt"
	"io"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/tmc/lib/nvidia/internal/gotest"
)

// stressChecks returns the arms -stress runs for one go test check, each
// running the check's tests count times: the check as it is, with
// GOMAXPROCS=1, and with burn busy threads per CPU competing for the host.
// Timing assumptions that hold on an idle host and break under load, such
// as a fixed deadline or a window that must fit inside a retry schedule,
// then fail on demand instead of at random.
func stressChecks(c namedCheck, burn, count int) []namedCheck {
	arm := func(name string, fn func() checkResult) namedCheck {
		return namedCheck{name: c.name + "@" + name, fn: fn}
	}
	return []namedCheck{
		arm("base", func() checkResult { return c.test(count, nil) }),
		arm("gomaxprocs1", func() checkResult { return c.test(count, []string{"GOMAXPROCS=1"}) }),
		arm("contended", func() checkResult {
			n := burn * runtime.NumCPU()
			stop := burnCPU(n)
			defer stop()
			r := c.test(count, nil)
			r.Detail = fmt.Sprintf("%d busy threads; %s", n, r.Detail)
			return r
		}),
	}
}

// burnCPU starts n threads that spin until stop is called.
func burnCPU(n int) (stop func()) {
	prev := runtime.GOMAXPROCS(0)
	runtime.GOMAXPROCS(max(prev, n+1))
	var done atomic.Bool
	var wg sync.WaitGroup
	for range n {
		wg.Add(1)
		go func() {
			defer wg.Done()
			runtime.LockOSThread()
			for !done.Load() {
			}
		}()
	}
	return func() {
		done.Store(true)
		wg.Wait()
		runtime.GOMAXPROCS(prev)
	}
}

// A tally counts one test's outcomes in one arm.
type tally map[gotest.Status]int

// String reports the outcomes, such as "pass" or "fail 3, pass 47".
func (t tally) String() string {
	if len(t) == 0 {
		return "not run"
	}
	var parts []string
	for _, s := range []gotest.Status{gotest.Fail, gotest.Skip, gotest.Pass} {
		switch n := t[s]; {
		case n == 0:
		case len(t) == 1:
			parts = append(parts, string(s))
		default:
			parts = append(parts, fmt.Sprintf("%s %d", s, n))
		}
	}
	return strings.Join(parts, ", ")
}

// kinds returns the outcomes t saw, ignoring how often.
func (t tally) kinds() string {
	var k []string
	for _, s := range []gotest.Status{gotest.Fail, gotest.Skip, gotest.Pass} {
		if t[s] > 0 {
			k = append(k, string(s))
		}
	}
	return strings.Join(k, "+")
}

// A stressChange is a test whose outcomes differ across the arms of one
// check.
type stressChange struct {
	check, test string
	arms        map[string]tally
}

// stressChanges compares the arms of each stressed check, test by test. A
// test changes if the kinds of outcome it had differ between arms; one that
// fails some of its runs in every arm is flaky regardless of stress and is
// not listed.
func stressChanges(results []checkResult) []stressChange {
	type key struct{ check, test string }
	tallies := make(map[key]map[string]tally)
	var keys []key
	arms := make(map[string][]string)
	for _, r := range results {
		check, arm, ok := strings.Cut(r.Name, "@")
		if !ok || r.report == nil {
			continue
		}
		arms[check] = append(arms[check], arm)
		for _, t := range r.report.Tests {
			k := key{check, t.Package + "." + t.Name}
			if tallies[k] == nil {
				tallies[k] = make(map[string]tally)
				keys = append(keys, k)
			}
			if tallies[k][arm] == nil {
				tallies[k][arm] = make(tally)
			}
			tallies[k][arm][t.Status]++
		}
	}
	var changes []stressChange
	for _, k := range keys {
		var seen []string
		for _, arm := range arms[k.check] {
			if kinds := tallies[k][arm].kinds(); !slices.Contains(seen, kinds) {
				seen = append(seen, kinds)
			}
		}
		if len(seen) > 1 {
			changes = append(changes, stressChange{check: k.check, test: k.test, arms: tallies[k]})
		}
	}
	return changes
}

func printStress(w io.Writer, results []checkResult) {
	changes := stressChanges(results)
	fmt.Fprintf(w, "\nSTRESS: %d tests change result across arms\n", len(changes))
	for _, c := range changes {
		var parts []string
		for _, arm := range []string{"base", "gomaxprocs1", "contended"} {
			parts = append(parts, fmt.Sprintf("%s=%s", arm, c.arms[arm]))
		}
		fmt.Fprintf(w, "  %s %s: %s\n", c.check, c.test, strings.Join(parts, " "))
	}
}
