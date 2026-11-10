package main

import (
	"fmt"
	"io"
	"os/exec"
	"runtime"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/internal/gotest"
)

// stressChecks returns the arms -stress runs for one go test check, each
// running the check's tests count times: the check as it is, with
// GOMAXPROCS=1, with burn busy processes per CPU competing for the host,
// and with parallel instances of the check running at once alongside those
// processes. Timing assumptions that hold on an idle host and break under
// load, such as a fixed deadline or a window that must fit inside a retry
// schedule, then fail on demand instead of at random. The parallel arm is
// the one that reproduces failures seen only inside a full go test ./...,
// where other test binaries compete for the host.
func stressChecks(c namedCheck, burn, count, parallel int) []namedCheck {
	arm := func(name string, fn func() checkResult) namedCheck {
		return namedCheck{name: c.name + "@" + name, fn: fn}
	}
	burned := func(par int) func() checkResult {
		return func() checkResult {
			n := burn * runtime.NumCPU()
			stop, err := burnCPU(n)
			if err != nil {
				return checkResult{Status: "FAIL", Failed: 1, Detail: err.Error()}
			}
			defer stop()
			r := c.test(count, par, nil)
			r.Detail = fmt.Sprintf("%d busy processes, %d instances; %s", n, par, r.Detail)
			return r
		}
	}
	return []namedCheck{
		arm("base", func() checkResult { return c.test(count, 1, nil) }),
		arm("gomaxprocs1", func() checkResult { return c.test(count, 1, []string{"GOMAXPROCS=1"}) }),
		arm("contended", burned(1)),
		arm("parallel", burned(parallel)),
	}
}

// selectArms returns the arms named in the comma-separated list only, or
// every arm if only is empty.
func selectArms(arms []namedCheck, only string) []namedCheck {
	if only == "" {
		return arms
	}
	var out []namedCheck
	for _, a := range arms {
		if _, arm, _ := strings.Cut(a.name, "@"); slices.Contains(strings.Split(only, ","), arm) {
			out = append(out, a)
		}
	}
	return out
}

// burnCPU starts n processes that each keep one CPU busy until stop is
// called. They are yes(1) writing to the null device, not threads spinning
// in hostgate: on macOS at load average about 90, 16 yes processes beside 4
// instances of rankgroup's TestFanoutPlantedTrayDelay on the code before
// 663bd5d1c failed 4 of 36 runs, interleaved with 16 Go spinning processes
// that failed 0 of 36; an earlier unpaired round gave 17 of 24 against 1 of
// 24 for spinning threads in one process.
func burnCPU(n int) (stop func(), err error) {
	yes, err := exec.LookPath("yes")
	if err != nil {
		return nil, fmt.Errorf("burn cpu: %w", err)
	}
	var procs []*exec.Cmd
	stop = func() {
		for _, p := range procs {
			p.Process.Kill()
			p.Wait()
		}
	}
	for range n {
		cmd := exec.Command(yes)
		if err := cmd.Start(); err != nil {
			stop()
			return nil, fmt.Errorf("burn cpu: %w", err)
		}
		procs = append(procs, cmd)
	}
	return stop, nil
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

// A stressChange is a test that did not have one outcome in every run of
// every arm.
type stressChange struct {
	check, test string
	arms        map[string]tally
	ran         map[string]bool // arms that ran this check
}

// stressChanges compares the arms of each stressed check, test by test. It
// lists a test that failed in some runs and passed in others, in one arm or
// across arms, and one that did not run in every arm. On a busy host the
// unstressed arm is itself under load, so a test that fails some runs of
// every arm is listed too, not excused as noise.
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
		seen := make(tally)
		missing := false
		for _, arm := range arms[k.check] {
			t, ok := tallies[k][arm]
			missing = missing || !ok
			for s, n := range t {
				seen[s] += n
			}
		}
		if missing || len(seen) > 1 {
			ran := make(map[string]bool)
			for _, arm := range arms[k.check] {
				ran[arm] = true
			}
			changes = append(changes, stressChange{check: k.check, test: k.test, arms: tallies[k], ran: ran})
		}
	}
	return changes
}

var armNames = []string{"base", "gomaxprocs1", "contended", "parallel"}

func printStress(w io.Writer, results []checkResult) {
	changes := stressChanges(results)
	fmt.Fprintf(w, "\nSTRESS: %d tests are unstable across runs and arms\n", len(changes))
	for _, c := range changes {
		var parts []string
		for _, arm := range armNames {
			if !c.ran[arm] {
				continue
			}
			parts = append(parts, fmt.Sprintf("%s=%s", arm, c.arms[arm]))
		}
		fmt.Fprintf(w, "  %s %s: %s\n", c.check, c.test, strings.Join(parts, " "))
	}
}
