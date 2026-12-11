package gotest

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"strings"
)

// A Status is the outcome of a test or package.
type Status string

const (
	Pass Status = "pass"
	Fail Status = "fail"
	Skip Status = "skip"
)

// A Test is one test, subtest, example or fuzz target that started.
type Test struct {
	Package string
	Name    string
	Status  Status // Fail if the test never finished
	Elapsed float64
	Output  string // what the test printed, including a skip reason
}

// A Package is one package's own outcome. Skip means it has no tests.
type Package struct {
	Path   string
	Status Status
	Output string // output not attributed to a test
}

// A Report is the outcome of one go test run.
type Report struct {
	Tests    []Test // in the order they finished; unfinished ones last
	Packages []Package

	Passed  int // tests that passed
	Skipped int // tests that skipped; never counted as passed
	// Failed counts failed and unfinished tests plus one for each
	// Problem.
	Failed int
	// Problems are failures not attributed to a test: a package that
	// failed with no failing test, output that is not test2json, and a
	// nonzero exit with no failure event.
	Problems []string
}

type event struct {
	Action  string
	Package string
	Test    string
	Output  string
	Elapsed float64
}

// Count reads go test -json output from r. runErr is the error go test
// exited with, if any. Count returns an error only if r cannot be read.
func Count(r io.Reader, runErr error) (*Report, error) {
	rep := new(Report)
	type key struct{ pkg, test string }
	type runningTest struct {
		out       *strings.Builder
		childPass int
		childFail int
		childSkip int
	}
	running := make(map[key]*runningTest)
	var order []key
	pkgOut := make(map[string]*strings.Builder)
	failedTests := make(map[string]bool)
	var unparsed []string

	sc := bufio.NewScanner(r)
	sc.Buffer(nil, 64<<20)
	for sc.Scan() {
		line := sc.Bytes()
		var ev event
		if len(line) == 0 {
			continue
		}
		if line[0] != '{' || json.Unmarshal(line, &ev) != nil {
			unparsed = append(unparsed, string(line))
			continue
		}
		if ev.Test == "" {
			b := pkgOut[ev.Package]
			if b == nil {
				b = new(strings.Builder)
				pkgOut[ev.Package] = b
			}
			b.WriteString(ev.Output)
			switch Status(ev.Action) {
			case Pass, Fail, Skip:
				rep.Packages = append(rep.Packages, Package{Path: ev.Package, Status: Status(ev.Action), Output: b.String()})
				if Status(ev.Action) == Fail && !failedTests[ev.Package] {
					rep.Failed++
					rep.Problems = append(rep.Problems, fmt.Sprintf("package %s failed with no failing test", ev.Package))
				}
			}
			continue
		}
		k := key{ev.Package, ev.Test}
		rt := running[k]
		if rt == nil {
			rt = &runningTest{out: new(strings.Builder)}
			running[k] = rt
			order = append(order, k)
		}
		rt.out.WriteString(ev.Output)
		st := Status(ev.Action)
		switch st {
		case Pass, Fail, Skip:
		default:
			continue
		}
		// A parent test whose subtests all skipped emits Action:"pass"
		// from go test, but no leaf test actually ran to completion.
		// Reclassify it as Skip so all-skipped subtests never read as a pass.
		if st == Pass && rt.childSkip > 0 && rt.childPass == 0 && rt.childFail == 0 {
			st = Skip
		}
		if i := strings.LastIndex(ev.Test, "/"); i > 0 {
			if parent := running[key{ev.Package, ev.Test[:i]}]; parent != nil {
				switch st {
				case Pass:
					parent.childPass++
				case Skip:
					parent.childSkip++
				case Fail:
					parent.childFail++
				}
			}
		}
		rep.Tests = append(rep.Tests, Test{Package: ev.Package, Name: ev.Test, Status: st, Elapsed: ev.Elapsed, Output: rt.out.String()})
		delete(running, k)
		switch st {
		case Pass:
			rep.Passed++
		case Skip:
			rep.Skipped++
		case Fail:
			rep.Failed++
			failedTests[ev.Package] = true
		}
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("read go test output: %w", err)
	}
	for _, k := range order {
		if rt, ok := running[k]; ok {
			rep.Tests = append(rep.Tests, Test{Package: k.pkg, Name: k.test, Status: Fail, Output: rt.out.String() + "(test did not finish)\n"})
			rep.Failed++
		}
	}
	if len(unparsed) > 0 {
		rep.Failed++
		rep.Problems = append(rep.Problems, fmt.Sprintf("%d lines are not test2json, first: %q", len(unparsed), unparsed[0]))
	}
	if runErr != nil && rep.Failed == 0 {
		rep.Failed++
		rep.Problems = append(rep.Problems, fmt.Sprintf("go test exited with %v and reported no failure", runErr))
	}
	return rep, nil
}

// Err reports why the run is not a pass: something failed, or no test
// passed. A run whose tests all skipped is not a pass.
func (r *Report) Err() error {
	if r.Failed > 0 {
		var names []string
		for _, t := range r.Tests {
			if t.Status == Fail {
				names = append(names, t.Package+"."+t.Name)
			}
		}
		names = append(names, r.Problems...)
		return fmt.Errorf("%d failed: %s", r.Failed, strings.Join(names, "; "))
	}
	if r.Passed == 0 {
		return fmt.Errorf("no test passed (%d skipped)", r.Skipped)
	}
	return nil
}

// With returns the tests with status s, in report order.
func (r *Report) With(s Status) []Test {
	var ts []Test
	for _, t := range r.Tests {
		if t.Status == s {
			ts = append(ts, t)
		}
	}
	return ts
}
