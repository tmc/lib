package cudalitmus

import (
	"bufio"
	"context"
	_ "embed"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"text/tabwriter"
)

// Source is the CUDA program that runs every test in [Tests] and prints
// its outcome counts.
//
//go:embed litmus.cu
var Source string

// A Rule says what the PTX memory model says of an outcome.
type Rule int

const (
	// Allowed outcomes may or may not be observed.
	Allowed Rule = iota
	// Forbidden outcomes must never be observed.
	Forbidden
	// Required outcomes are allowed outcomes of a control: the test must
	// observe them, or it could not observe the outcomes it guards.
	Required
)

func (r Rule) String() string {
	switch r {
	case Allowed:
		return "allowed"
	case Forbidden:
		return "forbidden"
	case Required:
		return "required"
	}
	return "Rule(" + strconv.Itoa(int(r)) + ")"
}

// An Outcome is one result of a test's trial and its rule.
type Outcome struct {
	Name string
	Rule Rule
}

// A Test is a litmus test and its expected-outcome table. Every trial
// has exactly one of the outcomes.
type Test struct {
	Name     string
	Doc      string
	Outcomes []Outcome
}

// Message-passing outcomes for one payload word: whether the consumer read
// the value the producer published.
func mp(stale Rule) []Outcome {
	return []Outcome{{"fresh", Allowed}, {"stale", stale}}
}

// Store- and load-buffering outcomes: r0 and r1 as two digits.
func buffering(r00, r11 Rule) []Outcome {
	return []Outcome{{"00", r00}, {"01", Allowed}, {"10", Allowed}, {"11", r11}}
}

// Tests is the suite in [Source], in the order it runs.
var Tests = []Test{
	{"mp/fence-bar/sc", fenceBar + " Consumer: fence.sc.", mp(Allowed)},
	{"mp/fence-bar/acq_rel", fenceBar + " Consumer: fence.acq_rel.", mp(Allowed)},
	{"mp/fence-bar/acquire", fenceBar + " Consumer: fence.acquire.", mp(Allowed)},
	{"mp/fence-bar/none", fenceBar + " Consumer: no fence.", mp(Allowed)},
	{"mp/bar-fence/sc", barFence + " Consumer: fence.sc.", mp(Forbidden)},
	{"mp/bar-fence/acq_rel", barFence + " Consumer: fence.acq_rel.", mp(Forbidden)},
	{"mp/bar-fence/acquire", barFence + " Consumer: fence.acquire.", mp(Forbidden)},
	{"mp/bar-fence/none", barFence + " Consumer: no fence, so no acquire pattern.", mp(Allowed)},
	{"mp/no-bar/sc", noBar + " Consumer: fence.sc.", mp(Allowed)},
	{"mp/no-bar/acq_rel", noBar + " Consumer: fence.acq_rel.", mp(Allowed)},
	{"mp/no-bar/acquire", noBar + " Consumer: fence.acquire.", mp(Allowed)},
	{"mp/no-wait", "Control: as mp/bar-fence/sc, but the consumer reads without waiting for the flag.", mp(Required)},
	{"sb/none", "Store buffering, no fences: each thread's load may pass its store.", buffering(Allowed, Allowed)},
	{"sb/acq_rel", "Store buffering with fence.acq_rel, which does not order a store before a later load.", buffering(Allowed, Allowed)},
	{"sb/sc", "Store buffering with fence.sc: the fences are totally ordered, so one load sees the other's store.", buffering(Forbidden, Allowed)},
	{"lb/none", "Load buffering, no fences: each thread's store may pass its load.", buffering(Allowed, Allowed)},
	{"lb/acq_rel", "Load buffering with fence.acq_rel: each store would have to cause the load before it.", buffering(Allowed, Forbidden)},
	{"lb/sc", "Load buffering with fence.sc.", buffering(Allowed, Forbidden)},
}

const (
	fenceBar = "Producer: every thread stores, fences (fence.sc), then bar.sync; thread 0 stores the flag relaxed. " +
		"Stale is allowed: each fence precedes the barrier, and thread 0's fence precedes the other threads' arrival, " +
		"so no gpu-scope release pattern orders their stores before the flag."
	barFence = "Producer: every thread stores, then bar.sync; thread 0 fences (fence.sc) and stores the flag relaxed. " +
		"The barrier orders every store before thread 0's release pattern."
	noBar = "Producer: every thread stores and fences (fence.sc); thread 0 stores the flag relaxed with no barrier first. " +
		"Stale is allowed: thread 0's fence orders only its own stores, and the others' fences precede no flag store."
)

// Lookup returns the test with the given name.
func Lookup(name string) (Test, bool) {
	for _, t := range Tests {
		if t.Name == name {
			return t, true
		}
	}
	return Test{}, false
}

// A Result is a test's observed outcome counts.
type Result struct {
	Test   Test
	Trials int64
	Counts []int64 // parallel to Test.Outcomes

	// Unsupported reports that the device code lacks an instruction the
	// test needs (fence.acquire before sm_90); Counts is then nil.
	Unsupported bool
}

// A Report holds the results of one run.
type Report struct {
	Device  string // as the program printed it: name, arch, pairs
	Results []Result
}

// Parse reads the output of [Source]. It rejects a test or outcome not in
// [Tests] and counts that do not sum to the trials.
func Parse(r io.Reader) (*Report, error) {
	rep := new(Report)
	s := bufio.NewScanner(r)
	for s.Scan() {
		line := s.Text()
		if d, ok := strings.CutPrefix(line, "# device "); ok {
			rep.Device = d
			continue
		}
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		res, err := parseLine(line)
		if err != nil {
			return nil, err
		}
		rep.Results = append(rep.Results, res)
	}
	if err := s.Err(); err != nil {
		return nil, fmt.Errorf("read litmus output: %w", err)
	}
	return rep, nil
}

func parseLine(line string) (Result, error) {
	f := strings.Fields(line)
	t, ok := Lookup(f[0])
	if !ok {
		return Result{}, fmt.Errorf("unknown litmus test %q", f[0])
	}
	res := Result{Test: t}
	if len(f) == 2 && f[1] == "unsupported" {
		res.Unsupported = true
		return res, nil
	}
	if len(f) == 2 && f[1] == "timedout" {
		return Result{}, fmt.Errorf("%s: a wait timed out", t.Name)
	}
	res.Counts = make([]int64, len(t.Outcomes))
	seen := make([]bool, len(t.Outcomes))
	sawTrials := false
	var sum int64
	for _, kv := range f[1:] {
		k, v, ok := strings.Cut(kv, "=")
		n, err := strconv.ParseInt(v, 10, 64)
		if !ok || err != nil || n < 0 {
			return Result{}, fmt.Errorf("%s: bad field %q", t.Name, kv)
		}
		if k == "trials" {
			res.Trials, sawTrials = n, true
			continue
		}
		i := outcomeIndex(t, k)
		if i < 0 {
			return Result{}, fmt.Errorf("%s: unknown outcome %q", t.Name, k)
		}
		if seen[i] {
			return Result{}, fmt.Errorf("%s: outcome %q twice", t.Name, k)
		}
		seen[i] = true
		res.Counts[i] = n
		sum += n
	}
	for i, ok := range seen {
		if !ok {
			return Result{}, fmt.Errorf("%s: no count for outcome %q", t.Name, t.Outcomes[i].Name)
		}
	}
	if !sawTrials || sum != res.Trials {
		return Result{}, fmt.Errorf("%s: outcomes sum to %d, want trials=%d", t.Name, sum, res.Trials)
	}
	return res, nil
}

func outcomeIndex(t Test, name string) int {
	for i, o := range t.Outcomes {
		if o.Name == name {
			return i
		}
	}
	return -1
}

// Check returns an error for each forbidden outcome observed, each
// required outcome not observed, and each test in [Tests] with no result.
// An allowed outcome never observed is not an error; [Report.WriteTable]
// shows it. Neither is an unsupported test, which the table also shows.
func (r *Report) Check() error {
	var errs []error
	have := make(map[string]bool)
	for _, res := range r.Results {
		have[res.Test.Name] = true
		for i, o := range res.Test.Outcomes {
			if res.Unsupported {
				break
			}
			switch n := res.Counts[i]; {
			case o.Rule == Forbidden && n > 0:
				errs = append(errs, fmt.Errorf("%s: forbidden outcome %s observed %d of %d", res.Test.Name, o.Name, n, res.Trials))
			case o.Rule == Required && n == 0:
				errs = append(errs, fmt.Errorf("%s: control outcome %s not observed in %d", res.Test.Name, o.Name, res.Trials))
			}
		}
	}
	for _, t := range Tests {
		if !have[t.Name] {
			errs = append(errs, fmt.Errorf("%s: no result", t.Name))
		}
	}
	return errors.Join(errs...)
}

// WriteTable writes one row per test outcome: its rule, its count, and a
// verdict. The verdicts are ok, FAIL (a forbidden outcome observed or a
// required one not), unobserved (allowed, never seen) and unsupported.
func (r *Report) WriteTable(w io.Writer) error {
	tw := tabwriter.NewWriter(w, 0, 8, 2, ' ', 0)
	fmt.Fprintf(tw, "test\toutcome\trule\tcount\ttrials\tverdict\n")
	for _, res := range r.Results {
		if res.Unsupported {
			fmt.Fprintf(tw, "%s\t\t\t\t\tunsupported\n", res.Test.Name)
			continue
		}
		for i, o := range res.Test.Outcomes {
			n := res.Counts[i]
			v := "ok"
			switch {
			case o.Rule == Forbidden && n > 0, o.Rule == Required && n == 0:
				v = "FAIL"
			case o.Rule == Allowed && n == 0:
				v = "unobserved"
			}
			fmt.Fprintf(tw, "%s\t%s\t%s\t%d\t%d\t%s\n", res.Test.Name, o.Name, o.Rule, n, res.Trials, v)
		}
	}
	return tw.Flush()
}

// ErrNoDevice is returned by [Run] when the program finds no CUDA device.
var ErrNoDevice = errors.New("no CUDA device")

// Run builds [Source] with nvcc for the device it finds (-arch=native),
// runs every test on the first device, and parses the output. Extra
// flags go to nvcc. Run builds in a temporary directory it removes.
func Run(ctx context.Context, nvcc string, flags ...string) (*Report, error) {
	dir, err := os.MkdirTemp("", "cudalitmus")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(dir)
	src := filepath.Join(dir, "litmus.cu")
	bin := filepath.Join(dir, "litmus")
	if err := os.WriteFile(src, []byte(Source), 0o666); err != nil {
		return nil, err
	}
	args := append([]string{"-std=c++17", "-O2", "-arch=native", "-o", bin}, flags...)
	args = append(args, src)
	if out, err := exec.CommandContext(ctx, nvcc, args...).CombinedOutput(); err != nil {
		return nil, fmt.Errorf("nvcc: %w\n%s", err, out)
	}
	var stderr strings.Builder
	cmd := exec.CommandContext(ctx, bin)
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	var exit *exec.ExitError
	switch {
	case errors.As(err, &exit) && exit.ExitCode() == 77:
		return nil, ErrNoDevice
	case err != nil:
		return nil, fmt.Errorf("run litmus: %w\n%s", err, stderr.String())
	}
	return Parse(strings.NewReader(string(out)))
}
