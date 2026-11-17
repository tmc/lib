package cudatest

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

// LitmusSource is the CUDA program that runs every test in [LitmusTests] and prints
// its outcome counts.
//
//go:embed litmus.cu
var LitmusSource string

// A LitmusRule says what the PTX memory model says of an outcome.
type LitmusRule int

const (
	// Allowed outcomes may or may not be observed.
	LitmusAllowed LitmusRule = iota
	// Forbidden outcomes must never be observed.
	LitmusForbidden
	// Required outcomes are allowed outcomes of a control: the test must
	// observe them, or it could not observe the outcomes it guards.
	LitmusRequired
)

func (r LitmusRule) String() string {
	switch r {
	case LitmusAllowed:
		return "allowed"
	case LitmusForbidden:
		return "forbidden"
	case LitmusRequired:
		return "required"
	}
	return "Rule(" + strconv.Itoa(int(r)) + ")"
}

// A LitmusOutcome is one result of a test's trial and its rule.
type LitmusOutcome struct {
	Name string
	Rule LitmusRule
}

// A LitmusTest is a litmus test and its expected-outcome table. Every trial
// has exactly one of the outcomes.
type LitmusTest struct {
	Name     string
	Doc      string
	Outcomes []LitmusOutcome
}

// Message-passing outcomes for one payload word: whether the consumer read
// the value the producer published.
func litmusMP(stale LitmusRule) []LitmusOutcome {
	return []LitmusOutcome{{"fresh", LitmusAllowed}, {"stale", stale}}
}

// Store- and load-buffering outcomes: r0 and r1 as two digits.
func litmusBuffering(r00, r11 LitmusRule) []LitmusOutcome {
	return []LitmusOutcome{{"00", r00}, {"01", LitmusAllowed}, {"10", LitmusAllowed}, {"11", r11}}
}

// LitmusTests is the suite in [LitmusSource], in the order it runs.
var LitmusTests = []LitmusTest{
	{"mp/fence-bar/sc", litmusFenceBar + " Consumer: fence.sc.", litmusMP(LitmusAllowed)},
	{"mp/fence-bar/acq_rel", litmusFenceBar + " Consumer: fence.acq_rel.", litmusMP(LitmusAllowed)},
	{"mp/fence-bar/acquire", litmusFenceBar + " Consumer: fence.acquire.", litmusMP(LitmusAllowed)},
	{"mp/fence-bar/none", litmusFenceBar + " Consumer: no fence.", litmusMP(LitmusAllowed)},
	{"mp/bar-fence/sc", litmusBarFence + " Consumer: fence.sc.", litmusMP(LitmusForbidden)},
	{"mp/bar-fence/acq_rel", litmusBarFence + " Consumer: fence.acq_rel.", litmusMP(LitmusForbidden)},
	{"mp/bar-fence/acquire", litmusBarFence + " Consumer: fence.acquire.", litmusMP(LitmusForbidden)},
	{"mp/bar-fence/none", litmusBarFence + " Consumer: no fence, so no acquire pattern.", litmusMP(LitmusAllowed)},
	{"mp/no-bar/sc", litmusNoBar + " Consumer: fence.sc.", litmusMP(LitmusAllowed)},
	{"mp/no-bar/acq_rel", litmusNoBar + " Consumer: fence.acq_rel.", litmusMP(LitmusAllowed)},
	{"mp/no-bar/acquire", litmusNoBar + " Consumer: fence.acquire.", litmusMP(LitmusAllowed)},
	{"mp/no-wait", "Control: as mp/bar-fence/sc, but the consumer reads without waiting for the flag.", litmusMP(LitmusRequired)},
	{"sb/none", "Store buffering, no fences: each thread's load may pass its store.", litmusBuffering(LitmusAllowed, LitmusAllowed)},
	{"sb/acq_rel", "Store buffering with fence.acq_rel, which does not order a store before a later load.", litmusBuffering(LitmusAllowed, LitmusAllowed)},
	{"sb/sc", "Store buffering with fence.sc: the fences are totally ordered, so one load sees the other's store.", litmusBuffering(LitmusForbidden, LitmusAllowed)},
	{"lb/none", "Load buffering, no fences: each thread's store may pass its load.", litmusBuffering(LitmusAllowed, LitmusAllowed)},
	{"lb/acq_rel", "Load buffering with fence.acq_rel: each store would have to cause the load before it.", litmusBuffering(LitmusAllowed, LitmusForbidden)},
	{"lb/sc", "Load buffering with fence.sc.", litmusBuffering(LitmusAllowed, LitmusForbidden)},
}

const (
	litmusFenceBar = "Producer: every thread stores, fences (fence.sc), then bar.sync; thread 0 stores the flag relaxed. " +
		"Stale is allowed: each fence precedes the barrier, and thread 0's fence precedes the other threads' arrival, " +
		"so no gpu-scope release pattern orders their stores before the flag."
	litmusBarFence = "Producer: every thread stores, then bar.sync; thread 0 fences (fence.sc) and stores the flag relaxed. " +
		"The barrier orders every store before thread 0's release pattern."
	litmusNoBar = "Producer: every thread stores and fences (fence.sc); thread 0 stores the flag relaxed with no barrier first. " +
		"Stale is allowed: thread 0's fence orders only its own stores, and the others' fences precede no flag store."
)

// LookupLitmus returns the test with the given name.
func LookupLitmus(name string) (LitmusTest, bool) {
	for _, t := range LitmusTests {
		if t.Name == name {
			return t, true
		}
	}
	return LitmusTest{}, false
}

// A LitmusResult is a test's observed outcome counts.
type LitmusResult struct {
	Test   LitmusTest
	Trials int64
	Counts []int64 // parallel to Test.Outcomes

	// Unsupported reports that the device code lacks an instruction the
	// test needs (fence.acquire before sm_90); Counts is then nil.
	Unsupported bool
}

// A LitmusReport holds the results of one run.
type LitmusReport struct {
	Device  string // as the program printed it: name, arch, pairs
	Results []LitmusResult
}

// ParseLitmus reads the output of [LitmusSource]. It rejects a test or outcome not in
// [LitmusTests] and counts that do not sum to the trials.
func ParseLitmus(r io.Reader) (*LitmusReport, error) {
	rep := new(LitmusReport)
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
		res, err := parseLitmusLine(line)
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

func parseLitmusLine(line string) (LitmusResult, error) {
	f := strings.Fields(line)
	t, ok := LookupLitmus(f[0])
	if !ok {
		return LitmusResult{}, fmt.Errorf("unknown litmus test %q", f[0])
	}
	res := LitmusResult{Test: t}
	if len(f) == 2 && f[1] == "unsupported" {
		res.Unsupported = true
		return res, nil
	}
	if len(f) == 2 && f[1] == "timedout" {
		return LitmusResult{}, fmt.Errorf("%s: a wait timed out", t.Name)
	}
	res.Counts = make([]int64, len(t.Outcomes))
	seen := make([]bool, len(t.Outcomes))
	sawTrials := false
	var sum int64
	for _, kv := range f[1:] {
		k, v, ok := strings.Cut(kv, "=")
		n, err := strconv.ParseInt(v, 10, 64)
		if !ok || err != nil || n < 0 {
			return LitmusResult{}, fmt.Errorf("%s: bad field %q", t.Name, kv)
		}
		if k == "trials" {
			res.Trials, sawTrials = n, true
			continue
		}
		i := litmusOutcomeIndex(t, k)
		if i < 0 {
			return LitmusResult{}, fmt.Errorf("%s: unknown outcome %q", t.Name, k)
		}
		if seen[i] {
			return LitmusResult{}, fmt.Errorf("%s: outcome %q twice", t.Name, k)
		}
		seen[i] = true
		res.Counts[i] = n
		sum += n
	}
	for i, ok := range seen {
		if !ok {
			return LitmusResult{}, fmt.Errorf("%s: no count for outcome %q", t.Name, t.Outcomes[i].Name)
		}
	}
	if !sawTrials || sum != res.Trials {
		return LitmusResult{}, fmt.Errorf("%s: outcomes sum to %d, want trials=%d", t.Name, sum, res.Trials)
	}
	return res, nil
}

func litmusOutcomeIndex(t LitmusTest, name string) int {
	for i, o := range t.Outcomes {
		if o.Name == name {
			return i
		}
	}
	return -1
}

// Check returns an error for each forbidden outcome observed, each
// required outcome not observed, and each test in [LitmusTests] with no result.
// An allowed outcome never observed is not an error; [LitmusReport.WriteTable]
// shows it. Neither is an unsupported test, which the table also shows.
func (r *LitmusReport) Check() error {
	var errs []error
	have := make(map[string]bool)
	for _, res := range r.Results {
		have[res.Test.Name] = true
		for i, o := range res.Test.Outcomes {
			if res.Unsupported {
				break
			}
			switch n := res.Counts[i]; {
			case o.Rule == LitmusForbidden && n > 0:
				errs = append(errs, fmt.Errorf("%s: forbidden outcome %s observed %d of %d", res.Test.Name, o.Name, n, res.Trials))
			case o.Rule == LitmusRequired && n == 0:
				errs = append(errs, fmt.Errorf("%s: control outcome %s not observed in %d", res.Test.Name, o.Name, res.Trials))
			}
		}
	}
	for _, t := range LitmusTests {
		if !have[t.Name] {
			errs = append(errs, fmt.Errorf("%s: no result", t.Name))
		}
	}
	return errors.Join(errs...)
}

// WriteTable writes one row per test outcome: its rule, its count, and a
// verdict. The verdicts are ok, FAIL (a forbidden outcome observed or a
// required one not), unobserved (allowed, never seen) and unsupported.
func (r *LitmusReport) WriteTable(w io.Writer) error {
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
			case o.Rule == LitmusForbidden && n > 0, o.Rule == LitmusRequired && n == 0:
				v = "FAIL"
			case o.Rule == LitmusAllowed && n == 0:
				v = "unobserved"
			}
			fmt.Fprintf(tw, "%s\t%s\t%s\t%d\t%d\t%s\n", res.Test.Name, o.Name, o.Rule, n, res.Trials, v)
		}
	}
	return tw.Flush()
}

// ErrLitmusNoDevice is returned by [RunLitmus] when the program finds no CUDA device.
var ErrLitmusNoDevice = errors.New("no CUDA device")

// RunLitmus builds [LitmusSource] with nvcc for the device it finds (-arch=native),
// runs every test on the first device, and parses the output. Extra
// flags go to nvcc. Run builds in a temporary directory it removes.
func RunLitmus(ctx context.Context, nvcc string, flags ...string) (*LitmusReport, error) {
	dir, err := os.MkdirTemp("", "cudalitmus")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(dir)
	src := filepath.Join(dir, "litmus.cu")
	bin := filepath.Join(dir, "litmus")
	if err := os.WriteFile(src, []byte(LitmusSource), 0o666); err != nil {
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
		return nil, ErrLitmusNoDevice
	case err != nil:
		return nil, fmt.Errorf("run litmus: %w\n%s", err, stderr.String())
	}
	return ParseLitmus(strings.NewReader(string(out)))
}
