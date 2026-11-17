// Command mutate runs a test command against source mutations and reports
// which ones the tests caught.
//
// Usage:
//
//	mutate [-dir D] [-timeout T] [-json] [-build B] [-overlay] mutations.json -- command [args...]
//
// The mutations file is a JSON array. Each mutation replaces old with new in
// one file, or applies a list of such edits in order:
//
//	[
//	  {"name": "no_barrier", "file": "tile.go", "old": "__syncthreads();\n", "new": ""},
//	  {"name": "shallow_wait", "edits": [
//	    {"file": "tile.go", "old": "wait<STAGES - 2>", "new": "wait<STAGES - 1>"},
//	    {"file": "wgmma.go", "old": "wait<STAGES - 2>", "new": "wait<STAGES - 1>"}
//	  ], "want": "TestTile"}
//	]
//
// Each old must occur exactly once in its file at the point the edit
// applies; anything else is a setup error, because a mutation that edits
// nothing reports a survivor that is not one. Paths are relative to -dir,
// where the command also runs.
//
// The command first runs unmutated and must pass. Then, for each mutation,
// mutate writes the edits, runs the command, and restores the original
// bytes. A mutation is caught when the command fails; with "want", only
// when its output also matches that regular expression, so that a
// mutation which merely breaks the build can be told apart from one a
// specific test detects. The pattern is matched against the whole output;
// reports carry only its last 20 lines. A command that exceeds -timeout is
// killed with its process group and counts as caught. The names of the
// tests that failed, from go test's "--- FAIL:" lines and its list of
// tests running at a timeout, are reported with each mutation.
//
// Before the command, mutate runs a build step, and a mutation that fails
// it is reported build-failed, not caught: it says nothing about the tests.
// By default (-build=auto) the build step is used when the command is
// go test, and is the same command run with -exec set to true, which
// compiles every test binary and runs none. -build=off turns the step
// off, and any other value is a command, split at spaces, run in -dir.
// The unmutated tree must pass the build step too.
//
// A mutation with "must_pass": true is one the tests are required not to
// catch, such as a change of hash function that must leave results alone.
// It is reported passed when the command succeeds and broken when it fails.
// It may not have a want pattern or a control.
//
// With -overlay, the command must be go: mutate leaves the tree alone and
// passes each mutation to the go command, and to a go build step, as an
// -overlay file. Mutations can then run while others use the tree. The
// overlay reaches what the go command reads, Go sources and embedded files
// among them, but not files a test opens when it runs, so a mutation of
// such a file survives under -overlay whatever the tests check.
//
// A mutation may also name a control: environment assignments under which
// the mutation must survive, such as {"control": ["CUDAHOSTEMU_FLAGS=-DEG_EMU_ZERO_SMEM"]}
// to switch off an instrument the tests rely on. A caught mutation with a
// control is run again, still applied, with that environment added; if it
// fails there too, the catch is not the instrument's doing and the mutation
// is reported uncontrolled.
//
// Files are restored after every mutation and on interrupt. If a file
// changes during a run other than by mutate, it is left alone and the run
// stops: something else is editing the tree. Without -overlay, while a
// mutation is applied the tree holds it, so nothing else should build or
// test from that tree during a run.
//
// The exit status is 0 if every mutation was caught or, if it must pass,
// passed; 1 if any survived, failed without matching its want pattern, was
// uncontrolled, failed the build step, or must pass and broke; and 2 for a
// setup error.
package mutatecmd

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"syscall"
	"text/tabwriter"
	"time"
)

// Status values.
const (
	Caught    = "caught"
	Survived  = "survived"
	Unmatched = "unmatched" // failed, but the output did not match want
	TimedOut  = "timeout"   // killed at -timeout; counts as caught

	Uncontrolled = "uncontrolled" // caught, but also failed under its control
	BuildFailed  = "build-failed" // the build step failed; the command did not run

	Passed = "passed" // a must-pass mutation, and the command passed
	Broken = "broken" // a must-pass mutation, and the command failed
)

type edit struct {
	File string `json:"file"`
	Old  string `json:"old"`
	New  string `json:"new"`
}

type mutation struct {
	Name  string `json:"name"`
	File  string `json:"file,omitempty"`
	Old   string `json:"old,omitempty"`
	New   string `json:"new,omitempty"`
	Edits []edit `json:"edits,omitempty"`
	Want  string `json:"want,omitempty"`

	// MustPass marks a mutation the tests must not catch.
	MustPass bool `json:"must_pass,omitempty"`

	// Control is environment assignments, KEY=VALUE, under which the
	// mutation must survive.
	Control []string `json:"control,omitempty"`

	want *regexp.Regexp
}

type result struct {
	Name     string  `json:"name"`
	Status   string  `json:"status"`
	ExitCode int     `json:"exit_code"`
	Seconds  float64 `json:"seconds"`
	Output   string  `json:"output,omitempty"`  // last lines of combined output
	Control  string  `json:"control,omitempty"` // with a control: the control run's status

	// FailedTests are the tests that failed, or were running when the
	// command timed out, in the order go test reported them.
	FailedTests []string `json:"failed_tests,omitempty"`

	full string // all of the combined output, for matching want
}

type report struct {
	Command   []string `json:"command"`
	Dir       string   `json:"dir"`
	Baseline  result   `json:"baseline"`
	Mutations []result `json:"mutations"`
	Caught    int      `json:"caught"`
	Survived  int      `json:"survived"`
	Unmatched int      `json:"unmatched"`

	Uncontrolled int `json:"uncontrolled"`
	BuildFailed  int `json:"build_failed"`
	Passed       int `json:"passed"`
	Broken       int `json:"broken"`
}

func Run(args []string) int {
	code, err := run(args, os.Stdout, os.Stderr)
	if err != nil {
		fmt.Fprintln(os.Stderr, "mutate:", err)
	}
	return code
}

func run(args []string, stdout, stderr io.Writer) (int, error) {
	fs := flag.NewFlagSet("mutate", flag.ContinueOnError)
	fs.SetOutput(stderr)
	dir := fs.String("dir", ".", "directory the paths are relative to and the command runs in")
	timeout := fs.Duration("timeout", 10*time.Minute, "limit for each run of the command")
	asJSON := fs.Bool("json", false, "print JSON")
	build := fs.String("build", "auto", "build step: auto, off, or a command")
	overlay := fs.Bool("overlay", false, "pass mutations to the go command as -overlay files, leaving the tree alone")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "usage: mutate [flags] mutations.json -- command [args...]")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0, nil
		}
		return 2, nil
	}
	rest := fs.Args()
	if len(rest) < 3 || rest[1] != "--" || *timeout <= 0 {
		fs.Usage()
		return 2, nil
	}
	muts, err := load(rest[0])
	if err != nil {
		return 2, err
	}
	absDir, err := filepath.Abs(*dir)
	if err != nil {
		return 2, err
	}
	r := &runner{dir: absDir, argv: rest[2:], timeout: *timeout}
	if r.build, err = buildStep(*build, r.argv); err != nil {
		return 2, err
	}
	if *overlay {
		if !isGo(r.argv) || r.build != nil && !isGo(r.build) {
			return 2, errors.New("-overlay: the command and the build step must be go commands")
		}
		if r.tmp, err = os.MkdirTemp("", "mutate-overlay-"); err != nil {
			return 2, err
		}
		defer os.RemoveAll(r.tmp)
	}
	rep, err := r.all(muts)
	if rep != nil {
		if *asJSON {
			enc := json.NewEncoder(stdout)
			enc.SetIndent("", "  ")
			enc.Encode(rep)
		} else {
			printText(stdout, rep)
		}
	}
	if err != nil {
		return 2, err
	}
	if rep.Survived > 0 || rep.Unmatched > 0 || rep.Uncontrolled > 0 || rep.BuildFailed > 0 || rep.Broken > 0 {
		return 1, nil
	}
	return 0, nil
}

// isGo reports whether argv runs a go subcommand.
func isGo(argv []string) bool {
	return len(argv) >= 2 && filepath.Base(argv[0]) == "go"
}

// buildStep returns the build step's command for the -build flag value
// and the command, or nil for none.
func buildStep(flag string, argv []string) ([]string, error) {
	switch flag {
	case "off":
		return nil, nil
	case "auto":
		if !isGo(argv) || argv[1] != "test" {
			return nil, nil
		}
		t, err := exec.LookPath("true")
		if err != nil {
			return nil, fmt.Errorf("-build=auto: %w", err)
		}
		return append([]string{argv[0], "test", "-exec=" + t}, argv[2:]...), nil
	}
	b := strings.Fields(flag)
	if len(b) == 0 {
		return nil, errors.New("-build: empty command")
	}
	return b, nil
}

// withOverlay returns argv with -overlay=path after the go subcommand.
func withOverlay(argv []string, path string) []string {
	if path == "" {
		return argv
	}
	return append([]string{argv[0], argv[1], "-overlay=" + path}, argv[2:]...)
}

// load reads and checks the mutations file.
func load(path string) ([]*mutation, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	var muts []*mutation
	if err := dec.Decode(&muts); err != nil {
		return nil, fmt.Errorf("decode %s: %w", path, err)
	}
	if len(muts) == 0 {
		return nil, fmt.Errorf("%s: no mutations", path)
	}
	seen := map[string]bool{}
	for i, m := range muts {
		if m.Name == "" {
			return nil, fmt.Errorf("mutation %d: no name", i)
		}
		if seen[m.Name] {
			return nil, fmt.Errorf("mutation %s: duplicate name", m.Name)
		}
		seen[m.Name] = true
		if m.File != "" || m.Old != "" || m.New != "" {
			if len(m.Edits) > 0 {
				return nil, fmt.Errorf("mutation %s: both file/old/new and edits", m.Name)
			}
			m.Edits = []edit{{File: m.File, Old: m.Old, New: m.New}}
		}
		if len(m.Edits) == 0 {
			return nil, fmt.Errorf("mutation %s: no edits", m.Name)
		}
		for j, e := range m.Edits {
			if e.File == "" || e.Old == "" || e.Old == e.New {
				return nil, fmt.Errorf("mutation %s edit %d: want a file, a nonempty old, and a new that differs", m.Name, j)
			}
		}
		for _, kv := range m.Control {
			if k, _, ok := strings.Cut(kv, "="); !ok || k == "" {
				return nil, fmt.Errorf("mutation %s: control %q: want KEY=VALUE", m.Name, kv)
			}
		}
		if m.MustPass && (m.Want != "" || len(m.Control) > 0) {
			return nil, fmt.Errorf("mutation %s: must_pass with want or control", m.Name)
		}
		if m.Want != "" {
			if m.want, err = regexp.Compile(m.Want); err != nil {
				return nil, fmt.Errorf("mutation %s: want: %w", m.Name, err)
			}
		}
	}
	return muts, nil
}

type runner struct {
	dir     string
	argv    []string
	build   []string // build step, or nil
	timeout time.Duration
	tmp     string // with -overlay, where overlay files go; else ""

	mu      sync.Mutex
	pending map[string]restore // files currently mutated
}

// A restore is what a mutated file must go back to, and what mutate wrote,
// so that a change by someone else can be told from mutate's own.
type restore struct {
	orig, wrote []byte
	mode        os.FileMode
}

// all checks every mutation, runs the baseline, and runs each mutation.
func (r *runner) all(muts []*mutation) (*report, error) {
	// Check every edit applies before running anything.
	for _, m := range muts {
		if _, err := r.apply(m); err != nil {
			return nil, err
		}
	}
	stop := make(chan os.Signal, 1)
	signal.Notify(stop, os.Interrupt, syscall.SIGTERM)
	defer signal.Stop(stop)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	interrupted := make(chan struct{})
	go func() {
		select {
		case <-stop:
			cancel()
			close(interrupted)
		case <-ctx.Done():
		}
	}()

	rep := &report{Command: r.argv, Dir: r.dir}
	if r.build != nil {
		if b := r.exec(ctx, "baseline (build)", r.build, "", nil); b.ExitCode != 0 {
			rep.Baseline = b
			return rep, fmt.Errorf("baseline build step failed (%s, exit %d)", b.Status, b.ExitCode)
		}
	}
	rep.Baseline = r.exec(ctx, "baseline", r.argv, "", nil)
	if rep.Baseline.ExitCode != 0 {
		return rep, fmt.Errorf("baseline failed (%s, exit %d); mutations cannot be judged", rep.Baseline.Status, rep.Baseline.ExitCode)
	}
	for i, m := range muts {
		files, err := r.apply(m)
		if err != nil {
			return rep, err
		}
		ovl := ""
		if r.tmp != "" {
			ovl, err = r.writeOverlay(i, files)
		} else {
			err = r.write(files)
		}
		if err != nil {
			r.restoreAll()
			return rep, err
		}
		res := r.judge(ctx, m, ovl, rep)
		if err := r.restoreAll(); err != nil {
			return rep, err
		}
		select {
		case <-interrupted:
			return rep, errors.New("interrupted; files restored")
		default:
		}
		rep.Mutations = append(rep.Mutations, res)
	}
	return rep, nil
}

// judge runs the build step and the command with m applied, through the
// overlay file ovl if it is not empty, and counts the outcome in rep.
func (r *runner) judge(ctx context.Context, m *mutation, ovl string, rep *report) result {
	if r.build != nil {
		if b := r.exec(ctx, m.Name, r.build, ovl, nil); b.ExitCode != 0 {
			b.Status = BuildFailed
			rep.BuildFailed++
			return b
		}
	}
	res := r.exec(ctx, m.Name, r.argv, ovl, nil)
	if m.MustPass {
		if res.ExitCode == 0 {
			res.Status, res.Output = Passed, ""
			rep.Passed++
		} else {
			res.Status = Broken
			rep.Broken++
		}
		return res
	}
	var ctl result
	if len(m.Control) > 0 && res.ExitCode != 0 && (m.want == nil || res.Status == TimedOut || m.want.MatchString(res.full)) {
		ctl = r.exec(ctx, m.Name+" (control)", r.argv, ovl, m.Control)
	}
	switch {
	case res.Status == TimedOut && (ctl.Name == "" || ctl.ExitCode == 0):
		rep.Caught++
	case res.ExitCode == 0:
		res.Status = Survived
		rep.Survived++
	case ctl.Name != "" && ctl.ExitCode != 0:
		res.Status, res.Control, res.Output = Uncontrolled, ctl.Status, ctl.Output
		rep.Uncontrolled++
	case m.want != nil && !m.want.MatchString(res.full):
		res.Status = Unmatched
		rep.Unmatched++
	default:
		res.Status = Caught
		rep.Caught++
	}
	if ctl.Name != "" && res.Status != Uncontrolled {
		res.Control = Survived
	}
	if res.Status == Caught {
		res.Output = ""
	}
	return res
}

// writeOverlay writes the mutated files under r.tmp and an overlay file
// naming them, for mutation number i, and returns the overlay file's path.
func (r *runner) writeOverlay(i int, files map[string]restore) (string, error) {
	dir := filepath.Join(r.tmp, fmt.Sprint(i))
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	replace := map[string]string{}
	n := 0
	for path, f := range files {
		p := filepath.Join(dir, fmt.Sprintf("%d-%s", n, filepath.Base(path)))
		n++
		if err := os.WriteFile(p, f.wrote, 0o644); err != nil {
			return "", err
		}
		replace[path] = p
	}
	data, err := json.Marshal(struct{ Replace map[string]string }{replace})
	if err != nil {
		return "", err
	}
	ovl := filepath.Join(dir, "overlay.json")
	return ovl, os.WriteFile(ovl, data, 0o644)
}

// apply computes the mutated contents of each file m edits, from the files
// as they are now, without writing anything.
func (r *runner) apply(m *mutation) (map[string]restore, error) {
	files := map[string]restore{}
	cur := map[string][]byte{}
	for j, e := range m.Edits {
		path := filepath.Join(r.dir, e.File)
		data, ok := cur[path]
		if !ok {
			info, err := os.Stat(path)
			if err != nil {
				return nil, fmt.Errorf("mutation %s: %w", m.Name, err)
			}
			if data, err = os.ReadFile(path); err != nil {
				return nil, fmt.Errorf("mutation %s: %w", m.Name, err)
			}
			files[path] = restore{orig: data, mode: info.Mode().Perm()}
		}
		if n := bytes.Count(data, []byte(e.Old)); n != 1 {
			return nil, fmt.Errorf("mutation %s edit %d: old text occurs %d times in %s, want 1", m.Name, j, n, e.File)
		}
		cur[path] = bytes.Replace(data, []byte(e.Old), []byte(e.New), 1)
	}
	changed := false
	for path, data := range cur {
		f := files[path]
		f.wrote = data
		files[path] = f
		changed = changed || !bytes.Equal(f.orig, data)
	}
	if !changed {
		return nil, fmt.Errorf("mutation %s: edits leave every file unchanged", m.Name)
	}
	return files, nil
}

func (r *runner) write(files map[string]restore) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.pending = files
	for path, f := range files {
		if err := os.WriteFile(path, f.wrote, f.mode); err != nil {
			return err
		}
	}
	return nil
}

// restoreAll puts every mutated file back. A file whose contents are no
// longer what mutate wrote was changed by someone else and is not touched.
func (r *runner) restoreAll() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	var errs []error
	for path, f := range r.pending {
		now, err := os.ReadFile(path)
		if err != nil {
			errs = append(errs, err)
			continue
		}
		if !bytes.Equal(now, f.wrote) {
			errs = append(errs, fmt.Errorf("%s changed during the run; left as found, original not restored", path))
			continue
		}
		if err := os.WriteFile(path, f.orig, f.mode); err != nil {
			errs = append(errs, err)
			continue
		}
		if back, err := os.ReadFile(path); err != nil || !bytes.Equal(back, f.orig) {
			errs = append(errs, fmt.Errorf("%s: restore did not take", path))
		}
	}
	r.pending = nil
	return errors.Join(errs...)
}

// exec runs argv once, with overlay file ovl if it is not empty and env
// added to the environment.
func (r *runner) exec(ctx context.Context, name string, argv []string, ovl string, env []string) result {
	ctx, cancel := context.WithTimeout(ctx, r.timeout)
	defer cancel()
	argv = withOverlay(argv, ovl)
	cmd := exec.CommandContext(ctx, argv[0], argv[1:]...)
	cmd.Dir = r.dir
	if len(env) > 0 {
		cmd.Env = append(os.Environ(), env...)
	}
	var out bytes.Buffer
	cmd.Stdout, cmd.Stderr = &out, &out
	cmd.WaitDelay = 5 * time.Second
	setProcessGroup(cmd)
	start := time.Now()
	err := cmd.Run()
	res := result{Name: name, Seconds: time.Since(start).Seconds(), Output: tail(out.String(), 20), full: out.String(), FailedTests: failedTests(out.String())}
	var ee *exec.ExitError
	switch {
	case ctx.Err() == context.DeadlineExceeded:
		res.Status, res.ExitCode = TimedOut, -1
	case err == nil:
		res.Status = "ok"
	case errors.As(err, &ee):
		res.Status, res.ExitCode = "failed", ee.ExitCode()
	default:
		res.Status, res.ExitCode = "failed", -1
		res.Output = err.Error() + "\n" + res.Output
	}
	return res
}

var (
	failLine   = regexp.MustCompile(`(?m)^(\s*)--- FAIL: (\S+)`)
	runningAt  = regexp.MustCompile(`(?m)^\trunning tests:\n((?:\t\t.*\n?)+)`)
	runningOne = regexp.MustCompile(`(?m)^\t\t(\S+)`)
)

// failedTests returns the tests go test output reports failing, then those
// it lists as running when it timed out, without repeats. An indented
// failure counts only as a subtest of a top-level one: anything else is
// output the tests printed, such as a nested go test's.
func failedTests(out string) []string {
	var names []string
	seen := map[string]bool{}
	add := func(n string) {
		if !seen[n] {
			seen[n] = true
			names = append(names, n)
		}
	}
	for _, m := range failLine.FindAllStringSubmatch(out, -1) {
		top, _, _ := strings.Cut(m[2], "/")
		if m[1] == "" || top != m[2] && seen[top] {
			add(m[2])
		}
	}
	for _, m := range runningAt.FindAllStringSubmatch(out, -1) {
		for _, t := range runningOne.FindAllStringSubmatch(m[1], -1) {
			add(t[1])
		}
	}
	return names
}

func tail(s string, n int) string {
	lines := strings.Split(strings.TrimRight(s, "\n"), "\n")
	if len(lines) > n {
		lines = lines[len(lines)-n:]
	}
	return strings.Join(lines, "\n")
}

func printText(w io.Writer, rep *report) {
	tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
	fmt.Fprintln(tw, "mutation\tstatus\texit\tseconds\tfailed tests")
	fmt.Fprintf(tw, "(baseline)\t%s\t%d\t%.1f\t\n", rep.Baseline.Status, rep.Baseline.ExitCode, rep.Baseline.Seconds)
	for _, m := range rep.Mutations {
		fmt.Fprintf(tw, "%s\t%s\t%d\t%.1f\t%s\n", m.Name, m.Status, m.ExitCode, m.Seconds, strings.Join(m.FailedTests, " "))
	}
	tw.Flush()
	if rep.Baseline.ExitCode != 0 {
		fmt.Fprintf(w, "\n--- baseline %s; last output:\n%s\n", rep.Baseline.Status, rep.Baseline.Output)
	}
	for _, m := range rep.Mutations {
		switch m.Status {
		case Caught, TimedOut, Passed:
		case Uncontrolled:
			fmt.Fprintf(w, "\n--- %s caught, but its control also failed (%s); last control output:\n%s\n", m.Name, m.Control, m.Output)
		default:
			fmt.Fprintf(w, "\n--- %s %s; last output:\n%s\n", m.Name, m.Status, m.Output)
		}
	}
	fmt.Fprintf(w, "\n%d caught, %d survived, %d unmatched", rep.Caught, rep.Survived, rep.Unmatched)
	if rep.Uncontrolled > 0 {
		fmt.Fprintf(w, ", %d uncontrolled", rep.Uncontrolled)
	}
	if rep.BuildFailed > 0 {
		fmt.Fprintf(w, ", %d build-failed", rep.BuildFailed)
	}
	if rep.Passed+rep.Broken > 0 {
		fmt.Fprintf(w, ", %d must-pass passed, %d broken", rep.Passed, rep.Broken)
	}
	fmt.Fprintf(w, " of %d\n", len(rep.Mutations))
}
