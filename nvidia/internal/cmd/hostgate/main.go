// Command hostgate runs the host CI gate for the nvidia module (and optionally
// the examples module with -include-examples).
//
// It checks formatting (gofmt -l), cross-platform vet (darwin and linux,
// amd64 and arm64), a CGO_ENABLED=0 build for linux/amd64 and linux/arm64
// (only native Darwin vet enables cgo), vet of the files that build
// only with a custom tag (each file's smallest tag set, read from the
// //go:build lines, on every one of those targets a //hostgate:refuse file
// does not rule out), x/README.md inventory parity (xinventory -check),
// root-package upstream provenance (TestUpstreamOutputs), and go test ./...
// for each gated module. Compiler-heavy packages and the largest telemetry
// fixture run separately with longer deadlines. Each check is reported with
// pass, skip, and fail counts so that skipped tests never read as passes.
// Each check records the host's load when it started, and the summary says
// whether the host was busy.
//
// With -stress, hostgate runs only the go test checks, each in four arms:
// unstressed, with GOMAXPROCS=1, with -stress-burn busy processes per CPU
// competing for the host, and with -stress-parallel instances running at
// once beside those processes, -stress-count times each. It then lists every
// test that did not have one outcome in all of those runs, which is how a
// test that assumes an idle host (a fixed deadline, a window that must fit
// inside a retry schedule) shows itself on demand. Use -pkg and -test-run to
// aim it at the packages and tests under suspicion; -stress over ./... takes
// three plus -stress-parallel full test runs per count.
package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/internal/gotest"
	"github.com/tmc/lib/nvidia/x/host/timing"
)

type checkResult struct {
	Name     string        `json:"name"`
	OK       bool          `json:"ok"`
	Status   string        `json:"status"`
	Passed   int           `json:"passed"`
	Skipped  int           `json:"skipped"`
	Failed   int           `json:"failed"`
	Duration time.Duration `json:"duration"`
	Detail   string        `json:"detail,omitempty"`
	Output   string        `json:"output,omitempty"`

	Host *timing.State `json:"host,omitempty"` // sampled when the check started

	report *gotest.Report // go test checks only
}

func main() {
	var (
		rootFlag            = flag.String("root", "", "repository root containing nvidia/ (auto-detected if empty)")
		filterFlag          = flag.String("run", "", "comma-separated substring filter of check names to run")
		pkgFlag             = flag.String("pkg", "", "optional package pattern override for test/nvidia (and test/examples with -include-examples)")
		testRunFlag         = flag.String("test-run", "", "regexp passed to go test -run by test/nvidia (and test/examples with -include-examples)")
		includeExamplesFlag = flag.Bool("include-examples", false, "include the examples module in the temporary workspace and checks")
		jsonFlag            = flag.Bool("json", false, "emit final summary as JSON in addition to the table")
		raceFlag            = flag.Bool("race", false, "pass -race to all go test checks (in addition to the race/nvidia tier)")
		stressFlag          = flag.Bool("stress", false, "run only the go test checks, unstressed, with GOMAXPROCS=1 and under CPU contention, and report tests whose result changes")
		burnFlag            = flag.Int("stress-burn", 2, "busy processes per CPU in the contended and parallel arms of -stress")
		countFlag           = flag.Int("stress-count", 1, "times each arm of -stress runs go test")
		parFlag             = flag.Int("stress-parallel", 4, "concurrent go test instances in the parallel arm of -stress")
		armsFlag            = flag.String("stress-arms", "", "comma-separated -stress arms to run (base, gomaxprocs1, contended, parallel); default all")
	)
	flag.Parse()

	root, err := findRepoRoot(*rootFlag, *includeExamplesFlag)
	if err != nil {
		fmt.Fprintf(os.Stderr, "hostgate: %v\n", err)
		os.Exit(2)
	}
	cleanupWork, err := initRepoWorkspace(root, *includeExamplesFlag)
	if err != nil {
		fmt.Fprintf(os.Stderr, "hostgate: %v\n", err)
		os.Exit(2)
	}
	defer cleanupWork()

	var filters []string
	if *filterFlag != "" {
		for _, f := range strings.Split(*filterFlag, ",") {
			if f = strings.TrimSpace(f); f != "" {
				filters = append(filters, f)
			}
		}
	}

	var checks []namedCheck
	for _, c := range buildChecks(root, *pkgFlag, *testRunFlag, *includeExamplesFlag, *raceFlag) {
		if !matchFilter(c.name, filters) {
			continue
		}
		if *stressFlag {
			if c.test == nil {
				continue
			}
			checks = append(checks, selectArms(stressChecks(c, *burnFlag, *countFlag, *parFlag), *armsFlag)...)
			continue
		}
		checks = append(checks, c)
	}
	if len(checks) == 0 {
		fmt.Fprintf(os.Stderr, "hostgate: no checks matched -run=%q\n", *filterFlag)
		os.Exit(2)
	}

	var results []checkResult
	allOK := true
	startAll := time.Now()
	for _, c := range checks {
		fmt.Fprintf(os.Stdout, "==> %s\n", c.name)
		host, hostErr := timing.Sample()
		t0 := time.Now()
		res := c.fn()
		res.Name = c.name
		res.Duration = time.Since(t0)
		if hostErr == nil {
			res.Host = &host
		}
		if !res.OK {
			allOK = false
		}
		results = append(results, res)
		fmt.Fprintf(os.Stdout, "    %s (%s) %s\n", res.Status, res.Duration.Round(time.Millisecond), res.Detail)
		if !res.OK && res.Output != "" {
			fmt.Fprintf(os.Stdout, "%s\n", indent(strings.TrimRight(res.Output, "\n"), "    | "))
		}
	}

	printSummary(os.Stdout, results, time.Since(startAll))
	if *stressFlag {
		printStress(os.Stdout, results)
	}
	host, err := timing.Sample()
	printHost(os.Stdout, host, err)
	if *jsonFlag {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(results)
	}
	if !allOK {
		os.Exit(1)
	}
}

// busyLoadPerCPU is the load per CPU above which hostgate reports that
// timing-sensitive failures may be contention.
const busyLoadPerCPU = 1.0

// printHost reports the host's state, so a failure on a busy host is not
// read as a defect without a second look, and a pass on one is not read as
// proof the code tolerates no load.
func printHost(w io.Writer, s timing.State, err error) {
	switch {
	case err != nil:
		fmt.Fprintf(w, "HOST: unknown (%v)\n", err)
	case s.Busy(busyLoadPerCPU) != nil:
		fmt.Fprintf(w, "HOST: BUSY %v\n      timing failures may be contention; rerun them alone or classify them with -stress\n", s)
	default:
		fmt.Fprintf(w, "HOST: quiet %v\n", s)
	}
}

type namedCheck struct {
	name string
	fn   func() checkResult
	// test, for go test checks, runs the check's tests count times in
	// each of parallel concurrent instances, with extra environment.
	test func(count, parallel int, env []string) checkResult
}

func goTestCheck(name, dir, run string, pkgs ...string) namedCheck {
	return goTestCheckOpts(name, dir, run, false, pkgs...)
}

func goTestCheckOpts(name, dir, run string, race bool, pkgs ...string) namedCheck {
	test := func(count, parallel int, env []string) checkResult {
		return runGoTest(dir, run, count, parallel, race, env, pkgs...)
	}
	return namedCheck{name: name, fn: func() checkResult { return test(1, 1, nil) }, test: test}
}

func hasGoMod(dir string) bool {
	info, err := os.Stat(filepath.Join(dir, "go.mod"))
	return err == nil && !info.IsDir()
}

var raceNvidiaCandidates = []string{
	"./x/cuda",
	"./x/cuda/handoff",
	"./x/cuda/lock",
	"./x/cuda/nvtx",
	"./x/cuda/vmmarena",
	"./x/compile/hotswap",
	"./x/obs/telemetry",
	"./x/obs/internal/obsprofcore",
	"./x/fabric/...",
}

func existingRacePkgs(nvidiaDir, pkgOverride string) []string {
	if pkgOverride != "" {
		return strings.Split(pkgOverride, ",")
	}
	var out []string
	for _, pat := range raceNvidiaCandidates {
		rel := strings.TrimSuffix(strings.TrimPrefix(pat, "./"), "/...")
		if info, err := os.Stat(filepath.Join(nvidiaDir, filepath.FromSlash(rel))); err == nil && info.IsDir() {
			out = append(out, pat)
		}
	}
	return out
}

func checkNameForModule(rel string) string {
	return strings.TrimPrefix(rel, "nvidia/")
}

func buildChecks(root, pkgOverride, testRun string, includeExamples, raceAll bool) []namedCheck {
	nvidiaDir := filepath.Join(root, "nvidia")
	examplesDir := filepath.Join(root, "examples")
	examplesPkgs := []string{"./mk/...", "./llama-infer/...", "./nvidia/...", "./x/...", "./internal/...", "./sglangbridge/...", "./hotreloaddemo/..."}
	examplesVetPkgs := []string{"./..."}
	if pkgOverride != "" {
		examplesPkgs = strings.Split(pkgOverride, ",")
		examplesVetPkgs = examplesPkgs
	}

	targets := []target{
		{"darwin", "amd64"},
		{"darwin", "arm64"},
		{"linux", "amd64"},
		{"linux", "arm64"},
	}

	gofmtDirs := []string{"nvidia"}
	if includeExamples {
		gofmtDirs = append(gofmtDirs, "examples")
	}

	var checks []namedCheck
	checks = append(checks,
		namedCheck{
			name: "gofmt",
			fn:   func() checkResult { return runGofmt(root, gofmtDirs...) },
		},
		namedCheck{
			name: "nested-gomod",
			fn:   func() checkResult { return runNestedGoMod(nvidiaDir) },
		},
		namedCheck{
			name: "portability",
			fn:   func() checkResult { return runPortability(root) },
		},
	)
	if _, err := os.Stat(filepath.Join(root, "scripts", "check-tag-immutability.sh")); err == nil {
		checks = append(checks, namedCheck{
			name: "tag-immutability",
			fn:   func() checkResult { return runTagImmutability(root) },
		})
	}

	// Never silently shrink examples/ when local replace targets are missing;
	// fail closed so CI cannot report a false green on a reduced subset.
	if includeExamples {
		if missing := firstMissingLocalReplace(examplesDir); missing != "" {
			checks = append(checks, namedCheck{
				name: "examples/replaces",
				fn: func() checkResult {
					return checkResult{
						OK:     false,
						Status: "FAIL",
						Failed: 1,
						Detail: fmt.Sprintf("examples/go.mod has missing local replace target %q (refusing to shrink examples scope)", missing),
					}
				},
			})
		}
	}

	type modEntry struct {
		name, dir, scanDir string
		vetPkgs            []string
		testPkgs           []string
	}
	var mods []modEntry
	for _, rel := range gatedModulePaths(root, includeExamples) {
		dir := filepath.Join(root, filepath.FromSlash(rel))
		name := checkNameForModule(rel)
		vetPkgs := []string{"./..."}
		testPkgs := []string{"./..."}
		if pkgOverride != "" {
			testPkgs = strings.Split(pkgOverride, ",")
		}
		if rel == "examples" {
			vetPkgs = examplesVetPkgs
			testPkgs = examplesPkgs
		}
		mods = append(mods, modEntry{
			name:     name,
			dir:      dir,
			scanDir:  dir,
			vetPkgs:  vetPkgs,
			testPkgs: testPkgs,
		})
	}

	for _, mod := range mods {
		for _, target := range targets {
			mod := mod
			target := target
			name := fmt.Sprintf("vet/%s/%s-%s", mod.name, target.goos, target.goarch)
			checks = append(checks, namedCheck{
				name: name,
				fn:   func() checkResult { return runGoVet(mod.dir, target, mod.vetPkgs...) },
			})
			if target.goos == "linux" {
				checks = append(checks, namedCheck{
					name: fmt.Sprintf("build/%s/%s-%s", mod.name, target.goos, target.goarch),
					fn:   func() checkResult { return runGoBuild(mod.dir, target.goos, target.goarch, mod.vetPkgs...) },
				})
			}
		}
		mod := mod
		checks = append(checks, namedCheck{
			name: "vet-tags/" + mod.name,
			fn:   func() checkResult { return runVetTagsSubdir(mod.dir, mod.scanDir, targets) },
		})
	}

	checks = append(checks,
		namedCheck{
			name: "xinventory",
			fn:   func() checkResult { return runXInventory(nvidiaDir) },
		},
		goTestCheck("upstream/TestUpstreamOutputs", nvidiaDir, "^TestUpstreamOutputs$", "."),
	)
	for _, mod := range mods {
		checks = append(checks, goTestCheckOpts("test/"+mod.name, mod.dir, testRun, raceAll, mod.testPkgs...))
	}
	if racePkgs := existingRacePkgs(nvidiaDir, pkgOverride); len(racePkgs) > 0 {
		checks = append(checks, goTestCheckOpts("race/nvidia", nvidiaDir, testRun, true, racePkgs...))
	}
	return checks
}

func matchFilter(name string, filters []string) bool {
	if len(filters) == 0 {
		return true
	}
	for _, f := range filters {
		if strings.Contains(name, f) {
			return true
		}
	}
	return false
}

func findRepoRoot(explicit string, includeExamples bool) (string, error) {
	wantDesc := "nvidia/go.mod"
	if includeExamples {
		wantDesc = "nvidia/go.mod and examples/go.mod"
	}
	if explicit != "" {
		abs, err := filepath.Abs(explicit)
		if err != nil {
			return "", err
		}
		if isRepoRoot(abs, includeExamples) {
			return abs, nil
		}
		return "", fmt.Errorf("%s does not contain %s", abs, wantDesc)
	}
	wd, err := os.Getwd()
	if err != nil {
		return "", err
	}
	for dir := wd; ; dir = filepath.Dir(dir) {
		if isRepoRoot(dir, includeExamples) {
			return dir, nil
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			break
		}
	}
	return "", fmt.Errorf("cannot locate repository root containing %s", wantDesc)
}

func isRepoRoot(dir string, includeExamples bool) bool {
	if _, err := os.Stat(filepath.Join(dir, "nvidia", "go.mod")); err != nil {
		return false
	}
	if includeExamples {
		if _, err := os.Stat(filepath.Join(dir, "examples", "go.mod")); err != nil {
			return false
		}
	}
	return true
}

func runGofmt(root string, dirs ...string) checkResult {
	cmd := exec.Command("gofmt", append([]string{"-l"}, dirs...)...)
	cmd.Dir = root
	out, err := cmd.CombinedOutput()
	trimmed := strings.TrimSpace(string(out))
	if err != nil {
		return checkResult{
			OK:     false,
			Status: "FAIL",
			Failed: 1,
			Detail: fmt.Sprintf("gofmt -l failed: %v", err),
			Output: string(out),
		}
	}
	if trimmed != "" {
		files := strings.Split(trimmed, "\n")
		return checkResult{
			OK:     false,
			Status: "FAIL",
			Failed: len(files),
			Detail: fmt.Sprintf("%d unformatted file(s): %s", len(files), strings.Join(files, ", ")),
			Output: trimmed,
		}
	}
	return checkResult{
		OK:     true,
		Status: "PASS",
		Passed: 1,
		Detail: "gofmt -l reported 0 unformatted files",
	}
}

// runTagImmutability invokes scripts/check-tag-immutability.sh in offline mode.
func runTagImmutability(root string) checkResult {
	cmd := exec.Command("bash", filepath.Join(root, "scripts", "check-tag-immutability.sh"), "--offline")
	cmd.Dir = root
	out, err := cmd.CombinedOutput()
	if err != nil {
		return checkResult{
			OK:     false,
			Status: "FAIL",
			Failed: 1,
			Detail: "published module tag immutability check failed",
			Output: strings.TrimSpace(string(out)),
		}
	}
	return checkResult{
		OK:     true,
		Status: "PASS",
		Passed: 1,
		Detail: strings.TrimSpace(string(out)),
	}
}

// runNestedGoMod verifies that no nested go.mod under nvidia/x/cmd commits
// relative filesystem replace directives.
func runNestedGoMod(nvidiaDir string) checkResult {
	xCmdDir := filepath.Join(nvidiaDir, "x", "cmd")
	if _, err := os.Stat(xCmdDir); errors.Is(err, os.ErrNotExist) {
		return checkResult{
			OK:     true,
			Status: "PASS",
			Passed: 1,
			Detail: "0 nested go.mod files checked",
		}
	}
	var checked int
	var violations []string
	err := filepath.WalkDir(xCmdDir, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() || d.Name() != "go.mod" {
			return nil
		}
		checked++
		raw, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		rel, err := filepath.Rel(nvidiaDir, path)
		if err != nil {
			rel = path
		}
		rel = filepath.ToSlash(rel)
		for _, hit := range relativeReplaces(string(raw)) {
			violations = append(violations, fmt.Sprintf("%s: %s", rel, hit))
		}
		return nil
	})
	if err != nil {
		return checkResult{
			OK:     false,
			Status: "FAIL",
			Failed: 1,
			Detail: fmt.Sprintf("scan nested go.mod files: %v", err),
		}
	}
	if len(violations) > 0 {
		return checkResult{
			OK:     false,
			Status: "FAIL",
			Failed: len(violations),
			Detail: fmt.Sprintf("%d relative replace directive(s) in nested go.mod files", len(violations)),
			Output: strings.Join(violations, "\n"),
		}
	}
	return checkResult{
		OK:     true,
		Status: "PASS",
		Passed: 1,
		Detail: fmt.Sprintf("%d nested go.mod file(s) clean (0 relative replace directives)", checked),
	}
}

func relativeReplaces(raw string) []string {
	var hits []string
	inReplace := false
	for i, line := range strings.Split(raw, "\n") {
		code, _, _ := strings.Cut(line, "//")
		trimmed := strings.TrimSpace(code)
		if trimmed == "" {
			continue
		}
		if inReplace {
			if trimmed == ")" {
				inReplace = false
				continue
			}
		} else {
			if !strings.HasPrefix(trimmed, "replace") {
				continue
			}
			rest := strings.TrimPrefix(trimmed, "replace")
			if rest == "" || (rest[0] != ' ' && rest[0] != '\t' && rest[0] != '(') {
				continue
			}
			rest = strings.TrimSpace(rest)
			if strings.HasPrefix(rest, "(") {
				inReplace = true
				rest = strings.TrimSpace(strings.TrimPrefix(rest, "("))
				if rest == "" {
					continue
				}
				if rest == ")" {
					inReplace = false
					continue
				}
				trimmed = rest
			} else {
				trimmed = rest
			}
		}
		_, rhs, ok := strings.Cut(trimmed, "=>")
		if !ok {
			continue
		}
		fields := strings.Fields(rhs)
		if len(fields) == 0 {
			continue
		}
		target := strings.Trim(fields[0], "\"`")
		if target == "." || target == ".." || strings.HasPrefix(target, "./") || strings.HasPrefix(target, "../") {
			hits = append(hits, fmt.Sprintf("line %d: %s", i+1, trimmed))
		}
	}
	return hits
}

// Linux binaries ship without cgo. Cross-vet must also avoid invoking
// the host compiler with flags for another OS or architecture.
func (t target) cgo() string {
	native := target{runtime.GOOS, runtime.GOARCH}
	if t.goos == "darwin" && t == native {
		return "1"
	}
	return "0"
}

func (t target) vetEnv(gowork string) []string {
	return withEnv(os.Environ(), "GOWORK="+gowork, "GOOS="+t.goos, "GOARCH="+t.goarch, "CGO_ENABLED="+t.cgo())
}

func runGoVet(dir string, t target, pkgs ...string) checkResult {
	if len(pkgs) == 0 {
		pkgs = []string{"./..."}
	}
	cmd := exec.Command("go", append([]string{"vet"}, pkgs...)...)
	cmd.Dir = dir
	cmd.Env = t.vetEnv(goWorkForModule(dir))
	out, err := cmd.CombinedOutput()
	if err != nil {
		return checkResult{
			OK:     false,
			Status: "FAIL",
			Failed: 1,
			Detail: fmt.Sprintf("CGO_ENABLED=%s GOOS=%s GOARCH=%s go vet failed", t.cgo(), t.goos, t.goarch),
			Output: string(out),
		}
	}
	return checkResult{
		OK:     true,
		Status: "PASS",
		Passed: 1,
		Detail: fmt.Sprintf("CGO_ENABLED=%s GOOS=%s GOARCH=%s go vet clean", t.cgo(), t.goos, t.goarch),
	}
}

// runGoBuild builds pkgs in dir for goos/goarch without cgo, as a binary
// cross-built for a Linux GPU host would be.
func runGoBuild(dir, goos, goarch string, pkgs ...string) checkResult {
	if len(pkgs) == 0 {
		pkgs = []string{"./..."}
	}
	// -o discards the result: building one main package would otherwise
	// write a binary into dir.
	cmd := exec.Command("go", append([]string{"build", "-o", os.DevNull}, pkgs...)...)
	cmd.Dir = dir
	cmd.Env = withEnv(os.Environ(), "GOWORK="+goWorkForModule(dir), "GOOS="+goos, "GOARCH="+goarch, "CGO_ENABLED=0")
	out, err := cmd.CombinedOutput()
	if err != nil {
		return checkResult{
			OK:     false,
			Status: "FAIL",
			Failed: 1,
			Detail: fmt.Sprintf("CGO_ENABLED=0 GOOS=%s GOARCH=%s go build failed", goos, goarch),
			Output: string(out),
		}
	}
	return checkResult{
		OK:     true,
		Status: "PASS",
		Passed: 1,
		Detail: fmt.Sprintf("CGO_ENABLED=0 GOOS=%s GOARCH=%s go build clean", goos, goarch),
	}
}

func runXInventory(nvidiaDir string) checkResult {
	cmd := exec.Command("go", "run", "./internal/cmd/xinventory", "-check")
	cmd.Dir = nvidiaDir
	cmd.Env = withEnv(os.Environ(), "GOWORK="+activeGoWork)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return checkResult{
			OK:     false,
			Status: "FAIL",
			Failed: 1,
			Detail: "x/README.md inventory out of date",
			Output: string(out),
		}
	}
	return checkResult{
		OK:     true,
		Status: "PASS",
		Passed: 1,
		Detail: "x/README.md inventory verified",
	}
}

// runGoTest runs go test in dir and reports the runs together. It starts
// parallel instances at once, and each runs go test count times in turn.
// It reruns the go command rather than passing -count, because go test runs
// examples once whatever -count says.
func runGoTest(dir, runRegex string, count, parallel int, race bool, env []string, pkgPatterns ...string) checkResult {
	env = withEnv(os.Environ(), append([]string{"GOWORK=" + goWorkForModule(dir)}, env...)...)
	shards, err := testShards(dir, env, race, runRegex, pkgPatterns)
	if err != nil {
		return checkResult{Status: "FAIL", Failed: 1, Detail: err.Error()}
	}
	var stderr bytes.Buffer
	rep := new(gotest.Report)
	for i, shard := range shards {
		var stdout bytes.Buffer
		runErr := runTestShard(dir, env, shard, count, parallel, &stdout, &stderr)
		r, err := gotest.Count(&stdout, runErr)
		if err != nil {
			rep.Failed++
			rep.Problems = append(rep.Problems, fmt.Sprintf("test shard %d of %d: %v", i+1, len(shards), err))
			continue
		}
		// A passing shard must not hide a shard with no executed tests.
		if len(shards) > 1 && r.Passed == 0 && r.Failed == 0 {
			r.Failed++
			r.Problems = append(r.Problems, fmt.Sprintf("test shard %d of %d: no test passed (%d skipped)", i+1, len(shards), r.Skipped))
		}
		rep.Tests = append(rep.Tests, r.Tests...)
		rep.Packages = append(rep.Packages, r.Packages...)
		rep.Problems = append(rep.Problems, r.Problems...)
		rep.Passed += r.Passed
		rep.Skipped += r.Skipped
		rep.Failed += r.Failed
	}
	var failLog strings.Builder
	for _, t := range rep.With(gotest.Fail) {
		failLog.WriteString(t.Output)
	}
	for _, p := range rep.Problems {
		fmt.Fprintln(&failLog, p)
	}
	for _, p := range rep.Packages {
		if p.Status == gotest.Fail {
			failLog.WriteString(p.Output)
		}
	}
	failLog.WriteString(stderr.String())

	// A skip must never read as a pass: Report.Err fails a run in which
	// every matched test was skipped or no test ran.
	ok := rep.Err() == nil
	status := "PASS"
	switch {
	case !ok:
		status = "FAIL"
	case rep.Skipped > 0:
		status = fmt.Sprintf("PASS (%d SKIPPED)", rep.Skipped)
	}

	var pkgPassed, pkgSkipped, pkgFailed int
	for _, p := range rep.Packages {
		switch p.Status {
		case gotest.Pass:
			pkgPassed++
		case gotest.Skip:
			pkgSkipped++
		case gotest.Fail:
			pkgFailed++
		}
	}
	detail := fmt.Sprintf("tests: %d passed, %d skipped (not pass), %d failed; package runs: %d passed, %d no-test/skipped, %d failed",
		rep.Passed, rep.Skipped, rep.Failed, pkgPassed, pkgSkipped, pkgFailed)
	if rep.Passed == 0 && rep.Failed == 0 {
		detail += " (0 tests executed)"
	}
	if failed := rep.With(gotest.Fail); len(failed) > 0 {
		var names []string
		times := make(map[string]int)
		for _, t := range failed {
			name := t.Package + "." + t.Name
			if times[name] == 0 {
				names = append(names, name)
			}
			times[name]++
		}
		for i, name := range names {
			if n := times[name]; n > 1 {
				names[i] = fmt.Sprintf("%s (%d times)", name, n)
			}
		}
		detail += fmt.Sprintf(" [failed: %s]", strings.Join(names, ", "))
	}

	return checkResult{
		OK:      ok,
		Status:  status,
		Passed:  rep.Passed,
		Skipped: rep.Skipped,
		Failed:  rep.Failed,
		Detail:  detail,
		Output:  strings.TrimRight(failLog.String(), "\n"),
		report:  rep,
	}
}

// runTestShard keeps concurrent go test streams separate so test2json
// events from different runs of the same test cannot interleave.
func runTestShard(dir string, env, args []string, count, parallel int, stdout, stderr io.Writer) error {
	parallel = max(parallel, 1)
	outs := make([]bytes.Buffer, parallel)
	errs := make([]bytes.Buffer, parallel)
	runErrs := make([]error, parallel)
	var wg sync.WaitGroup
	for i := range parallel {
		wg.Go(func() {
			for range max(count, 1) {
				cmd := exec.Command("go", args...)
				cmd.Dir, cmd.Env = dir, env
				cmd.Stdout = &outs[i]
				cmd.Stderr = &errs[i]
				if err := cmd.Run(); err != nil && runErrs[i] == nil {
					runErrs[i] = err
				}
			}
		})
	}
	wg.Wait()
	for i := range parallel {
		stdout.Write(outs[i].Bytes())
		stderr.Write(errs[i].Bytes())
	}
	return errors.Join(runErrs...)
}

func withEnv(base []string, kv ...string) []string {
	out := make([]string, 0, len(base)+len(kv))
	keys := make(map[string]bool, len(kv))
	for _, pair := range kv {
		if k, _, ok := strings.Cut(pair, "="); ok {
			keys[k] = true
		}
	}
	for _, pair := range base {
		if k, _, ok := strings.Cut(pair, "="); ok && keys[k] {
			continue
		}
		out = append(out, pair)
	}
	return append(out, kv...)
}

func indent(s, prefix string) string {
	lines := strings.Split(s, "\n")
	for i, l := range lines {
		lines[i] = prefix + l
	}
	return strings.Join(lines, "\n")
}

func printSummary(w io.Writer, results []checkResult, total time.Duration) {
	fmt.Fprintln(w)
	fmt.Fprintf(w, "%-30s  %-18s  %6s  %7s  %6s  %9s  %s\n",
		"CHECK", "STATUS", "PASSED", "SKIPPED", "FAILED", "DURATION", "DETAIL")
	fmt.Fprintf(w, "%s\n", strings.Repeat("-", 120))
	var totalPassed, totalSkipped, totalFailed, checksFailed int
	for _, r := range results {
		totalPassed += r.Passed
		totalSkipped += r.Skipped
		totalFailed += r.Failed
		if !r.OK {
			checksFailed++
		}
		fmt.Fprintf(w, "%-30s  %-18s  %6d  %7d  %6d  %9s  %s\n",
			r.Name, r.Status, r.Passed, r.Skipped, r.Failed,
			r.Duration.Round(time.Millisecond), r.Detail)
	}
	fmt.Fprintf(w, "%s\n", strings.Repeat("-", 120))
	overall := "PASS"
	if checksFailed > 0 {
		overall = fmt.Sprintf("FAIL (%d/%d checks failed)", checksFailed, len(results))
	} else if totalSkipped > 0 {
		overall = fmt.Sprintf("PASS (%d checks; %d skipped tests not counted as pass)", len(results), totalSkipped)
	}
	fmt.Fprintf(w, "OVERALL: %s in %s (passed=%d skipped=%d failed=%d)\n",
		overall, total.Round(time.Millisecond), totalPassed, totalSkipped, totalFailed)
}
