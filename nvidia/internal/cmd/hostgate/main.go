// Command hostgate runs the host CI gate for the nvidia and examples modules.
//
// It checks formatting (gofmt -l), cross-platform vet (darwin/arm64,
// linux/amd64, linux/arm64) for both modules, x/README.md inventory parity
// (xinventory -check), root-package upstream provenance (TestUpstreamOutputs),
// and go test ./... for both modules. Each check is reported individually with
// explicit pass, skip, and fail counts so that skipped tests never read as
// passes.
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
	"strings"
	"time"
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
}

type testCounts struct {
	Passed      int
	Skipped     int
	Failed      int
	PkgPassed   int
	PkgSkipped  int
	PkgFailed   int
	FailedTests []string
	SkipReasons []string
}

type goTestEvent struct {
	Action  string  `json:"Action"`
	Package string  `json:"Package"`
	Test    string  `json:"Test"`
	Output  string  `json:"Output"`
	Elapsed float64 `json:"Elapsed"`
}

func main() {
	var (
		rootFlag   = flag.String("root", "", "repository root containing nvidia/ and examples/ (auto-detected if empty)")
		filterFlag = flag.String("run", "", "comma-separated substring filter of check names to run")
		pkgFlag    = flag.String("pkg", "", "optional package pattern override for test/nvidia and test/examples")
		jsonFlag   = flag.Bool("json", false, "emit final summary as JSON in addition to the table")
	)
	flag.Parse()

	root, err := findRepoRoot(*rootFlag)
	if err != nil {
		fmt.Fprintf(os.Stderr, "hostgate: %v\n", err)
		os.Exit(2)
	}

	var filters []string
	if *filterFlag != "" {
		for _, f := range strings.Split(*filterFlag, ",") {
			if f = strings.TrimSpace(f); f != "" {
				filters = append(filters, f)
			}
		}
	}

	checks := buildChecks(root, *pkgFlag)
	var results []checkResult
	allOK := true
	startAll := time.Now()

	for _, c := range checks {
		if !matchFilter(c.name, filters) {
			continue
		}
		fmt.Fprintf(os.Stdout, "==> %s\n", c.name)
		t0 := time.Now()
		res := c.fn()
		res.Name = c.name
		res.Duration = time.Since(t0)
		if !res.OK {
			allOK = false
		}
		results = append(results, res)
		fmt.Fprintf(os.Stdout, "    %s (%s) %s\n", res.Status, res.Duration.Round(time.Millisecond), res.Detail)
		if !res.OK && res.Output != "" {
			fmt.Fprintf(os.Stdout, "%s\n", indent(strings.TrimRight(res.Output, "\n"), "    | "))
		}
	}

	if len(results) == 0 {
		fmt.Fprintf(os.Stderr, "hostgate: no checks matched -run=%q\n", *filterFlag)
		os.Exit(2)
	}

	printSummary(os.Stdout, results, time.Since(startAll))
	if *jsonFlag {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(results)
	}
	if !allOK {
		os.Exit(1)
	}
}

type namedCheck struct {
	name string
	fn   func() checkResult
}

func buildChecks(root, pkgOverride string) []namedCheck {
	nvidiaDir := filepath.Join(root, "nvidia")
	examplesDir := filepath.Join(root, "examples")
	nvidiaPkgs := []string{"./..."}
	examplesPkgs := []string{"./mk/...", "./llama-infer/...", "./nvidia/...", "./x/...", "./internal/..."}
	if pkgOverride != "" {
		nvidiaPkgs = strings.Split(pkgOverride, ",")
		examplesPkgs = strings.Split(pkgOverride, ",")
	}

	targets := []struct{ goos, goarch string }{
		{"darwin", "arm64"},
		{"linux", "amd64"},
		{"linux", "arm64"},
	}

	var checks []namedCheck
	checks = append(checks, namedCheck{
		name: "gofmt",
		fn:   func() checkResult { return runGofmt(root, "nvidia", "examples") },
	})

	for _, mod := range []struct{ name, dir string }{
		{"nvidia", nvidiaDir},
		{"examples", examplesDir},
	} {
		for _, target := range targets {
			mod := mod
			target := target
			name := fmt.Sprintf("vet/%s/%s-%s", mod.name, target.goos, target.goarch)
			checks = append(checks, namedCheck{
				name: name,
				fn:   func() checkResult { return runGoVet(mod.dir, target.goos, target.goarch) },
			})
		}
	}

	checks = append(checks,
		namedCheck{
			name: "xinventory",
			fn:   func() checkResult { return runXInventory(nvidiaDir) },
		},
		namedCheck{
			name: "upstream/TestUpstreamOutputs",
			fn:   func() checkResult { return runGoTest(nvidiaDir, "^TestUpstreamOutputs$", ".") },
		},
		namedCheck{
			name: "test/nvidia",
			fn:   func() checkResult { return runGoTest(nvidiaDir, "", nvidiaPkgs...) },
		},
		namedCheck{
			name: "test/examples",
			fn:   func() checkResult { return runGoTest(examplesDir, "", examplesPkgs...) },
		},
	)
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

func findRepoRoot(explicit string) (string, error) {
	if explicit != "" {
		abs, err := filepath.Abs(explicit)
		if err != nil {
			return "", err
		}
		if isRepoRoot(abs) {
			return abs, nil
		}
		return "", fmt.Errorf("%s does not contain nvidia/go.mod and examples/go.mod", abs)
	}
	wd, err := os.Getwd()
	if err != nil {
		return "", err
	}
	for dir := wd; ; dir = filepath.Dir(dir) {
		if isRepoRoot(dir) {
			return dir, nil
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			break
		}
	}
	return "", errors.New("cannot locate repository root containing nvidia/go.mod and examples/go.mod")
}

func isRepoRoot(dir string) bool {
	_, err1 := os.Stat(filepath.Join(dir, "nvidia", "go.mod"))
	_, err2 := os.Stat(filepath.Join(dir, "examples", "go.mod"))
	return err1 == nil && err2 == nil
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

func runGoVet(dir, goos, goarch string) checkResult {
	cmd := exec.Command("go", "vet", "./...")
	cmd.Dir = dir
	cmd.Env = withEnv(os.Environ(), "GOWORK=off", "GOOS="+goos, "GOARCH="+goarch)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return checkResult{
			OK:     false,
			Status: "FAIL",
			Failed: 1,
			Detail: fmt.Sprintf("GOOS=%s GOARCH=%s go vet failed", goos, goarch),
			Output: string(out),
		}
	}
	return checkResult{
		OK:     true,
		Status: "PASS",
		Passed: 1,
		Detail: fmt.Sprintf("GOOS=%s GOARCH=%s go vet clean", goos, goarch),
	}
}

func runXInventory(nvidiaDir string) checkResult {
	cmd := exec.Command("go", "run", "./internal/cmd/xinventory", "-check")
	cmd.Dir = nvidiaDir
	cmd.Env = withEnv(os.Environ(), "GOWORK=off")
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

func runGoTest(dir, runRegex string, pkgPatterns ...string) checkResult {
	args := []string{"test", "-json", "-count=1"}
	if runRegex != "" {
		args = append(args, "-run", runRegex)
	}
	args = append(args, pkgPatterns...)

	cmd := exec.Command("go", args...)
	cmd.Dir = dir
	cmd.Env = withEnv(os.Environ(), "GOWORK=off")

	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	runErr := cmd.Run()

	counts, failLog, parseErr := parseGoTestJSON(&stdout)
	if stderr.Len() > 0 {
		if failLog != "" {
			failLog += "\n"
		}
		failLog += strings.TrimRight(stderr.String(), "\n")
	}

	failed := counts.Failed
	if runErr != nil && failed == 0 {
		failed = max(1, counts.PkgFailed)
	}
	if parseErr != nil && failed == 0 {
		failed = 1
	}

	// A skip must never read as a pass: if every matched test was skipped (or no
	// tests ran at all), fail the check. When tests pass alongside skipped tests,
	// report the skipped count explicitly in both Status and Detail.
	ok := runErr == nil && parseErr == nil && failed == 0 && counts.Passed > 0
	status := "PASS"
	switch {
	case !ok:
		status = "FAIL"
	case counts.Skipped > 0:
		status = fmt.Sprintf("PASS (%d SKIPPED)", counts.Skipped)
	}

	detail := fmt.Sprintf("tests: %d passed, %d skipped (not pass), %d failed; packages: %d passed, %d no-test/skipped, %d failed",
		counts.Passed, counts.Skipped, failed, counts.PkgPassed, counts.PkgSkipped, counts.PkgFailed)
	if counts.Passed == 0 && failed == 0 {
		detail += " (0 tests executed)"
	}
	if len(counts.FailedTests) > 0 {
		detail += fmt.Sprintf(" [failed: %s]", strings.Join(counts.FailedTests, ", "))
	}

	return checkResult{
		OK:      ok,
		Status:  status,
		Passed:  counts.Passed,
		Skipped: counts.Skipped,
		Failed:  failed,
		Detail:  detail,
		Output:  failLog,
	}
}

func parseGoTestJSON(r io.Reader) (testCounts, string, error) {
	var counts testCounts
	pkgOut := make(map[string]*strings.Builder)
	testOut := make(map[string]*strings.Builder)
	var nonJSON bytes.Buffer

	dec := json.NewDecoder(r)
	for {
		var ev goTestEvent
		err := dec.Decode(&ev)
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			// Capture remaining stream if non-JSON build output was emitted.
			rest, _ := io.ReadAll(dec.Buffered())
			nonJSON.Write(rest)
			tail, _ := io.ReadAll(r)
			nonJSON.Write(tail)
			return counts, strings.TrimSpace(nonJSON.String()), err
		}
		if ev.Test == "" {
			if ev.Output != "" {
				b := pkgOut[ev.Package]
				if b == nil {
					b = &strings.Builder{}
					pkgOut[ev.Package] = b
				}
				b.WriteString(ev.Output)
			}
			switch ev.Action {
			case "pass":
				counts.PkgPassed++
			case "skip":
				counts.PkgSkipped++
			case "fail":
				counts.PkgFailed++
			}
			continue
		}

		key := ev.Package + "." + ev.Test
		if ev.Output != "" {
			b := testOut[key]
			if b == nil {
				b = &strings.Builder{}
				testOut[key] = b
			}
			b.WriteString(ev.Output)
		}
		switch ev.Action {
		case "pass":
			counts.Passed++
		case "skip":
			counts.Skipped++
		case "fail":
			counts.Failed++
			counts.FailedTests = append(counts.FailedTests, key)
		}
	}

	var failBuf strings.Builder
	for _, key := range counts.FailedTests {
		if b := testOut[key]; b != nil {
			failBuf.WriteString(b.String())
		}
	}
	if failBuf.Len() == 0 && counts.PkgFailed > 0 {
		for _, b := range pkgOut {
			failBuf.WriteString(b.String())
		}
	}
	return counts, strings.TrimRight(failBuf.String(), "\n"), nil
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
