// Command admit runs a candidate change through the admission gates and
// writes a receipt, or rechecks a receipt against its records.
//
// Usage:
//
//	admit run [-repo dir] -base rev [-incumbent rev] [-alpha a] -out dir patch.diff
//	admit run -setting name=from:to -base rev [-incumbent rev] [-alpha a] -out dir
//	admit verify receipt.json
//
// Run extracts the base commit of the repository into a fresh tree under the
// output directory, applies the patch there and runs the gates in order:
// host, mutant, parity, paired and held-out (see package changeadmission).
// The host gate runs gofmt -l on the touched directories, go vet for
// darwin/arm64, linux/amd64 and linux/arm64, and go test -json on the
// touched packages of each touched module, with GOWORK=off. Every test,
// example and fuzz target the patch adds must pass; a skipped one makes the
// candidate WITHHELD. The other gates need a GPU runner and are not
// implemented yet, so they are recorded as NOT_RUN and run ends with
// WITHHELD at best. Evidence files the patch adds are never read; they are
// listed in the receipt. The receipt is written to dir/receipt.json and its
// records under dir/records.
//
// Verify reads a receipt, rechecks every record it cites (found relative to
// the receipt's directory) and every gate status and the verdict against the
// recorded evidence.
//
// The exit status is 0 for a RETAINED candidate or a receipt that verifies,
// 2 for REJECTED, 3 for WITHHELD, and 1 for any other error.
package main

import (
	"archive/tar"
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/changeadmission"
)

func main() {
	code, err := run(context.Background(), os.Args[1:], os.Stdout, os.Stderr)
	if err != nil {
		fmt.Fprintln(os.Stderr, "admit:", err)
	}
	os.Exit(code)
}

func run(ctx context.Context, args []string, stdout, stderr io.Writer) (int, error) {
	if len(args) == 0 {
		return 1, errors.New("usage: admit run|verify ...")
	}
	switch args[0] {
	case "run":
		return admit(ctx, args[1:], stdout, stderr)
	case "verify":
		return verify(args[1:], stdout)
	}
	return 1, fmt.Errorf("unknown subcommand %q", args[0])
}

func verify(args []string, stdout io.Writer) (int, error) {
	if len(args) != 1 {
		return 1, errors.New("usage: admit verify receipt.json")
	}
	f, err := os.Open(args[0])
	if err != nil {
		return 1, err
	}
	defer f.Close()
	r, err := changeadmission.ReadReceipt(f)
	if err != nil {
		return 1, err
	}
	if err := changeadmission.Verify(os.DirFS(filepath.Dir(args[0])), r); err != nil {
		return 1, fmt.Errorf("verify %s: %w", args[0], err)
	}
	fmt.Fprintf(stdout, "ok %s %s: %s\n", r.RunID, r.Verdict, r.Reason)
	return 0, nil
}

func admit(ctx context.Context, args []string, stdout, stderr io.Writer) (int, error) {
	fs := flag.NewFlagSet("admit run", flag.ContinueOnError)
	fs.SetOutput(stderr)
	repo := fs.String("repo", ".", "repository the base commit is in")
	base := fs.String("base", "", "commit the candidate applies to")
	incumbent := fs.String("incumbent", "", "what the candidate is compared against; default the base")
	setting := fs.String("setting", "", "setting change name=from:to, instead of a patch")
	alpha := fs.Float64("alpha", 0.05, "largest sign-test p-value a timing gate accepts")
	out := fs.String("out", "", "directory for the receipt and records")
	if err := fs.Parse(args); err != nil {
		return 1, err
	}
	if *base == "" || *out == "" {
		return 1, errors.New("run needs -base and -out")
	}
	if *incumbent == "" {
		*incumbent = *base
	}
	receiptPath := filepath.Join(*out, "receipt.json")
	if _, err := os.Stat(receiptPath); err == nil {
		return 1, fmt.Errorf("%s exists", receiptPath)
	}
	if err := os.MkdirAll(*out, 0o755); err != nil {
		return 1, err
	}

	c := changeadmission.Candidate{Base: *base, Incumbent: *incumbent}
	host := changeadmission.Runner(notImplemented("the host gate for setting changes"))
	switch {
	case *setting != "" && fs.NArg() == 0:
		name, change, ok1 := strings.Cut(*setting, "=")
		from, to, ok2 := strings.Cut(change, ":")
		if !ok1 || !ok2 {
			return 1, fmt.Errorf("bad -setting %q, want name=from:to", *setting)
		}
		c.Kind, c.Setting = "setting", &changeadmission.Setting{Name: name, From: from, To: to}
	case *setting == "" && fs.NArg() == 1:
		patch, err := os.ReadFile(fs.Arg(0))
		if err != nil {
			return 1, err
		}
		sum := sha256.Sum256(patch)
		c.Kind, c.Patch = "patch", hex.EncodeToString(sum[:])
		files := patchFiles(patch)
		c.Ignored = shippedEvidence(files)
		host = &hostGate{repo: *repo, base: *base, patch: patch, files: files, tree: filepath.Join(*out, "tree")}
	default:
		return 1, errors.New("run needs one patch file or -setting")
	}

	s := &changeadmission.Sequence{
		Gates: []changeadmission.Gate{
			{Kind: changeadmission.Host, Runner: host},
			{Kind: changeadmission.Mutant, Runner: notImplemented("the mutant gate")},
			{Kind: changeadmission.Parity, Runner: notImplemented("the parity gate")},
			{Kind: changeadmission.Paired, Runner: notImplemented("the paired gate")},
			{Kind: changeadmission.HeldOut, Runner: notImplemented("the held-out gate")},
		},
		Store: &changeadmission.DirStore{Dir: *out},
		Alpha: *alpha,
	}
	r, err := s.Run(ctx, c)
	if err != nil {
		return 1, err
	}
	var buf bytes.Buffer
	if err := changeadmission.WriteReceipt(&buf, r); err != nil {
		return 1, err
	}
	if err := os.WriteFile(receiptPath, buf.Bytes(), 0o644); err != nil {
		return 1, err
	}
	for _, g := range r.Gates {
		fmt.Fprintf(stdout, "%-8s %-8s %s\n", g.Gate, g.Status, g.Reason)
	}
	for _, f := range c.Ignored {
		fmt.Fprintf(stdout, "ignored shipped evidence %s\n", f)
	}
	fmt.Fprintf(stdout, "%s %s\n", r.Verdict, receiptPath)
	switch r.Verdict {
	case changeadmission.Retained:
		return 0, nil
	case changeadmission.Rejected:
		return 2, nil
	}
	return 3, nil
}

func notImplemented(what string) changeadmission.RunnerFunc {
	return func(context.Context, *changeadmission.Candidate) (changeadmission.Result, error) {
		return changeadmission.Result{}, fmt.Errorf("%s needs a GPU runner and is not implemented", what)
	}
}

var diffHeader = regexp.MustCompile(`(?m)^diff --git a/\S+ b/(\S+)$`)

// patchFiles returns the paths a patch touches, in its post-image.
func patchFiles(patch []byte) []string {
	var files []string
	for _, m := range diffHeader.FindAllSubmatch(patch, -1) {
		files = append(files, string(m[1]))
	}
	return files
}

// shippedEvidence returns the touched files that look like results a
// candidate might ship to vouch for itself. They are listed, never read:
// admission uses only records it writes.
func shippedEvidence(files []string) []string {
	var ev []string
	for _, f := range files {
		base := strings.ToLower(path.Base(f))
		switch {
		case strings.HasSuffix(base, ".go"):
		case slices.Contains([]string{".json", ".jsonl", ".csv", ".tsv", ".log"}, path.Ext(base)),
			strings.Contains(base, "receipt"), strings.Contains(base, "result"), strings.Contains(base, "evidence"):
			ev = append(ev, f)
		}
	}
	return ev
}

// A hostGate runs the host gate on the patch applied to a fresh tree.
type hostGate struct {
	repo, base string
	patch      []byte
	files      []string
	tree       string
}

func (h *hostGate) Run(ctx context.Context, _ *changeadmission.Candidate) (changeadmission.Result, error) {
	if err := h.prepare(ctx); err != nil {
		return changeadmission.Result{}, err
	}
	mods, err := touchedPackages(h.tree, h.files)
	if err != nil {
		return changeadmission.Result{}, err
	}
	if len(mods) == 0 {
		return changeadmission.Result{}, errors.New("patch touches no Go package")
	}
	var res changeadmission.Result
	res.Required = addedTests(h.patch)
	toolkit := runtime.Version()
	if out, err := exec.CommandContext(ctx, "go", "version").Output(); err == nil {
		toolkit = strings.TrimSpace(string(out))
	}
	// check runs one command as a single check, which passes if the
	// command succeeds and prints nothing to quiet.
	check := func(name, dir string, quiet bool, env []string, argv ...string) {
		start := time.Now()
		cmd := exec.CommandContext(ctx, argv[0], argv[1:]...)
		cmd.Dir, cmd.Env = dir, append(os.Environ(), env...)
		out, err := cmd.CombinedOutput()
		res.Counts.Total++
		if err != nil || quiet && len(bytes.TrimSpace(out)) > 0 {
			res.Counts.Failed++
		} else {
			res.Counts.Passed++
		}
		res.Records = append(res.Records, &changeadmission.Record{Name: name, Toolkit: toolkit, Start: start, End: time.Now(), Output: out})
	}
	for _, m := range mods {
		check("gofmt -l "+m.rel, m.dir, true, nil, append([]string{"gofmt", "-l"}, m.dirs...)...)
		for _, target := range []string{"darwin/arm64", "linux/amd64", "linux/arm64"} {
			goos, goarch, _ := strings.Cut(target, "/")
			check("go vet "+target+" "+m.rel, m.dir, false, []string{"GOWORK=off", "GOOS=" + goos, "GOARCH=" + goarch},
				append([]string{"go", "vet"}, m.pkgs...)...)
		}
		start := time.Now()
		cmd := exec.CommandContext(ctx, "go", append([]string{"test", "-json", "-count=1"}, m.pkgs...)...)
		cmd.Dir, cmd.Env = m.dir, append(os.Environ(), "GOWORK=off")
		out, err := cmd.Output()
		counts, passed := countTestJSON(out, err)
		if counts.Total == 0 {
			return changeadmission.Result{}, fmt.Errorf("go test ran no tests in %s", m.rel)
		}
		res.Counts.Total += counts.Total
		res.Counts.Passed += counts.Passed
		res.Counts.Failed += counts.Failed
		res.Counts.Skipped += counts.Skipped
		for _, name := range res.Required {
			if slices.Contains(passed, name) {
				res.RequiredPassed = append(res.RequiredPassed, name)
			}
		}
		res.Records = append(res.Records, &changeadmission.Record{Name: "go test " + m.rel, Toolkit: toolkit, Start: start, End: time.Now(), Output: out})
	}
	return res, nil
}

// prepare extracts the base commit into h.tree and applies the patch there.
func (h *hostGate) prepare(ctx context.Context) error {
	if err := os.Mkdir(h.tree, 0o755); err != nil {
		return fmt.Errorf("make tree: %w", err)
	}
	archive := exec.CommandContext(ctx, "git", "-C", h.repo, "archive", "--format=tar", h.base)
	var stderr bytes.Buffer
	archive.Stderr = &stderr
	pipe, err := archive.StdoutPipe()
	if err != nil {
		return err
	}
	if err := archive.Start(); err != nil {
		return fmt.Errorf("git archive: %w", err)
	}
	if err := untar(h.tree, pipe); err != nil {
		archive.Wait()
		return fmt.Errorf("extract %s: %w", h.base, err)
	}
	if err := archive.Wait(); err != nil {
		return fmt.Errorf("git archive %s: %v: %s", h.base, err, bytes.TrimSpace(stderr.Bytes()))
	}
	// An empty repository makes git apply resolve paths against the tree,
	// not against any repository the tree happens to sit inside.
	for _, argv := range [][]string{{"git", "init", "-q"}, {"git", "apply", "-"}} {
		cmd := exec.CommandContext(ctx, argv[0], argv[1:]...)
		cmd.Dir, cmd.Stdin = h.tree, bytes.NewReader(h.patch)
		if out, err := cmd.CombinedOutput(); err != nil {
			return fmt.Errorf("%s: %v: %s", strings.Join(argv, " "), err, bytes.TrimSpace(out))
		}
	}
	return nil
}

func untar(dir string, r io.Reader) error {
	tr := tar.NewReader(r)
	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		if !filepath.IsLocal(hdr.Name) {
			if hdr.Typeflag == tar.TypeXGlobalHeader {
				continue
			}
			return fmt.Errorf("non-local path %q", hdr.Name)
		}
		name := filepath.Join(dir, hdr.Name)
		switch hdr.Typeflag {
		case tar.TypeDir:
			if err := os.MkdirAll(name, 0o755); err != nil {
				return err
			}
		case tar.TypeReg:
			if err := os.MkdirAll(filepath.Dir(name), 0o755); err != nil {
				return err
			}
			f, err := os.OpenFile(name, os.O_CREATE|os.O_EXCL|os.O_WRONLY, hdr.FileInfo().Mode().Perm())
			if err != nil {
				return err
			}
			_, err = io.Copy(f, tr)
			if cerr := f.Close(); err == nil {
				err = cerr
			}
			if err != nil {
				return err
			}
		case tar.TypeSymlink:
			if err := os.Symlink(hdr.Linkname, name); err != nil {
				return err
			}
		}
	}
}

// A module is the touched packages of one Go module in the tree.
type module struct {
	dir  string   // module root
	rel  string   // module root relative to the tree
	pkgs []string // ./-relative package patterns
	dirs []string // package directories relative to dir, for gofmt
}

// touchedPackages groups the Go packages the touched files belong to by
// module. Files under testdata belong to the package that holds testdata.
func touchedPackages(tree string, files []string) ([]module, error) {
	byRoot := make(map[string]*module)
	var roots []string
	for _, f := range files {
		dir := path.Dir(f)
		for strings.Contains("/"+dir+"/", "/testdata/") {
			dir = path.Dir(dir)
		}
		if !strings.HasSuffix(f, ".go") && path.Dir(f) == dir {
			continue
		}
		root, ok := moduleRoot(tree, dir)
		if !ok {
			continue
		}
		m := byRoot[root]
		if m == nil {
			rel, _ := filepath.Rel(tree, root)
			m = &module{dir: root, rel: filepath.ToSlash(rel)}
			byRoot[root] = m
			roots = append(roots, root)
		}
		pkgDir, _ := filepath.Rel(root, filepath.Join(tree, filepath.FromSlash(dir)))
		pkg := "./" + filepath.ToSlash(pkgDir)
		if pkgDir == "." {
			pkg = "."
		}
		if _, err := os.Stat(filepath.Join(tree, filepath.FromSlash(dir))); err != nil {
			continue // package deleted by the patch
		}
		if !slices.Contains(m.pkgs, pkg) {
			m.pkgs = append(m.pkgs, pkg)
			m.dirs = append(m.dirs, pkgDir)
		}
	}
	var mods []module
	for _, root := range roots {
		if m := byRoot[root]; len(m.pkgs) > 0 {
			mods = append(mods, *m)
		}
	}
	return mods, nil
}

// moduleRoot returns the nearest directory at or above dir in tree that
// holds a go.mod.
func moduleRoot(tree, dir string) (string, bool) {
	for {
		p := filepath.Join(tree, filepath.FromSlash(dir))
		if _, err := os.Stat(filepath.Join(p, "go.mod")); err == nil {
			return p, true
		}
		if dir == "." || dir == "/" {
			return "", false
		}
		dir = path.Dir(dir)
	}
}

var addedTest = regexp.MustCompile(`(?m)^\+func ((?:Test|Example|Fuzz)\w*)\(`)

// addedTests returns the test, example and fuzz functions a patch adds or
// changes the signature line of.
func addedTests(patch []byte) []string {
	var names []string
	for _, m := range addedTest.FindAllSubmatch(patch, -1) {
		if name := string(m[1]); !slices.Contains(names, name) {
			names = append(names, name)
		}
	}
	return names
}

// countTestJSON counts the test events in go test -json output and returns
// the names of the tests that passed. A package that fails without a failing
// test, such as one that does not build, counts as one failed check; so does
// output that is not test2json, and a go test that exits with runErr without
// reporting any failure.
func countTestJSON(out []byte, runErr error) (changeadmission.Counts, []string) {
	var c changeadmission.Counts
	var passed []string
	testFailed := make(map[string]bool)
	sc := bufio.NewScanner(bytes.NewReader(out))
	sc.Buffer(nil, 16<<20)
	for sc.Scan() {
		var ev struct{ Action, Package, Test string }
		if err := json.Unmarshal(sc.Bytes(), &ev); err != nil {
			c.Total++
			c.Failed++
			break
		}
		if ev.Test == "" {
			if ev.Action == "fail" && !testFailed[ev.Package] {
				c.Total++
				c.Failed++
			}
			continue
		}
		switch ev.Action {
		case "pass":
			c.Total++
			c.Passed++
			passed = append(passed, ev.Test)
		case "fail":
			c.Total++
			c.Failed++
			testFailed[ev.Package] = true
		case "skip":
			c.Total++
			c.Skipped++
		}
	}
	if runErr != nil && c.Failed == 0 {
		c.Total++
		c.Failed++
	}
	return c, passed
}
