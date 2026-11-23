// Command admit runs a candidate change through the admission gates and
// writes a receipt, or rechecks a receipt against its records.
//
// Usage:
//
//	admit run [-repo dir] -base rev [-incumbent rev] [-alpha a] -out dir patch.diff
//	admit run -setting name=from:to -base rev [-incumbent rev] [-alpha a] -out dir
//	admit verify receipt.json
//	admit carry [-repo dir] -measured A..B -landed C..D
//
// Run extracts the base commit of the repository into a fresh tree under the
// output directory, applies the patch there and runs the gates in order:
// host, mutant, parity, paired and held-out (see package changeadmission).
// The host gate runs gofmt -l on the touched directories, go vet for
// darwin/arm64, linux/amd64 and linux/arm64, and go test -json on the
// touched packages of each touched module (using a hermetic workspace for
// in-repo sibling modules, or GOWORK=off for standalone modules). Every test,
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
// Carry reports whether evidence measured on one commit range still holds
// for the range that landed, after a rebase or cherry-pick. It pairs each
// measured commit with a landed one by git patch-id, then by subject, and
// prints each pair as equal, or as differing with the changed lines only
// one of them has; a measured commit with no partner is missing, and a
// landed commit with none is extra. It exits 0 only if every measured
// commit landed exactly.
//
// The exit status is 0 for a RETAINED candidate or a receipt that verifies,
// 2 for REJECTED, 3 for WITHHELD, and 1 for any other error.
package admitcmd

import (
	"archive/tar"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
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

	"github.com/tmc/lib/nvidia/x/host/eval"
)

func Run(args []string) int {
	code, err := run(context.Background(), args, os.Stdout, os.Stderr)
	if err != nil {
		fmt.Fprintln(os.Stderr, "admit:", err)
	}
	return code
}

func run(ctx context.Context, args []string, stdout, stderr io.Writer) (int, error) {
	if len(args) == 0 {
		return 1, errors.New("usage: admit run|verify|carry ...")
	}
	switch args[0] {
	case "run":
		return admit(ctx, args[1:], stdout, stderr)
	case "verify":
		return verify(args[1:], stdout)
	case "carry":
		return carry(ctx, args[1:], stdout, stderr)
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
	r, err := eval.ReadReceipt(f)
	if err != nil {
		return 1, err
	}
	if err := eval.Verify(os.DirFS(filepath.Dir(args[0])), r); err != nil {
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

	c := eval.Candidate{Base: *base, Incumbent: *incumbent}
	host := eval.Runner(notImplemented("the host gate for setting changes"))
	switch {
	case *setting != "" && fs.NArg() == 0:
		name, change, ok1 := strings.Cut(*setting, "=")
		from, to, ok2 := strings.Cut(change, ":")
		if !ok1 || !ok2 {
			return 1, fmt.Errorf("bad -setting %q, want name=from:to", *setting)
		}
		c.Kind, c.Setting = "setting", &eval.Setting{Name: name, From: from, To: to}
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

	s := &eval.Sequence{
		Gates: []eval.AdmissionGate{
			{Kind: eval.Host, Runner: host},
			{Kind: eval.Mutant, Runner: notImplemented("the mutant gate")},
			{Kind: eval.Parity, Runner: notImplemented("the parity gate")},
			{Kind: eval.Paired, Runner: notImplemented("the paired gate")},
			{Kind: eval.HeldOut, Runner: notImplemented("the held-out gate")},
		},
		Store: &eval.DirStore{Dir: *out},
		Alpha: *alpha,
	}
	r, err := s.Run(ctx, c)
	if err != nil {
		return 1, err
	}
	var buf bytes.Buffer
	if err := eval.WriteReceipt(&buf, r); err != nil {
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
	case eval.Retained:
		return 0, nil
	case eval.Rejected:
		return 2, nil
	}
	return 3, nil
}

func notImplemented(what string) eval.RunnerFunc {
	return func(context.Context, *eval.Candidate) (eval.AdmissionResult, error) {
		return eval.AdmissionResult{}, fmt.Errorf("%s needs a GPU runner and is not implemented", what)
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

func (h *hostGate) Run(ctx context.Context, _ *eval.Candidate) (eval.AdmissionResult, error) {
	if err := h.prepare(ctx); err != nil {
		return eval.AdmissionResult{}, err
	}
	mods, err := touchedPackages(h.tree, h.files)
	if err != nil {
		return eval.AdmissionResult{}, err
	}
	if len(mods) == 0 {
		return eval.AdmissionResult{}, errors.New("patch touches no Go package")
	}
	goworkEnv := "GOWORK=off"
	if wf, ok, err := writeTreeWorkspace(h.tree, filepath.Join(filepath.Dir(h.tree), "admit.work")); err != nil {
		return eval.AdmissionResult{}, err
	} else if ok {
		goworkEnv = "GOWORK=" + wf
	}
	var res eval.AdmissionResult
	res.Required = addedTests(h.patch)
	toolkit := runtime.Version()
	if out, err := exec.CommandContext(ctx, "go", "version").Output(); err == nil {
		toolkit = strings.TrimSpace(string(out))
	}
	// check runs one command as a single check, which passes if the
	// command succeeds and, if quiet, prints nothing. The sequence
	// derives the counts from the records.
	check := func(name, dir string, quiet bool, env []string, argv ...string) {
		start := time.Now()
		cmd := exec.CommandContext(ctx, argv[0], argv[1:]...)
		cmd.Dir, cmd.Env = dir, append(os.Environ(), env...)
		out, err := cmd.CombinedOutput()
		format := eval.FormatExit
		if quiet {
			format = eval.FormatQuiet
		}
		res.Records = append(res.Records, &eval.Record{Name: name, Toolkit: toolkit, Start: start, End: time.Now(), Output: out, Format: format, ExitCode: exitCode(err)})
	}
	for _, m := range mods {
		modWorkEnv := goworkEnv
		if hasMissingLocalReplace(filepath.Join(m.dir, "go.mod"), m.dir) {
			modWorkEnv = "GOWORK=off"
		}
		check("gofmt -l "+m.rel, m.dir, true, nil, append([]string{"gofmt", "-l"}, m.dirs...)...)
		for _, target := range []string{"darwin/arm64", "linux/amd64", "linux/arm64"} {
			goos, goarch, _ := strings.Cut(target, "/")
			check("go vet "+target+" "+m.rel, m.dir, false, []string{modWorkEnv, "GOOS=" + goos, "GOARCH=" + goarch},
				append([]string{"go", "vet"}, m.pkgs...)...)
		}
		start := time.Now()
		cmd := exec.CommandContext(ctx, "go", append([]string{"test", "-json", "-count=1"}, m.pkgs...)...)
		cmd.Dir, cmd.Env = m.dir, append(os.Environ(), modWorkEnv)
		out, err := cmd.Output()
		if counts, _ := eval.CountTestJSON(out, exitCode(err)); counts.Total == 0 {
			return eval.AdmissionResult{}, fmt.Errorf("go test ran no tests in %s", m.rel)
		}
		res.Records = append(res.Records, &eval.Record{Name: "go test " + m.rel, Toolkit: toolkit, Start: start, End: time.Now(), Output: out, Format: eval.FormatTest2JSON, ExitCode: exitCode(err)})
	}
	return res, nil
}

// exitCode returns the exit status err reports for a command, 0 for nil,
// and -1 for a command that did not run to an exit.
func exitCode(err error) int {
	var ee *exec.ExitError
	switch {
	case err == nil:
		return 0
	case errors.As(err, &ee) && ee.ExitCode() > 0:
		return ee.ExitCode()
	}
	return -1
}

// prepare extracts the base commit into h.tree and applies the patch there.
func (h *hostGate) prepare(ctx context.Context) error {
	if err := os.Mkdir(h.tree, 0o755); err != nil {
		return fmt.Errorf("make tree: %w", err)
	}
	archive := exec.CommandContext(ctx, "git", "-C", h.repo, "archive", "--format=tar", h.base)
	var stderr bytes.Buffer
	archive.Stderr = &stderr
	rerr, werr := runArchive(archive, func(r io.Reader) error { return untar(h.tree, r) })
	if rerr != nil {
		return fmt.Errorf("extract %s: %w", h.base, rerr)
	}
	if werr != nil {
		return fmt.Errorf("git archive %s: %v: %s", h.base, werr, bytes.TrimSpace(stderr.Bytes()))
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

// runArchive starts cmd, passes its standard output to read, and waits for
// cmd to exit. If read succeeds, the rest of the output is discarded so cmd
// is never left blocked writing to a pipe nobody reads; if read fails, the
// pipe is closed so cmd stops writing. It returns the error from read and
// the error from waiting for cmd. A start failure is returned as the
// second error.
func runArchive(cmd *exec.Cmd, read func(io.Reader) error) (readErr, waitErr error) {
	out, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	readErr = read(out)
	if readErr != nil {
		out.Close()
	} else if _, err := io.Copy(io.Discard, out); err != nil {
		readErr = fmt.Errorf("drain archive: %w", err)
	}
	return readErr, cmd.Wait()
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

func writeTreeWorkspace(tree, workPath string) (string, bool, error) {
	var modDirs []string
	err := filepath.WalkDir(tree, func(p string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() && strings.HasPrefix(d.Name(), ".") && p != tree {
			return filepath.SkipDir
		}
		if !d.IsDir() && d.Name() == "go.mod" {
			modDirs = append(modDirs, filepath.Dir(p))
		}
		return nil
	})
	if err != nil || len(modDirs) <= 1 {
		return "", false, err
	}
	var b strings.Builder
	b.WriteString("go 1.27.0\n\nuse (\n")
	for _, d := range modDirs {
		if hasMissingLocalReplace(filepath.Join(d, "go.mod"), d) {
			continue
		}
		fmt.Fprintf(&b, "\t%q\n", d)
	}
	b.WriteString(")\n\nreplace (\n")
	for _, rel := range []string{"ebpfhost", "egraphcore", "gguf", "nvidia"} {
		modDir := filepath.Join(tree, filepath.FromSlash(rel))
		if _, err := os.Stat(filepath.Join(modDir, "go.mod")); err == nil {
			fmt.Fprintf(&b, "\tgithub.com/tmc/lib/%s v0.1.0 => %q\n", rel, modDir)
		}
	}
	b.WriteString(")\n")
	if err := os.WriteFile(workPath, []byte(b.String()), 0o600); err != nil {
		return "", false, err
	}
	return workPath, true, nil
}

func hasMissingLocalReplace(goModPath, modDir string) bool {
	raw, err := os.ReadFile(goModPath)
	if err != nil {
		return false
	}
	for _, line := range strings.Split(string(raw), "\n") {
		code, _, _ := strings.Cut(line, "//")
		_, rhs, ok := strings.Cut(code, "=>")
		if !ok {
			continue
		}
		fields := strings.Fields(rhs)
		if len(fields) > 0 && strings.HasPrefix(fields[0], ".") {
			if _, err := os.Stat(filepath.Join(modDir, filepath.FromSlash(fields[0]))); err != nil {
				return true
			}
		}
	}
	return false
}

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
