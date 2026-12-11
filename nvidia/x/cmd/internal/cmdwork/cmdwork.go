// Package cmdwork prepares a Go workspace environment for CLI integration
// tests in github.com/tmc/lib/nvidia/x/cmd so subprocess "go build" invocations
// resolve sibling repository modules without committed replace directives.
package cmdwork

import (
	"bufio"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

var defaultRepoModules = []string{
	"ebpfhost",
	"egraphcore",
	"gguf",
	"nvidia",
	"nvidia/x/cmd",
	"nvidia/x/cmd/cudaeval",
	"nvidia/x/cmd/cudahotswapmcp",
	"nvidia/x/cmd/cudalspmcp",
	"treesitter",
}

var localReplaces = []string{
	"ebpfhost",
	"egraphcore",
	"gguf",
	"nvidia",
	"treesitter",
}

func readModuleList(root string) []string {
	f, err := os.Open(filepath.Join(root, "scripts", "modules.txt"))
	if err != nil {
		return defaultRepoModules
	}
	defer f.Close()
	var mods []string
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line, _, _ := strings.Cut(sc.Text(), "#")
		fields := strings.Fields(line)
		if len(fields) < 3 {
			continue
		}
		dir, tier := fields[0], fields[1]
		if tier == "dev" {
			continue
		}
		if dir == "nvidia" || strings.HasPrefix(dir, "nvidia/") ||
			dir == "ebpfhost" || dir == "egraphcore" || dir == "gguf" || dir == "treesitter" {
			mods = append(mods, dir)
		}
	}
	if len(mods) == 0 {
		return defaultRepoModules
	}
	return mods
}

// Env returns base environment entries with GOWORK set to a hermetic workspace
// covering the local repository modules needed to build nvidia/x/cmd binaries.
// PWD is removed so symlinked working directories (such as ~/tmp -> /Volumes/...)
// resolve canonically via syscall.Getwd to the same paths written in go.work.
func Env(t testing.TB, base []string) []string {
	t.Helper()
	workFile := WorkspaceFile(t)
	out := make([]string, 0, len(base)+1)
	for _, kv := range base {
		if strings.HasPrefix(kv, "GOWORK=") || strings.HasPrefix(kv, "PWD=") {
			continue
		}
		out = append(out, kv)
	}
	return append(out, "GOWORK="+workFile)
}

// Path returns the canonical symlink-resolved absolute path of p (or of p's
// parent directory when p is a synthetic overlay target not on disk) so go
// -overlay keys match the canonical working directory seen under [Env].
func Path(p string) (string, error) {
	abs, err := filepath.Abs(p)
	if err != nil {
		return "", err
	}
	if real, err := filepath.EvalSymlinks(abs); err == nil {
		return real, nil
	}
	if realDir, err := filepath.EvalSymlinks(filepath.Dir(abs)); err == nil {
		return filepath.Join(realDir, filepath.Base(abs)), nil
	}
	return abs, nil
}

// WorkspaceFile writes a minimal go.work file in t.TempDir() pointing at the
// canonical paths of the enclosing repository's sibling modules. Versioned
// replace entries map v0.1.0 sibling requirements offline before v0.1.0 tags
// are published on proxy.golang.org.
func WorkspaceFile(t testing.TB) string {
	t.Helper()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatalf("cmdwork: getwd: %v", err)
	}
	if realWD, err := filepath.EvalSymlinks(wd); err == nil {
		wd = realWD
	}
	return workspaceFileFromWD(t, wd)
}

func workspaceFileFromWD(t testing.TB, wd string) string {
	t.Helper()
	root, err := findRepoRoot(wd)
	if err != nil {
		t.Fatalf("cmdwork: %v", err)
	}
	var b strings.Builder
	b.WriteString("go 1.27.0\n\nuse (\n")
	for _, rel := range readModuleList(root) {
		modDir := filepath.Join(root, filepath.FromSlash(rel))
		if _, err := os.Stat(filepath.Join(modDir, "go.mod")); err == nil {
			fmt.Fprintf(&b, "\t%q\n", modDir)
		}
	}
	b.WriteString(")\n\nreplace (\n")
	for _, rel := range localReplaces {
		modDir := filepath.Join(root, filepath.FromSlash(rel))
		if _, err := os.Stat(filepath.Join(modDir, "go.mod")); err == nil {
			fmt.Fprintf(&b, "\tgithub.com/tmc/lib/%s v0.1.0 => %q\n", rel, modDir)
		}
	}
	b.WriteString(")\n")

	tmpDir := t.TempDir()
	if realTmp, err := filepath.EvalSymlinks(tmpDir); err == nil {
		tmpDir = realTmp
	}
	workFile := filepath.Join(tmpDir, "go.work")
	if err := os.WriteFile(workFile, []byte(b.String()), 0o600); err != nil {
		t.Fatalf("cmdwork: write go.work: %v", err)
	}
	return workFile
}

// startWD and gitPath are resolved when the test binary starts, before any
// test changes directory or clears PATH. Under go test, startWD is the
// package directory.
var (
	startWD, _ = os.Getwd()
	gitPath, _ = exec.LookPath("git")
)

// ISATablesTracked reports whether the enclosing repository checkout tracks
// the generated SASS decoder tables (nvidia/x/isa/sass/isa_sm*.gen.go). The
// private trunk does, so a test there must fail, not skip, when native
// decoding reports sass.ErrNoISATables. Outside a checkout, as in a release
// module archive, it reports false.
func ISATablesTracked(t testing.TB) bool {
	t.Helper()
	if startWD == "" {
		t.Fatal("cmdwork: working directory unknown at package init")
	}
	root, err := findRepoRoot(startWD)
	if err != nil {
		return false
	}
	if gitPath == "" {
		return false
	}
	out, err := exec.Command(gitPath, "-C", root, "ls-files", "--", "nvidia/x/isa/sass/isa_sm*.gen.go").Output()
	return err == nil && strings.TrimSpace(string(out)) != ""
}

func findRepoRoot(start string) (string, error) {
	for dir := start; ; dir = filepath.Dir(dir) {
		if _, err := os.Stat(filepath.Join(dir, "nvidia", "go.mod")); err == nil {
			if _, err2 := os.Stat(filepath.Join(dir, "egraphcore", "go.mod")); err2 == nil {
				return dir, nil
			}
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return "", fmt.Errorf("cannot locate repository root above %s", start)
		}
	}
}
