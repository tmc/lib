package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

// A sourceReader returns the bytes of path as recorded for repository at commit.
// The repository "fetched" has no commit; its files come from a downloaded package.
type sourceReader func(repository, commit, path string) ([]byte, error)

// checkNoteSources re-reads the source bytes behind every deferred-history Note
// input and compares their SHA-256 with the Note. loadCoverageNotes checks a
// Note only against upstream.json; this checks upstream.json against the bytes.
// It returns the number of inputs checked.
func checkNoteSources(root string, read sourceReader) (int, error) {
	notes, err := loadCoverageNotes(root)
	if err != nil {
		return 0, err
	}
	data, err := os.ReadFile(filepath.Join(root, "upstream.json"))
	if err != nil {
		return 0, err
	}
	var manifest struct {
		Packages map[string]json.RawMessage `json:"packages"`
	}
	if err := json.Unmarshal(data, &manifest); err != nil {
		return 0, err
	}
	n := 0
	for name, note := range notes {
		var pkg struct {
			Repositories map[string]struct {
				Commit string `json:"commit"`
			} `json:"repositories"`
		}
		if err := json.Unmarshal(manifest.Packages[name], &pkg); err != nil {
			return n, fmt.Errorf("%s: %w", name, err)
		}
		var tree any
		if err := json.Unmarshal(manifest.Packages[name], &tree); err != nil {
			return n, fmt.Errorf("%s: %w", name, err)
		}
		repos := make(map[string]string)
		collectRepositories(tree, repos)
		for _, input := range note.Inputs {
			repo, ok := repos[input.Path]
			if !ok {
				return n, fmt.Errorf("%s: %s: no repository recorded", name, input.Path)
			}
			commit := pkg.Repositories[repo].Commit
			if commit == "" && repo != "fetched" {
				return n, fmt.Errorf("%s: %s: repository %s has no commit", name, input.Path, repo)
			}
			b, err := read(repo, commit, input.Path)
			if err != nil {
				return n, fmt.Errorf("%s: %s: %w", name, input.Path, err)
			}
			sum := sha256.Sum256(b)
			if got := hex.EncodeToString(sum[:]); got != input.SHA256 {
				return n, fmt.Errorf("%s: %s: source bytes hash to %s, Note records %s", name, input.Path, got, input.SHA256)
			}
			n++
		}
	}
	return n, nil
}

// collectRepositories maps each recorded path to the repository that holds it.
func collectRepositories(value any, repos map[string]string) {
	switch value := value.(type) {
	case map[string]any:
		path, _ := value["path"].(string)
		repo, _ := value["repository"].(string)
		if path != "" && repo != "" {
			repos[path] = repo
		}
		for _, v := range value {
			collectRepositories(v, repos)
		}
	case []any:
		for _, v := range value {
			collectRepositories(v, repos)
		}
	}
}

const sourcesUpstream = `{"packages":{"cublas":{
	"repositories":{"headers":{"commit":"c0ffee"}},
	"header":{"path":"cublas.h","repository":"headers","sha256":"%s"}}}}`

func sourcesModule(t *testing.T, digest string) string {
	t.Helper()
	d := t.TempDir()
	notes := `{"cublas":{"baseline":"cuBLAS 1.2.3","note":"Note: deferred.","inputs":[{"path":"cublas.h","sha256":"` + digest + `"}]}}`
	for p, s := range map[string]string{
		"upstream.json":          fmt.Sprintf(sourcesUpstream, digest),
		"CUDA-API-coverage.json": notes,
	} {
		if err := os.WriteFile(filepath.Join(d, p), []byte(s), 0644); err != nil {
			t.Fatal(err)
		}
	}
	return d
}

func TestCheckNoteSources(t *testing.T) {
	header := []byte("#define CUBLAS_VER_MAJOR 1\n")
	sum := sha256.Sum256(header)
	digest := hex.EncodeToString(sum[:])
	read := func(content []byte) sourceReader {
		return func(repo, commit, path string) ([]byte, error) {
			if repo != "headers" || commit != "c0ffee" || path != "cublas.h" {
				return nil, fmt.Errorf("unexpected read %s %s %s", repo, commit, path)
			}
			return content, nil
		}
	}
	if n, err := checkNoteSources(sourcesModule(t, digest), read(header)); err != nil || n != 1 {
		t.Fatalf("matching source: n=%d err=%v, want 1 input and no error", n, err)
	}
	// The digest agrees between the Note and upstream.json, so loadCoverageNotes
	// accepts it; only the source bytes can show that both are wrong.
	if _, err := checkNoteSources(sourcesModule(t, digest), read([]byte("#define CUBLAS_VER_MAJOR 2\n"))); err == nil {
		t.Fatal("changed source bytes: no error")
	}
}

// TestNoteSources re-reads the real sources behind CUDA-API-coverage.json.
// It needs checkouts that hold the recorded commits and the gen-dcgm package
// cache, so it runs only when CUDACHANGELOG_SOURCES=1. CUDA_HEADERS_REPO and
// LIBGEN_REPO name the cuda-headers and libgen checkouts; DCGM_HEADERS names
// the directory of headers extracted from the fetched DCGM package (default
// the gen-dcgm cache).
func TestNoteSources(t *testing.T) {
	if os.Getenv("CUDACHANGELOG_SOURCES") != "1" {
		t.Skip("set CUDACHANGELOG_SOURCES=1, CUDA_HEADERS_REPO and LIBGEN_REPO to re-read Note sources")
	}
	repos := map[string]string{
		"headers": os.Getenv("CUDA_HEADERS_REPO"),
		"codegen": os.Getenv("LIBGEN_REPO"),
	}
	for name, dir := range repos {
		if dir == "" {
			t.Fatalf("no checkout for repository %s", name)
		}
	}
	fetched := os.Getenv("DCGM_HEADERS")
	if fetched == "" {
		cache, err := os.UserCacheDir()
		if err != nil {
			t.Fatal(err)
		}
		fetched = filepath.Join(cache, "libgen", "gen-dcgm", "4.7.0-2", "include")
	}
	read := func(repo, commit, path string) ([]byte, error) {
		if repo == "fetched" {
			return os.ReadFile(filepath.Join(fetched, filepath.Base(path)))
		}
		dir, ok := repos[repo]
		if !ok {
			return nil, fmt.Errorf("unknown repository %s", repo)
		}
		return gitShow(dir, commit, path)
	}
	n, err := checkNoteSources("../../..", read)
	if err != nil {
		t.Fatal(err)
	}
	if n == 0 {
		t.Fatal("no Note inputs checked")
	}
	t.Logf("%d Note inputs match their source bytes", n)
}

// gitShow returns the bytes of path at commit in the repository at dir.
func gitShow(dir, commit, path string) ([]byte, error) {
	out, err := gitCommand("-C", dir, "show", commit+":"+path).Output()
	if err != nil {
		return nil, fmt.Errorf("git show %s:%s in %s: %w", commit, path, dir, err)
	}
	return out, nil
}

// TestGitShowIgnoresInheritedGitDir reads one repository while GIT_DIR, as
// git rebase -x exports it, names another; the read must answer for the
// repository it names.
func TestGitShowIgnoresInheritedGitDir(t *testing.T) {
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("no git")
	}
	repo := func(text string) string {
		t.Helper()
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "f"), []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
		for _, args := range [][]string{{"init", "-q"}, {"add", "f"}, {"commit", "-q", "-m", "f"}} {
			cmd := gitCommand(append([]string{"-C", dir}, args...)...)
			cmd.Env = append(cmd.Env, "GIT_CONFIG_NOSYSTEM=1", "GIT_CONFIG_GLOBAL="+os.DevNull,
				"GIT_AUTHOR_NAME=t", "GIT_AUTHOR_EMAIL=t@example.com", "GIT_COMMITTER_NAME=t", "GIT_COMMITTER_EMAIL=t@example.com")
			if out, err := cmd.CombinedOutput(); err != nil {
				t.Fatalf("git %v: %v\n%s", args, err, out)
			}
		}
		return dir
	}
	named := repo("named\n")
	other := repo("other\n")
	t.Setenv("GIT_DIR", filepath.Join(other, ".git"))
	got, err := gitShow(named, "HEAD", "f")
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != "named\n" {
		t.Errorf("gitShow(named) = %q under GIT_DIR=other, want %q", got, "named\n")
	}
}
