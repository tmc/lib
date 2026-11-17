package faultbench

import (
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise/advisecheck"
)

// Tokens returns the strings whose presence in an analysed artifact voids
// its run: every class name, every hook name and the seed in decimal and
// hex, in the spellings advisecheck.Tokens gives them.
func (k *Key) Tokens() []string {
	var names []string
	for _, c := range Classes {
		names = append(names, string(c))
	}
	names = append(names, hookNames()...)
	names = append(names, "faultbench",
		strconv.FormatUint(k.Seed, 10), strconv.FormatUint(k.Seed, 16), fmt.Sprintf("%016x", k.Seed))
	return advisecheck.Tokens(names...)
}

// A RunLeaks is the leak search of one blinded run's artifacts.
type RunLeaks struct {
	Run   string
	Files int // files searched; 0 means the run left no artifacts
	Leaks []advisecheck.Leak
}

// Void reports whether the run must not be scored: it leaked a token, or
// it left nothing to search.
func (r RunLeaks) Void() bool { return len(r.Leaks) > 0 || r.Files == 0 }

// CheckRuns searches every file under dir/ID, for each blinded run ID of
// k, for k's tokens. gzip files are searched inflated. File names are
// searched as well as contents.
func CheckRuns(k *Key, dir string) ([]RunLeaks, error) {
	toks := k.Tokens()
	var out []RunLeaks
	for _, run := range k.Blinded {
		root := filepath.Join(dir, run.ID)
		files := make(map[string][]byte)
		err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if d.IsDir() {
				return nil
			}
			data, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			rel, _ := filepath.Rel(root, path)
			files[rel] = data
			return nil
		})
		if err != nil && !os.IsNotExist(err) {
			return nil, fmt.Errorf("check run %s: %w", run.ID, err)
		}
		names := make(map[string][]byte, len(files))
		for name := range files {
			names["name of "+name] = []byte(name)
		}
		leaks := advisecheck.CheckTokens(toks, files)
		leaks = append(leaks, advisecheck.CheckTokens(toks, names)...)
		out = append(out, RunLeaks{Run: run.ID, Files: len(files), Leaks: leaks})
	}
	return out, nil
}

// Voided returns the set of runs in leaks that are void.
func Voided(leaks []RunLeaks) map[string]bool {
	v := make(map[string]bool)
	for _, r := range leaks {
		if r.Void() {
			v[r.Run] = true
		}
	}
	return v
}
