package hfcache

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

var weightFileSuffixes = []string{
	".bin",
	".safetensors",
	".h5",
	".msgpack",
	".ckpt.index",
	".iop",
	".gas",
}

// IsWeightFile reports whether relPath has a model-weight filename suffix.
func IsWeightFile(relPath string) bool {
	for _, suffix := range weightFileSuffixes {
		if strings.HasSuffix(relPath, suffix) {
			return true
		}
	}
	return false
}

// SplitByWeight partitions paths into non-weight metadata files and weight
// files, preserving the input order in each slice.
func SplitByWeight(paths []string) (metadata, weights []string) {
	for _, p := range paths {
		if IsWeightFile(p) {
			weights = append(weights, p)
		} else {
			metadata = append(metadata, p)
		}
	}
	return metadata, weights
}

// isCommitHash reports whether s is a 40-character lowercase hexadecimal
// Git commit SHA, matching huggingface_hub's REGEX_COMMIT_HASH.
func isCommitHash(s string) bool {
	if len(s) != 40 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')) {
			return false
		}
	}
	return true
}

// safeRelativePath validates a slash-separated relative path and returns its
// individual path components.
func safeRelativePath(rel string) ([]string, error) {
	if rel == "" || strings.ContainsRune(rel, 0) || strings.ContainsRune(rel, '\\') || strings.HasPrefix(rel, "/") {
		return nil, fmt.Errorf("%w: %q", ErrUnsafePath, rel)
	}
	parts := strings.Split(rel, "/")
	for _, p := range parts {
		if p == "" || p == "." || p == ".." {
			return nil, fmt.Errorf("%w: %q", ErrUnsafePath, rel)
		}
	}
	return parts, nil
}

// safeCommitHash validates a single-component snapshot commit directory name.
func safeCommitHash(commit string) (string, error) {
	if commit == "" || commit == "." || commit == ".." ||
		strings.ContainsRune(commit, 0) ||
		strings.ContainsRune(commit, '/') ||
		strings.ContainsRune(commit, '\\') {
		return "", fmt.Errorf("%w: commit %q", ErrUnsafePath, commit)
	}
	return commit, nil
}

// repoDirName returns the Hugging Face cache directory name ("models--org--name")
// for repoID, rejecting empty or escaping segments.
func repoDirName(repoID string) (string, error) {
	parts, err := safeRelativePath(repoID)
	if err != nil {
		return "", fmt.Errorf("hfcache: invalid repo id %q: %w", repoID, err)
	}
	return "models--" + strings.Join(parts, "--"), nil
}

// RepoIDFromPath recovers the Hugging Face repository ID ("org/name") from a
// path inside a hub cache directory (containing a "models--<org>--<name>"
// segment). It does not touch the filesystem.
func RepoIDFromPath(path string) (string, bool) {
	if path == "" {
		return "", false
	}
	cur := filepath.Clean(path)
	for {
		base := filepath.Base(cur)
		if rest, ok := strings.CutPrefix(base, "models--"); ok && rest != "" {
			repoID := strings.ReplaceAll(rest, "--", "/")
			if _, err := safeRelativePath(repoID); err == nil {
				return repoID, true
			}
			return "", false
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			return "", false
		}
		cur = parent
	}
}

// SnapshotLocation splits a standard Hugging Face snapshot path of the form
// "<cacheRoot>/models--<org>--<name>/snapshots/<commit>" into its cache root
// and 40-hex commit hash without touching the filesystem.
func SnapshotLocation(repoID, path string) (cacheRoot, commit string, ok bool) {
	expectedRepoDir, err := repoDirName(repoID)
	if err != nil || path == "" {
		return "", "", false
	}
	clean := filepath.Clean(path)
	commit = filepath.Base(clean)
	if !isCommitHash(commit) {
		return "", "", false
	}
	snapshotsDir := filepath.Dir(clean)
	if snapshotsDir == clean || filepath.Base(snapshotsDir) != "snapshots" {
		return "", "", false
	}
	repoRoot := filepath.Dir(snapshotsDir)
	if repoRoot == snapshotsDir || filepath.Base(repoRoot) != expectedRepoDir {
		return "", "", false
	}
	cacheRoot = filepath.Dir(repoRoot)
	if cacheRoot == repoRoot {
		return "", "", false
	}
	return cacheRoot, commit, true
}

// ResolveRevision resolves repoID at revision in [DefaultCacheDir], as
// [ResolveRevisionIn] does.
func ResolveRevision(repoID, revision string) (*ModelFiles, error) {
	return ResolveRevisionIn(DefaultCacheDir(), repoID, revision)
}

// ResolveRevisionIn finds the cached snapshot of repoID at revision in
// cacheDir. An empty revision delegates to [ResolveIn]. Otherwise, revision is
// checked first as a ref under refs/<revision> (supporting nested refs such as
// "pr/1"), and then as a direct snapshot directory name under snapshots/<revision>.
func ResolveRevisionIn(cacheDir, repoID, revision string) (*ModelFiles, error) {
	if revision == "" {
		return ResolveIn(cacheDir, repoID)
	}
	if cacheDir == "" {
		return nil, errors.New("hfcache: no hub cache directory")
	}
	dirName, err := repoDirName(repoID)
	if err != nil {
		return nil, err
	}
	repo := filepath.Join(cacheDir, dirName)

	snapshot, err := resolveRevisionSnapshot(repo, revision)
	if err != nil {
		return nil, fmt.Errorf("hfcache: resolve %s@%s: %w", repoID, revision, err)
	}
	return scanModelFiles(repoID, filepath.Join(repo, "snapshots", snapshot))
}

func resolveRevisionSnapshot(repo, revision string) (string, error) {
	parts, err := safeRelativePath(revision)
	if err != nil {
		return "", err
	}
	refPath := filepath.Join(append([]string{repo, "refs"}, parts...)...)
	if info, lerr := os.Lstat(refPath); lerr == nil {
		if info.Mode().IsRegular() {
			data, rerr := os.ReadFile(refPath)
			if rerr != nil {
				return "", rerr
			}
			commit, cerr := safeCommitHash(strings.TrimSpace(string(data)))
			if cerr != nil {
				return "", fmt.Errorf("refs/%s holds invalid snapshot name: %w", revision, cerr)
			}
			return commit, nil
		}
	} else if !errors.Is(lerr, fs.ErrNotExist) {
		return "", lerr
	}

	if len(parts) == 1 {
		commit, cerr := safeCommitHash(revision)
		if cerr != nil {
			return "", cerr
		}
		snapDir := filepath.Join(repo, "snapshots", commit)
		info, serr := os.Stat(snapDir)
		if serr == nil && info.IsDir() {
			return commit, nil
		}
		if serr != nil {
			return "", serr
		}
		return "", fmt.Errorf("snapshot %q is not a directory", commit)
	}
	return "", fmt.Errorf("ref %q: %w", revision, fs.ErrNotExist)
}

func scanModelFiles(repoID, dir string) (*ModelFiles, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("hfcache: resolve %s: %w", repoID, err)
	}
	mf := &ModelFiles{RepoID: repoID, SnapshotDir: dir}
	for _, e := range entries {
		path := filepath.Join(dir, e.Name())
		switch name := e.Name(); {
		case name == "config.json":
			mf.ConfigPath = path
		case name == "tokenizer.json":
			mf.TokenizerPath = path
		case name == "tokenizer_config.json":
			mf.TokenizerConfigPath = path
		case name == "model.safetensors.index.json":
			mf.IndexPath = path
		case strings.HasSuffix(name, ".safetensors"):
			mf.WeightsPaths = append(mf.WeightsPaths, path)
		}
	}
	return mf, nil
}
