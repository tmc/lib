package hfcache

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

const (
	lockFileName         = ".modelexpress.lock"
	stagingDirPrefix     = ".modelexpress-staging-"
	staleDirPrefix       = ".modelexpress-stale-"
	tempFilePrefix       = ".modelexpress-tmp-"
	backupFilePrefix     = ".modelexpress-backup-"
	metadataInventoryDir = ".modelexpress-metadata"
	metadataInventoryVer = 1
	defaultMainRef       = "main"
)

var (
	// ErrRefCollision reports that a ref name conflicts with an existing ref
	// file or directory (for example writing "foo/bar" when "foo" exists).
	ErrRefCollision = errors.New("hfcache: ref collision")

	// ErrUnsafePath reports a path traversal, absolute path, symlink escape,
	// or invalid commit/repository identifier.
	ErrUnsafePath = errors.New("hfcache: unsafe path")
)

type metadataInventoryRecord struct {
	Version int              `json:"version"`
	Repo    string           `json:"repo"`
	Commit  string           `json:"commit"`
	Files   map[string]int64 `json:"files"`
}

// SnapshotCache manages atomic snapshot staging, patching, refs, metadata
// inventories, and revision deletion for one Hugging Face repository directory.
type SnapshotCache struct {
	repoID    string
	cacheRoot string
	repoRoot  string
}

// OpenSnapshotCache opens or initializes the local Hugging Face cache directory
// for repoID under cacheDir.
func OpenSnapshotCache(cacheDir, repoID string) (*SnapshotCache, error) {
	if cacheDir == "" {
		return nil, errors.New("hfcache: empty cache directory")
	}
	dirName, err := repoDirName(repoID)
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(cacheDir, 0o755); err != nil {
		return nil, fmt.Errorf("hfcache: create cache dir: %w", err)
	}
	resolvedRoot, err := filepath.EvalSymlinks(cacheDir)
	if err != nil {
		return nil, fmt.Errorf("hfcache: resolve cache dir: %w", err)
	}
	repoRoot := filepath.Join(resolvedRoot, dirName)
	if info, lerr := os.Lstat(repoRoot); lerr == nil {
		if info.Mode()&os.ModeSymlink != 0 {
			return nil, fmt.Errorf("%w: symlinked repo directory %s", ErrUnsafePath, repoRoot)
		}
		if !info.IsDir() {
			return nil, fmt.Errorf("%w: repo path is not a directory: %s", ErrUnsafePath, repoRoot)
		}
	} else if !errors.Is(lerr, fs.ErrNotExist) {
		return nil, fmt.Errorf("hfcache: stat repo dir: %w", lerr)
	}
	return &SnapshotCache{
		repoID:    repoID,
		cacheRoot: resolvedRoot,
		repoRoot:  repoRoot,
	}, nil
}

// RepoRoot returns the repository directory (<cacheRoot>/models--<org>--<name>).
func (c *SnapshotCache) RepoRoot() string {
	return c.repoRoot
}

// SnapshotDir returns the path of snapshots/<commit> after validating commit.
func (c *SnapshotCache) SnapshotDir(commit string) (string, error) {
	safe, err := safeCommitHash(commit)
	if err != nil {
		return "", err
	}
	return filepath.Join(c.repoRoot, "snapshots", safe), nil
}

// Lock acquires an exclusive cross-process file lock for this repository.
// On non-Unix platforms it returns an error wrapping [cuda.ErrUnsupported].
func (c *SnapshotCache) Lock(ctx context.Context) (func() error, error) {
	if err := c.ensureRepoDir(); err != nil {
		return nil, err
	}
	lockPath := filepath.Join(c.repoRoot, lockFileName)
	return flockFile(ctx, lockPath)
}

func (c *SnapshotCache) ensureRepoDir() error {
	if info, err := os.Lstat(c.repoRoot); err == nil {
		if info.Mode()&os.ModeSymlink != 0 {
			return fmt.Errorf("%w: symlinked repo dir %s", ErrUnsafePath, c.repoRoot)
		}
		if !info.IsDir() {
			return fmt.Errorf("%w: repo path is not a directory: %s", ErrUnsafePath, c.repoRoot)
		}
	} else if errors.Is(err, fs.ErrNotExist) {
		if err := os.MkdirAll(c.repoRoot, 0o755); err != nil {
			return fmt.Errorf("hfcache: create repo dir: %w", err)
		}
	} else {
		return err
	}
	if !isContained(c.repoRoot, c.cacheRoot) {
		return fmt.Errorf("%w: repo dir escapes cache root", ErrUnsafePath)
	}
	return nil
}

func isContained(path, root string) bool {
	resolved, err := filepath.EvalSymlinks(path)
	if err != nil {
		return false
	}
	rel, err := filepath.Rel(root, resolved)
	if err != nil {
		return false
	}
	if rel == "." {
		return true
	}
	if rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) || filepath.IsAbs(rel) {
		return false
	}
	return true
}

// ensureContainedDir walks parts below base, refusing symlinks at every
// component and verifying final containment within root.
func ensureContainedDir(base, root string, parts []string) (string, error) {
	cur := base
	if info, err := os.Lstat(cur); err == nil {
		if info.Mode()&os.ModeSymlink != 0 {
			return "", fmt.Errorf("%w: symlinked directory %s", ErrUnsafePath, cur)
		}
		if !info.IsDir() {
			return "", fmt.Errorf("%w: not a directory: %s", ErrUnsafePath, cur)
		}
	} else if errors.Is(err, fs.ErrNotExist) {
		if err := os.MkdirAll(cur, 0o755); err != nil {
			return "", err
		}
	} else {
		return "", err
	}
	if !isContained(cur, root) {
		return "", fmt.Errorf("%w: %s escapes cache root", ErrUnsafePath, cur)
	}
	for _, part := range parts {
		cur = filepath.Join(cur, part)
		info, err := os.Lstat(cur)
		if err == nil {
			if info.Mode()&os.ModeSymlink != 0 {
				return "", fmt.Errorf("%w: symlinked directory %s", ErrUnsafePath, cur)
			}
			if !info.IsDir() {
				return "", fmt.Errorf("%w: path component is not a directory: %s", ErrUnsafePath, cur)
			}
			continue
		}
		if !errors.Is(err, fs.ErrNotExist) {
			return "", err
		}
		if err := os.Mkdir(cur, 0o755); err != nil {
			return "", err
		}
	}
	if !isContained(cur, root) {
		return "", fmt.Errorf("%w: %s escapes cache root", ErrUnsafePath, cur)
	}
	return cur, nil
}

// ReadRef reads the commit hash stored at refs/<refName>.
func (c *SnapshotCache) ReadRef(refName string) (string, error) {
	parts, err := safeRelativePath(refName)
	if err != nil {
		return "", err
	}
	refPath := filepath.Join(append([]string{c.repoRoot, "refs"}, parts...)...)
	info, err := os.Lstat(refPath)
	if err != nil {
		return "", err
	}
	if !info.Mode().IsRegular() {
		return "", fmt.Errorf("%w: ref %q is not a regular file", ErrUnsafePath, refName)
	}
	if !isContained(refPath, c.cacheRoot) {
		return "", fmt.Errorf("%w: ref %q escapes cache root", ErrUnsafePath, refName)
	}
	data, err := os.ReadFile(refPath)
	if err != nil {
		return "", err
	}
	return safeCommitHash(strings.TrimSpace(string(data)))
}

// WriteRef atomically points refs/<refName> at commit. It returns an error
// wrapping [ErrRefCollision] if an ancestor or target ref conflicts with the
// requested name (such as "foo" vs "foo/bar").
func (c *SnapshotCache) WriteRef(refName, commit string) error {
	safeCommit, err := safeCommitHash(commit)
	if err != nil {
		return err
	}
	parts, err := safeRelativePath(refName)
	if err != nil {
		return err
	}
	if err := c.ensureRepoDir(); err != nil {
		return err
	}
	refsRoot := filepath.Join(c.repoRoot, "refs")
	if err := rejectRefCollision(refsRoot, parts, refName); err != nil {
		return err
	}
	if existing, err := c.ReadRef(refName); err == nil && existing == safeCommit {
		return nil
	}

	parentDir, err := ensureContainedDir(refsRoot, c.cacheRoot, parts[:len(parts)-1])
	if err != nil {
		return err
	}
	refPath := filepath.Join(parentDir, parts[len(parts)-1])
	return atomicWriteFile(refPath, []byte(safeCommit))
}

func rejectRefCollision(refsRoot string, parts []string, refName string) error {
	ancestor := refsRoot
	for _, part := range parts[:len(parts)-1] {
		ancestor = filepath.Join(ancestor, part)
		if info, err := os.Lstat(ancestor); err == nil && !info.IsDir() {
			return fmt.Errorf("%w: %q needs %s to be a directory", ErrRefCollision, refName, ancestor)
		}
	}
	target := filepath.Join(append([]string{refsRoot}, parts...)...)
	if info, err := os.Lstat(target); err == nil && info.IsDir() && info.Mode()&os.ModeSymlink == 0 {
		return fmt.Errorf("%w: %q is already a directory", ErrRefCollision, refName)
	}
	return nil
}

func (c *SnapshotCache) writeRevisionRef(commit, requestedRevision string) error {
	if requestedRevision == "" {
		return c.WriteRef(defaultMainRef, commit)
	}
	if requestedRevision == commit {
		return nil
	}
	return c.WriteRef(requestedRevision, commit)
}

// HasFiles reports whether snapshots/<commit> exists inside the cache root and
// contains every file in expected at its exact byte size.
func (c *SnapshotCache) HasFiles(commit string, expected map[string]int64) bool {
	snapDir, err := c.SnapshotDir(commit)
	if err != nil {
		return false
	}
	info, err := os.Stat(snapDir)
	if err != nil || !info.IsDir() || !isContained(snapDir, c.cacheRoot) {
		return false
	}
	for rel, wantSize := range expected {
		if wantSize < 0 {
			return false
		}
		parts, err := safeRelativePath(rel)
		if err != nil {
			return false
		}
		p := filepath.Join(append([]string{snapDir}, parts...)...)
		finfo, err := os.Stat(p)
		if err != nil || !finfo.Mode().IsRegular() || finfo.Size() != wantSize {
			return false
		}
		if !isContained(p, c.cacheRoot) {
			return false
		}
	}
	return true
}

func validateMetadataFiles(files map[string]int64) error {
	if len(files) == 0 {
		return errors.New("hfcache: metadata inventory must contain at least one file")
	}
	for rel, size := range files {
		if _, err := safeRelativePath(rel); err != nil {
			return err
		}
		if IsWeightFile(rel) {
			return fmt.Errorf("hfcache: metadata inventory must not contain weight file %q", rel)
		}
		if size < 0 {
			return fmt.Errorf("hfcache: negative file size %d for %q", size, rel)
		}
	}
	return nil
}

// WriteInventory validates files as a non-empty non-weight manifest present in
// snapshots/<commit> and atomically persists .modelexpress-metadata/<commit>.json.
func (c *SnapshotCache) WriteInventory(commit string, files map[string]int64) error {
	safeCommit, err := safeCommitHash(commit)
	if err != nil {
		return err
	}
	if err := validateMetadataFiles(files); err != nil {
		return err
	}
	if !c.HasFiles(safeCommit, files) {
		return fmt.Errorf("hfcache: snapshot %s does not match metadata inventory", safeCommit)
	}
	if err := c.ensureRepoDir(); err != nil {
		return err
	}
	metaDir, err := ensureContainedDir(c.repoRoot, c.cacheRoot, []string{metadataInventoryDir})
	if err != nil {
		return err
	}
	invPath := filepath.Join(metaDir, safeCommit+".json")
	if info, lerr := os.Lstat(invPath); lerr == nil {
		if !info.Mode().IsRegular() {
			return fmt.Errorf("%w: metadata inventory is not a regular file: %s", ErrUnsafePath, invPath)
		}
	} else if !errors.Is(lerr, fs.ErrNotExist) {
		return lerr
	}

	payload, err := json.Marshal(metadataInventoryRecord{
		Version: metadataInventoryVer,
		Repo:    c.repoID,
		Commit:  safeCommit,
		Files:   files,
	})
	if err != nil {
		return err
	}
	return atomicWriteFile(invPath, payload)
}

// ReadyMetadata returns the snapshot directory for commit and true if commit
// is a 40-hex SHA, its .modelexpress-metadata/<commit>.json sidecar is valid,
// and every listed file is still present at its recorded size.
func (c *SnapshotCache) ReadyMetadata(commit string) (string, bool) {
	if !isCommitHash(commit) {
		return "", false
	}
	if info, err := os.Lstat(c.repoRoot); err != nil || info.Mode()&os.ModeSymlink != 0 {
		return "", false
	}
	metaDir := filepath.Join(c.repoRoot, metadataInventoryDir)
	if info, err := os.Lstat(metaDir); err != nil || info.Mode()&os.ModeSymlink != 0 {
		return "", false
	}
	invPath := filepath.Join(metaDir, commit+".json")
	info, err := os.Lstat(invPath)
	if err != nil || !info.Mode().IsRegular() || !isContained(invPath, c.cacheRoot) {
		return "", false
	}
	data, err := os.ReadFile(invPath)
	if err != nil {
		return "", false
	}
	var rec metadataInventoryRecord
	if err := json.Unmarshal(data, &rec); err != nil {
		return "", false
	}
	if rec.Version != metadataInventoryVer || rec.Repo != c.repoID || rec.Commit != commit {
		return "", false
	}
	if err := validateMetadataFiles(rec.Files); err != nil {
		return "", false
	}
	if !c.HasFiles(commit, rec.Files) {
		return "", false
	}
	return filepath.Join(c.repoRoot, "snapshots", commit), true
}

// Stage collects files in a temporary directory under the repository root and
// publishes them atomically into snapshots/<commit>. Callers should defer
// [Stage.Discard] after [SnapshotCache.BeginStage].
type Stage struct {
	cache  *SnapshotCache
	dir    string
	unlock func() error
	done   bool
}

// BeginStage acquires the repository lock and creates a temporary staging
// directory under the repository root.
func (c *SnapshotCache) BeginStage(ctx context.Context) (*Stage, error) {
	unlock, err := c.Lock(ctx)
	if err != nil {
		return nil, err
	}
	stagingDir, err := os.MkdirTemp(c.repoRoot, stagingDirPrefix+"*")
	if err != nil {
		_ = unlock()
		return nil, fmt.Errorf("hfcache: create staging dir: %w", err)
	}
	return &Stage{
		cache:  c,
		dir:    stagingDir,
		unlock: unlock,
	}, nil
}

// WriteFile writes r to relPath inside the staging directory, enforcing path
// containment and symlink-escape guards.
func (s *Stage) WriteFile(relPath string, r io.Reader) (int64, error) {
	if s.done {
		return 0, errors.New("hfcache: stage already closed")
	}
	if r == nil {
		return 0, errors.New("hfcache: nil reader")
	}
	parts, err := safeRelativePath(relPath)
	if err != nil {
		return 0, err
	}
	parent, err := ensureContainedDir(s.dir, s.cache.cacheRoot, parts[:len(parts)-1])
	if err != nil {
		return 0, err
	}
	target := filepath.Join(parent, parts[len(parts)-1])
	f, err := os.OpenFile(target, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o644)
	if err != nil {
		return 0, fmt.Errorf("hfcache: create staged file %q: %w", relPath, err)
	}
	n, cerr := io.Copy(f, r)
	var serr error
	if cerr == nil {
		serr = f.Sync()
	}
	closeErr := f.Close()
	if err := errors.Join(cerr, serr, closeErr); err != nil {
		_ = os.Remove(target)
		return n, fmt.Errorf("hfcache: write staged file %q: %w", relPath, err)
	}
	return n, nil
}

// Publish atomically publishes the staged files into snapshots/<commit> (or
// merges them into an existing commit directory so pre-existing weight files
// are preserved), updates the requested revision ref, and releases the lock.
func (s *Stage) Publish(commit, requestedRevision string, expected map[string]int64) (string, error) {
	if s.done {
		return "", errors.New("hfcache: stage already closed")
	}
	safeCommit, err := safeCommitHash(commit)
	if err != nil {
		return "", err
	}
	snapshotsRoot, err := ensureContainedDir(s.cache.repoRoot, s.cache.cacheRoot, []string{"snapshots"})
	if err != nil {
		return "", err
	}
	snapDir := filepath.Join(snapshotsRoot, safeCommit)

	// If the snapshot already has every expected file, discard the staged copy
	// and ensure the ref is recorded.
	if len(expected) > 0 && s.cache.HasFiles(safeCommit, expected) {
		if err := s.cache.writeRevisionRef(safeCommit, requestedRevision); err != nil {
			return "", err
		}
		_ = os.RemoveAll(s.dir)
		s.done = true
		return snapDir, s.unlock()
	}

	// Verify expected files exist in staging (or in the existing snapshot dir
	// when merging) at their exact sizes before publishing.
	if len(expected) > 0 {
		if err := s.verifyExpected(snapDir, expected); err != nil {
			return "", err
		}
	}

	info, lerr := os.Lstat(snapDir)
	switch {
	case lerr == nil && info.IsDir() && info.Mode()&os.ModeSymlink == 0:
		if err := s.mergeInto(snapDir); err != nil {
			return "", err
		}
		if err := s.cache.writeRevisionRef(safeCommit, requestedRevision); err != nil {
			return "", err
		}
		s.done = true
		return snapDir, s.unlock()

	case lerr == nil || errors.Is(lerr, fs.ErrNotExist):
		var stalePath string
		if lerr == nil {
			staleDir, err := os.MkdirTemp(s.cache.repoRoot, staleDirPrefix+"*")
			if err != nil {
				return "", err
			}
			_ = os.Remove(staleDir)
			stalePath = staleDir
			if err := os.Rename(snapDir, stalePath); err != nil {
				return "", err
			}
		}
		if err := os.Rename(s.dir, snapDir); err != nil {
			if stalePath != "" {
				_ = os.Rename(stalePath, snapDir)
			}
			return "", fmt.Errorf("hfcache: publish snapshot: %w", err)
		}
		_ = fsyncDir(snapshotsRoot)
		if err := s.cache.writeRevisionRef(safeCommit, requestedRevision); err != nil {
			return "", err
		}
		if stalePath != "" {
			_ = os.RemoveAll(stalePath)
		}
		s.done = true
		return snapDir, s.unlock()

	default:
		return "", lerr
	}
}

func (s *Stage) verifyExpected(existingSnapDir string, expected map[string]int64) error {
	for rel, wantSize := range expected {
		if wantSize < 0 {
			return fmt.Errorf("hfcache: negative expected size %d for %q", wantSize, rel)
		}
		parts, err := safeRelativePath(rel)
		if err != nil {
			return err
		}
		stagedPath := filepath.Join(append([]string{s.dir}, parts...)...)
		if info, err := os.Stat(stagedPath); err == nil && info.Mode().IsRegular() && info.Size() == wantSize {
			continue
		}
		if existingSnapDir != "" {
			existPath := filepath.Join(append([]string{existingSnapDir}, parts...)...)
			if info, err := os.Stat(existPath); err == nil && info.Mode().IsRegular() && info.Size() == wantSize && isContained(existPath, s.cache.cacheRoot) {
				continue
			}
		}
		return fmt.Errorf("hfcache: staged file %q missing or size mismatch (want %d)", rel, wantSize)
	}
	return nil
}

func (s *Stage) mergeInto(snapDir string) error {
	var files []string
	err := filepath.WalkDir(s.dir, func(p string, d fs.DirEntry, werr error) error {
		if werr != nil {
			return werr
		}
		if d.IsDir() {
			return nil
		}
		rel, err := filepath.Rel(s.dir, p)
		if err != nil {
			return err
		}
		files = append(files, filepath.ToSlash(rel))
		return nil
	})
	if err != nil {
		return err
	}
	sort.Strings(files)

	touched := make(map[string]struct{})
	for _, rel := range files {
		parts, err := safeRelativePath(rel)
		if err != nil {
			return err
		}
		parent, err := ensureContainedDir(snapDir, s.cache.cacheRoot, parts[:len(parts)-1])
		if err != nil {
			return err
		}
		src := filepath.Join(append([]string{s.dir}, parts...)...)
		dst := filepath.Join(parent, parts[len(parts)-1])
		if err := os.Rename(src, dst); err != nil {
			return fmt.Errorf("hfcache: merge %q into snapshot: %w", rel, err)
		}
		touched[parent] = struct{}{}
	}
	for dir := range touched {
		_ = fsyncDir(dir)
	}
	_ = os.RemoveAll(s.dir)
	return nil
}

// Discard removes the staging directory if unpublished and releases the lock.
// Calling Discard after Publish or a prior Discard is a no-op.
func (s *Stage) Discard() error {
	if s.done {
		return nil
	}
	s.done = true
	rerr := os.RemoveAll(s.dir)
	uerr := s.unlock()
	return errors.Join(rerr, uerr)
}

// Patch adds or replaces files inside an already-published snapshot one atomic
// rename at a time, retaining backups until [Patch.Commit] so [Patch.Rollback]
// restores prior state. Callers should defer [Patch.Rollback] after
// [SnapshotCache.BeginPatch].
type Patch struct {
	cache     *SnapshotCache
	snapDir   string
	unlock    func() error
	published []string
	backups   map[string]string
	done      bool
}

// BeginPatch acquires the repository lock and prepares a transactional patch
// against snapshots/<commit>.
func (c *SnapshotCache) BeginPatch(ctx context.Context, commit string) (*Patch, error) {
	snapDir, err := c.SnapshotDir(commit)
	if err != nil {
		return nil, err
	}
	unlock, err := c.Lock(ctx)
	if err != nil {
		return nil, err
	}
	info, err := os.Lstat(snapDir)
	if err != nil {
		_ = unlock()
		return nil, fmt.Errorf("hfcache: snapshot %s: %w", commit, err)
	}
	if info.Mode()&os.ModeSymlink != 0 || !info.IsDir() || !isContained(snapDir, c.cacheRoot) {
		_ = unlock()
		return nil, fmt.Errorf("%w: invalid snapshot directory %s", ErrUnsafePath, snapDir)
	}
	return &Patch{
		cache:   c,
		snapDir: snapDir,
		unlock:  unlock,
		backups: make(map[string]string),
	}, nil
}

// WriteFile atomically writes r into relPath inside the snapshot, backing up
// any pre-existing file so [Patch.Rollback] can restore it byte-for-byte.
func (p *Patch) WriteFile(relPath string, r io.Reader) (int64, error) {
	if p.done {
		return 0, errors.New("hfcache: patch already closed")
	}
	if r == nil {
		return 0, errors.New("hfcache: nil reader")
	}
	parts, err := safeRelativePath(relPath)
	if err != nil {
		return 0, err
	}
	parent, err := ensureContainedDir(p.snapDir, p.cache.cacheRoot, parts[:len(parts)-1])
	if err != nil {
		return 0, err
	}
	target := filepath.Join(parent, parts[len(parts)-1])
	if info, lerr := os.Lstat(target); lerr == nil && info.IsDir() && info.Mode()&os.ModeSymlink == 0 {
		return 0, fmt.Errorf("%w: target %q is a directory", ErrUnsafePath, relPath)
	}

	tmp, err := os.CreateTemp(parent, tempFilePrefix+"*")
	if err != nil {
		return 0, fmt.Errorf("hfcache: create patch temp file: %w", err)
	}
	tmpPath := tmp.Name()
	n, cerr := io.Copy(tmp, r)
	var serr error
	if cerr == nil {
		serr = tmp.Sync()
	}
	closeErr := tmp.Close()
	if err := errors.Join(cerr, serr, closeErr); err != nil {
		_ = os.Remove(tmpPath)
		return n, fmt.Errorf("hfcache: write patch file %q: %w", relPath, err)
	}

	createdBackup := ""
	if _, alreadyBackedUp := p.backups[target]; !alreadyBackedUp {
		if _, lerr := os.Lstat(target); lerr == nil {
			bfile, berr := os.CreateTemp(parent, backupFilePrefix+"*")
			if berr != nil {
				_ = os.Remove(tmpPath)
				return n, berr
			}
			bpath := bfile.Name()
			_ = bfile.Close()
			_ = os.Remove(bpath)
			if err := os.Rename(target, bpath); err != nil {
				_ = os.Remove(tmpPath)
				return n, err
			}
			p.backups[target] = bpath
			createdBackup = bpath
		}
	}

	if err := os.Rename(tmpPath, target); err != nil {
		_ = os.Remove(tmpPath)
		if createdBackup != "" {
			_ = os.Rename(createdBackup, target)
			delete(p.backups, target)
		}
		return n, fmt.Errorf("hfcache: install patch file %q: %w", relPath, err)
	}
	_ = fsyncDir(parent)
	p.published = append(p.published, target)
	return n, nil
}

// Commit finalizes the patch, removing all backup files and releasing the lock.
func (p *Patch) Commit() error {
	if p.done {
		return nil
	}
	p.done = true
	touched := make(map[string]struct{})
	var errs []error
	for _, backup := range p.backups {
		if err := os.Remove(backup); err != nil && !errors.Is(err, fs.ErrNotExist) {
			errs = append(errs, err)
		}
		touched[filepath.Dir(backup)] = struct{}{}
	}
	p.backups = nil
	p.published = nil
	for dir := range touched {
		_ = fsyncDir(dir)
	}
	errs = append(errs, p.unlock())
	return errors.Join(errs...)
}

// Rollback undoes all writes made by this patch in reverse order, restoring
// any overwritten files from their backups, and releases the lock. Calling
// Rollback after Commit or a prior Rollback is a no-op.
func (p *Patch) Rollback() error {
	if p.done {
		return nil
	}
	p.done = true
	touched := make(map[string]struct{})
	var errs []error
	for i := len(p.published) - 1; i >= 0; i-- {
		target := p.published[i]
		if err := os.Remove(target); err != nil && !errors.Is(err, fs.ErrNotExist) {
			errs = append(errs, err)
		}
		if backup, ok := p.backups[target]; ok {
			if err := os.Rename(backup, target); err != nil {
				errs = append(errs, err)
			}
			delete(p.backups, target)
		}
		touched[filepath.Dir(target)] = struct{}{}
	}
	for target, backup := range p.backups {
		if _, err := os.Lstat(target); errors.Is(err, fs.ErrNotExist) {
			if rerr := os.Rename(backup, target); rerr != nil {
				errs = append(errs, rerr)
			}
		} else {
			_ = os.Remove(backup)
		}
		touched[filepath.Dir(target)] = struct{}{}
	}
	p.backups = nil
	p.published = nil
	for dir := range touched {
		_ = fsyncDir(dir)
	}
	errs = append(errs, p.unlock())
	return errors.Join(errs...)
}

// DeleteRevision deletes the snapshot for revision (a ref name or commit hash),
// removes stale refs pointing at that commit, and either removes the entire
// repository directory (when no snapshots remain) or reclaims only blobs under
// blobs/ that are no longer referenced by any surviving snapshot symlink.
func (c *SnapshotCache) DeleteRevision(ctx context.Context, revision string) (int, error) {
	if revision == "" {
		return 0, fmt.Errorf("%w: empty revision", ErrUnsafePath)
	}
	unlock, err := c.Lock(ctx)
	if err != nil {
		return 0, err
	}
	defer func() { _ = unlock() }()

	commit := revision
	if refCommit, rerr := c.ReadRef(revision); rerr == nil {
		commit = refCommit
	} else {
		safe, cerr := safeCommitHash(revision)
		if cerr != nil {
			return 0, cerr
		}
		commit = safe
	}

	snapDir := filepath.Join(c.repoRoot, "snapshots", commit)
	if err := os.RemoveAll(snapDir); err != nil {
		return 0, fmt.Errorf("hfcache: remove snapshot %s: %w", commit, err)
	}
	_ = os.Remove(filepath.Join(c.repoRoot, metadataInventoryDir, commit+".json"))

	// Remove refs pointing to the deleted commit.
	refsDir := filepath.Join(c.repoRoot, "refs")
	_ = filepath.WalkDir(refsDir, func(p string, d fs.DirEntry, werr error) error {
		if werr != nil || d.IsDir() || d.Type()&os.ModeSymlink != 0 {
			return nil
		}
		data, rerr := os.ReadFile(p)
		if rerr == nil && strings.TrimSpace(string(data)) == commit {
			_ = os.Remove(p)
		}
		return nil
	})

	snapshotsDir := filepath.Join(c.repoRoot, "snapshots")
	entries, err := os.ReadDir(snapshotsDir)
	if err == nil && len(entries) == 0 {
		// Release lock before removing the repo directory containing the lock file.
		_ = unlock()
		if rerr := os.RemoveAll(c.repoRoot); rerr != nil {
			return 0, fmt.Errorf("hfcache: remove empty repo dir: %w", rerr)
		}
		return 0, nil
	}

	reclaimed, err := c.reclaimUnreferencedBlobs()
	return reclaimed, err
}

func (c *SnapshotCache) reclaimUnreferencedBlobs() (int, error) {
	blobsDir := filepath.Join(c.repoRoot, "blobs")
	blobEntries, err := os.ReadDir(blobsDir)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return 0, nil
		}
		return 0, err
	}

	snapshotsDir := filepath.Join(c.repoRoot, "snapshots")
	referenced := make(map[string]struct{})
	err = filepath.WalkDir(snapshotsDir, func(p string, d fs.DirEntry, werr error) error {
		if werr != nil {
			return werr
		}
		if d.IsDir() {
			return nil
		}
		if target, rerr := filepath.EvalSymlinks(p); rerr == nil {
			referenced[target] = struct{}{}
		}
		return nil
	})
	if err != nil {
		// Conservative: if any surviving snapshot cannot be walked, keep all blobs.
		return 0, nil
	}

	reclaimed := 0
	for _, entry := range blobEntries {
		if entry.IsDir() {
			continue
		}
		blobPath := filepath.Join(blobsDir, entry.Name())
		canonical, rerr := filepath.EvalSymlinks(blobPath)
		if rerr != nil {
			continue
		}
		if _, ok := referenced[canonical]; !ok {
			if err := os.Remove(blobPath); err == nil {
				reclaimed++
			}
		}
	}
	return reclaimed, nil
}

func atomicWriteFile(dst string, data []byte) error {
	parent := filepath.Dir(dst)
	tmp, err := os.CreateTemp(parent, tempFilePrefix+"*")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	_, werr := tmp.Write(data)
	var serr error
	if werr == nil {
		serr = tmp.Sync()
	}
	cerr := tmp.Close()
	if err := errors.Join(werr, serr, cerr); err != nil {
		_ = os.Remove(tmpPath)
		return err
	}
	if err := os.Rename(tmpPath, dst); err != nil {
		_ = os.Remove(tmpPath)
		return err
	}
	_ = fsyncDir(parent)
	return nil
}
