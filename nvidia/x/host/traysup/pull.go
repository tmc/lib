package traysup

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
)

// DefaultMaxPullBytes is the default maximum artifact size accepted by /pull.
const DefaultMaxPullBytes int64 = 64 << 20 // 64 MiB

var (
	// ErrPullPathDenied indicates that a /pull destination escaped the allowlisted roots.
	ErrPullPathDenied = errors.New("pull destination outside allowlisted directories")
	// ErrPullTooLarge indicates that a /pull payload exceeded MaxPullBytes.
	ErrPullTooLarge = errors.New("pull artifact exceeds size cap")
	// ErrDigestMismatch indicates that a /pull payload's SHA-256 did not match the request.
	ErrDigestMismatch = errors.New("pull artifact sha256 mismatch")
)

// PullRequest describes an artifact to fetch into an allowlisted directory.
type PullRequest struct {
	URL        string `json:"url"`
	DestRoot   string `json:"dest_root,omitempty"`
	Dest       string `json:"dest"`
	SHA256     string `json:"sha256"`
	Executable bool   `json:"executable,omitempty"`
}

// PullResult reports the verified destination path, byte size, and SHA-256 digest.
type PullResult struct {
	Path   string `json:"path"`
	Bytes  int64  `json:"bytes"`
	SHA256 string `json:"sha256"`
}

func normalizeSHA256Hex(raw string) (string, error) {
	s := strings.ToLower(strings.TrimSpace(raw))
	s = strings.TrimPrefix(s, "sha256:")
	if len(s) != 64 {
		return "", fmt.Errorf("invalid sha256 digest length %d (want 64 hex chars)", len(s))
	}
	if _, err := hex.DecodeString(s); err != nil {
		return "", fmt.Errorf("invalid sha256 digest: %w", err)
	}
	return s, nil
}

// resolveAllowlistedPath validates dest against allowRoots, rejecting empty
// paths, absolute paths, ".." traversal, and symlink escapes.
func resolveAllowlistedPath(allowRoots []string, requestedRoot, dest string) (string, error) {
	if len(allowRoots) == 0 {
		return "", fmt.Errorf("%w: no allowlisted pull directories configured", ErrPullPathDenied)
	}
	if strings.TrimSpace(dest) == "" || strings.ContainsRune(dest, 0) {
		return "", fmt.Errorf("%w: empty or invalid destination path", ErrPullPathDenied)
	}
	if filepath.IsAbs(dest) || strings.HasPrefix(dest, "/") || strings.HasPrefix(dest, `\`) {
		return "", fmt.Errorf("%w: absolute destination path %q rejected", ErrPullPathDenied, dest)
	}
	// Reject any ".." segment before cleaning so traversal is never silently normalized.
	for _, seg := range strings.FieldsFunc(filepath.ToSlash(dest), func(r rune) bool { return r == '/' }) {
		if seg == ".." {
			return "", fmt.Errorf("%w: path traversal segment in %q", ErrPullPathDenied, dest)
		}
	}

	// Pick the allowlisted root.
	var chosenRoot string
	if strings.TrimSpace(requestedRoot) == "" {
		chosenRoot = allowRoots[0]
	} else {
		reqClean := filepath.Clean(requestedRoot)
		for _, r := range allowRoots {
			if filepath.Clean(r) == reqClean || filepath.Base(filepath.Clean(r)) == reqClean {
				chosenRoot = r
				break
			}
		}
		if chosenRoot == "" {
			return "", fmt.Errorf("%w: root %q is not allowlisted", ErrPullPathDenied, requestedRoot)
		}
	}

	rootAbs, err := filepath.Abs(chosenRoot)
	if err != nil {
		return "", fmt.Errorf("%w: abs root: %v", ErrPullPathDenied, err)
	}
	if err := os.MkdirAll(rootAbs, 0o755); err != nil {
		return "", fmt.Errorf("create pull root: %w", err)
	}
	rootReal, err := filepath.EvalSymlinks(rootAbs)
	if err != nil {
		return "", fmt.Errorf("%w: eval root symlinks: %v", ErrPullPathDenied, err)
	}

	joined := filepath.Join(rootReal, filepath.FromSlash(dest))
	rel, err := filepath.Rel(rootReal, joined)
	if err != nil || rel == "." || rel == ".." || strings.HasPrefix(rel, ".."+string(os.PathSeparator)) {
		return "", fmt.Errorf("%w: destination %q escapes root", ErrPullPathDenied, dest)
	}

	// Walk every existing path prefix from rootReal down to joined and verify no
	// symlink escapes rootReal.
	parts := strings.Split(rel, string(os.PathSeparator))
	cur := rootReal
	for i, part := range parts {
		cur = filepath.Join(cur, part)
		fi, err := os.Lstat(cur)
		if errors.Is(err, os.ErrNotExist) {
			break
		}
		if err != nil {
			return "", fmt.Errorf("%w: stat %s: %v", ErrPullPathDenied, cur, err)
		}
		// Never overwrite a symlink target directly.
		if i == len(parts)-1 && fi.Mode()&os.ModeSymlink != 0 {
			return "", fmt.Errorf("%w: destination %q is a symlink", ErrPullPathDenied, dest)
		}
		resolved, err := filepath.EvalSymlinks(cur)
		if err != nil {
			return "", fmt.Errorf("%w: symlink resolution failed for %q", ErrPullPathDenied, dest)
		}
		checkRel, err := filepath.Rel(rootReal, resolved)
		if err != nil || checkRel == ".." || strings.HasPrefix(checkRel, ".."+string(os.PathSeparator)) {
			return "", fmt.Errorf("%w: symlink escape detected in %q", ErrPullPathDenied, dest)
		}
	}
	return joined, nil
}

// Pull downloads req.URL into an allowlisted directory, verifies its SHA-256
// digest and size cap, and atomically renames it into place. On any failure, no
// partial file is left behind.
func (s *Supervisor) Pull(ctx context.Context, req PullRequest) (PullResult, error) {
	wantHex, err := normalizeSHA256Hex(req.SHA256)
	if err != nil {
		return PullResult{}, err
	}
	if strings.TrimSpace(req.URL) == "" {
		return PullResult{}, errors.New("pull: empty url")
	}

	finalPath, err := resolveAllowlistedPath(s.cfg.AllowPullDirs, req.DestRoot, req.Dest)
	if err != nil {
		return PullResult{}, err
	}

	src, err := s.openPullSource(ctx, req.URL)
	if err != nil {
		return PullResult{}, err
	}
	defer src.Close()

	destDir := filepath.Dir(finalPath)
	if err := os.MkdirAll(destDir, 0o755); err != nil {
		return PullResult{}, fmt.Errorf("pull: mkdir %s: %w", destDir, err)
	}
	// Re-verify destDir after MkdirAll to close any symlink race.
	rootReal, _ := filepath.EvalSymlinks(destDir)
	if rootReal != "" {
		if _, err := resolveAllowlistedPath(s.cfg.AllowPullDirs, req.DestRoot, req.Dest); err != nil {
			return PullResult{}, err
		}
	}

	tmp, err := os.CreateTemp(destDir, ".traysup-pull-*")
	if err != nil {
		return PullResult{}, fmt.Errorf("pull: create temp: %w", err)
	}
	tmpPath := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()

	maxBytes := s.cfg.MaxPullBytes
	if maxBytes <= 0 {
		maxBytes = DefaultMaxPullBytes
	}
	h := sha256.New()
	limited := io.LimitReader(src, maxBytes+1)
	n, err := io.Copy(io.MultiWriter(tmp, h), limited)
	if err != nil {
		_ = tmp.Close()
		return PullResult{}, fmt.Errorf("pull: read body: %w", err)
	}
	if n > maxBytes {
		_ = tmp.Close()
		return PullResult{}, fmt.Errorf("%w: limit is %d bytes", ErrPullTooLarge, maxBytes)
	}

	gotHex := hex.EncodeToString(h.Sum(nil))
	if gotHex != wantHex {
		_ = tmp.Close()
		return PullResult{}, fmt.Errorf("%w: got %s, want %s", ErrDigestMismatch, gotHex, wantHex)
	}

	mode := os.FileMode(0o644)
	if req.Executable {
		mode = 0o755
	}
	if err := tmp.Chmod(mode); err != nil {
		_ = tmp.Close()
		return PullResult{}, fmt.Errorf("pull: chmod: %w", err)
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return PullResult{}, fmt.Errorf("pull: sync: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return PullResult{}, fmt.Errorf("pull: close: %w", err)
	}
	if err := os.Rename(tmpPath, finalPath); err != nil {
		return PullResult{}, fmt.Errorf("pull: rename: %w", err)
	}
	cleanup = false

	return PullResult{
		Path:   finalPath,
		Bytes:  n,
		SHA256: gotHex,
	}, nil
}

func (s *Supervisor) openPullSource(ctx context.Context, rawURL string) (io.ReadCloser, error) {
	if strings.HasPrefix(rawURL, "http://") || strings.HasPrefix(rawURL, "https://") {
		client := s.cfg.HTTPClient
		if client == nil {
			client = http.DefaultClient
		}
		httpReq, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
		if err != nil {
			return nil, fmt.Errorf("pull: request: %w", err)
		}
		resp, err := client.Do(httpReq)
		if err != nil {
			return nil, fmt.Errorf("pull: fetch: %w", err)
		}
		if resp.StatusCode != http.StatusOK {
			_ = resp.Body.Close()
			return nil, fmt.Errorf("pull: upstream status %d", resp.StatusCode)
		}
		return resp.Body, nil
	}
	if p, ok := strings.CutPrefix(rawURL, "file://"); ok {
		return os.Open(p)
	}
	return os.Open(rawURL)
}
