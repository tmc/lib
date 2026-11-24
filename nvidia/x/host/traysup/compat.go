package traysup

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

// Supported CUDA forward-compatibility modes.
const (
	CUDACompatBase = "base"
	CUDACompat134  = "13.4"
	CUDACompat135  = "13.5"
)

// ErrCUDACompatMismatch indicates that the libcuda.so library mapped into a
// worker process does not match the requested cuda_compat mode.
var ErrCUDACompatMismatch = errors.New("loaded libcuda.so does not match requested cuda_compat")

// CUDAProvenance records the requested cuda_compat mode and the libcuda.so
// paths actually observed in the worker's /proc/<pid>/maps.
type CUDAProvenance struct {
	Requested      string   `json:"requested"`
	CompatDir      string   `json:"compat_dir,omitempty"`
	MappedLibCUDA  []string `json:"mapped_libcuda,omitempty"`
	Verified       bool     `json:"verified"`
	MismatchReason string   `json:"mismatch_reason,omitempty"`
	CheckedAt      string   `json:"checked_at,omitempty"`
}

// NormalizeCUDACompat validates and normalizes raw to "base", "13.4", or "13.5".
// An empty string normalizes to "base".
func NormalizeCUDACompat(raw string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", CUDACompatBase:
		return CUDACompatBase, nil
	case CUDACompat134:
		return CUDACompat134, nil
	case CUDACompat135:
		return CUDACompat135, nil
	default:
		return "", fmt.Errorf("unsupported cuda_compat %q (want base, 13.4, or 13.5)", raw)
	}
}

// ResolveCUDACompatDir locates the forward-compat library directory containing
// libcuda.so.1 for mode ("13.4" or "13.5") under searchRoots.
// For "base", it returns ("", nil).
func ResolveCUDACompatDir(mode string, searchRoots []string) (string, error) {
	norm, err := NormalizeCUDACompat(mode)
	if err != nil {
		return "", err
	}
	if norm == CUDACompatBase {
		return "", nil
	}
	var tried []string
	for _, root := range searchRoots {
		if strings.TrimSpace(root) == "" {
			continue
		}
		for _, cand := range []string{
			filepath.Join(root, norm),
			filepath.Join(root, "cuda-compat", norm),
		} {
			tried = append(tried, cand)
			st, err := os.Stat(filepath.Join(cand, "libcuda.so.1"))
			if err == nil && !st.IsDir() {
				abs, err := filepath.Abs(cand)
				if err == nil {
					return abs, nil
				}
				return filepath.Clean(cand), nil
			}
		}
	}
	return "", fmt.Errorf("cuda_compat %q not found (looked for libcuda.so.1 in %v)", norm, tried)
}

// ApplyCUDACompatEnv returns a copy of env with compatDir prepended to
// LD_LIBRARY_PATH. It never mutates the caller's slice or the current process
// environment.
func ApplyCUDACompatEnv(env []string, compatDir string) []string {
	out := make([]string, 0, len(env)+1)
	if compatDir == "" {
		out = append(out, env...)
		return out
	}
	found := false
	for _, kv := range env {
		if val, ok := strings.CutPrefix(kv, "LD_LIBRARY_PATH="); ok {
			found = true
			if val == "" {
				out = append(out, "LD_LIBRARY_PATH="+compatDir)
			} else {
				out = append(out, "LD_LIBRARY_PATH="+compatDir+string(os.PathListSeparator)+val)
			}
		} else {
			out = append(out, kv)
		}
	}
	if !found {
		out = append(out, "LD_LIBRARY_PATH="+compatDir)
	}
	return out
}

// ParseProcMapsLibCUDA parses Linux /proc/<pid>/maps lines from r and returns
// the unique sorted file paths whose base name contains "libcuda.so".
func ParseProcMapsLibCUDA(r io.Reader) []string {
	seen := make(map[string]struct{})
	sc := bufio.NewScanner(r)
	for sc.Scan() {
		fields := strings.Fields(sc.Text())
		if len(fields) < 6 {
			continue
		}
		// Path begins at field index 5; join remaining fields in case of spaces,
		// and strip trailing " (deleted)" marker if present.
		p := strings.Join(fields[5:], " ")
		p = strings.TrimSuffix(p, " (deleted)")
		if strings.Contains(filepath.Base(p), "libcuda.so") {
			seen[p] = struct{}{}
		}
	}
	out := make([]string, 0, len(seen))
	for p := range seen {
		out = append(out, p)
	}
	sort.Strings(out)
	return out
}

// CheckLoadedLibCUDA parses mapsPath (typically /proc/<pid>/maps) and verifies
// that all mapped libcuda.so paths match requestedMode and compatDir.
func CheckLoadedLibCUDA(mapsPath, requestedMode, compatDir string) (CUDAProvenance, error) {
	f, err := os.Open(mapsPath)
	if err != nil {
		prov := CUDAProvenance{
			Requested:      requestedMode,
			CompatDir:      compatDir,
			Verified:       false,
			MismatchReason: fmt.Sprintf("read %s: %v", mapsPath, err),
			CheckedAt:      time.Now().UTC().Format(time.RFC3339Nano),
		}
		return prov, fmt.Errorf("check loaded libcuda: %w", err)
	}
	defer f.Close()
	return CheckLoadedLibCUDAFromReader(f, requestedMode, compatDir)
}

// CheckLoadedLibCUDAFromReader parses /proc/<pid>/maps content from r and
// verifies that all mapped libcuda.so paths match requestedMode and compatDir.
func CheckLoadedLibCUDAFromReader(r io.Reader, requestedMode, compatDir string) (CUDAProvenance, error) {
	norm, err := NormalizeCUDACompat(requestedMode)
	if err != nil {
		return CUDAProvenance{
			Requested:      requestedMode,
			CompatDir:      compatDir,
			Verified:       false,
			MismatchReason: err.Error(),
			CheckedAt:      time.Now().UTC().Format(time.RFC3339Nano),
		}, err
	}
	mapped := ParseProcMapsLibCUDA(r)
	prov := CUDAProvenance{
		Requested:     norm,
		CompatDir:     compatDir,
		MappedLibCUDA: mapped,
		CheckedAt:     time.Now().UTC().Format(time.RFC3339Nano),
	}

	if norm == CUDACompatBase {
		for _, p := range mapped {
			if strings.Contains(filepath.ToSlash(p), "/cuda-compat/") {
				prov.Verified = false
				prov.MismatchReason = fmt.Sprintf("requested base cuda_compat, but compat library mapped: %s", p)
				return prov, fmt.Errorf("%w: %s", ErrCUDACompatMismatch, prov.MismatchReason)
			}
		}
		prov.Verified = true
		return prov, nil
	}

	if strings.TrimSpace(compatDir) == "" {
		prov.Verified = false
		prov.MismatchReason = fmt.Sprintf("requested cuda_compat=%s with empty compat_dir", norm)
		return prov, fmt.Errorf("%w: %s", ErrCUDACompatMismatch, prov.MismatchReason)
	}
	if len(mapped) == 0 {
		prov.Verified = false
		prov.MismatchReason = fmt.Sprintf("requested cuda_compat=%s, but no libcuda.so found in maps", norm)
		return prov, fmt.Errorf("%w: %s", ErrCUDACompatMismatch, prov.MismatchReason)
	}
	cleanCompat := filepath.Clean(compatDir) + string(os.PathSeparator)
	for _, p := range mapped {
		if !strings.HasPrefix(filepath.Clean(p), cleanCompat) {
			prov.Verified = false
			prov.MismatchReason = fmt.Sprintf("requested cuda_compat=%s (%s), but unexpected libcuda mapped: %s", norm, compatDir, p)
			return prov, fmt.Errorf("%w: %s", ErrCUDACompatMismatch, prov.MismatchReason)
		}
	}
	prov.Verified = true
	return prov, nil
}
