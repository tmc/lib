package cudacompilecheck

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/internal/cudatool"
)

// ErrNoToolchain is returned when a compilation is not in the cache and
// no nvcc can be found to run it.
var ErrNoToolchain = errors.New("cudacompilecheck: no nvcc")

// A Result is the output of compiling a TU.
type Result struct {
	Toolkit string         `json:"toolkit"` // nvcc's release line
	Arch    string         `json:"arch"`
	Flags   []string       `json:"flags,omitempty"`
	Source  string         `json:"source_sha256"`        // of the compiled text, probes included
	PTXAS   []byte         `json:"-"`                    // nvcc and ptxas -v output
	SASS    []byte         `json:"-"`                    // nvdisasm -c output
	Text    map[string]int `json:"text_bytes,omitempty"` // machine code bytes per function (TextBytes)
	Elapsed time.Duration  `json:"elapsed_ns"`           // nvcc wall-clock time

	// Cached reports whether the result was read from the cache.
	Cached bool `json:"-"`
}

// cacheEntry is a Result as the cache stores it, with its output as text.
type cacheEntry struct {
	Result
	PTXAS string `json:"ptxas"`
	SASS  string `json:"sass"`
}

// A Toolchain compiles TUs with nvcc, ptxas and nvdisasm, through a
// census cache.
//
// The cache is a directory of JSON files named by a digest of the toolkit,
// the target, the flags and the compiled text. A recorded cache in testdata
// lets a host without CUDA check budgets against real compiler output; a
// cache miss there is an error wrapping [ErrNoToolchain], not a skip.
type Toolchain struct {
	// NVCC is the nvcc to run. Empty means a toolkit install or PATH, as
	// cudatool.LookTool resolves it. ptxas and nvdisasm are taken from
	// the same directory.
	NVCC string

	// Toolkit identifies the toolkit, as nvcc --version's release line.
	// Empty means ask nvcc. A Toolchain with no nvcc must set it to read
	// a cache.
	Toolkit string

	// Cache is the census cache directory; empty means no cache.
	Cache string
}

// CheckTU compiles tu with tc and checks it, as [Check] does.
func CheckTU(ctx context.Context, tc *Toolchain, tu *TU) (*Report, error) {
	res, err := tc.Compile(ctx, tu)
	if err != nil {
		return nil, err
	}
	return Check(tu, res)
}

// Compile compiles tu to a cubin, recording ptxas -v output and the SASS,
// or reads the result from the cache.
func (tc *Toolchain) Compile(ctx context.Context, tu *TU) (*Result, error) {
	if tu.Arch == "" || !strings.HasPrefix(tu.Arch, "sm_") {
		return nil, fmt.Errorf("cudacompilecheck: target %q, want one such as sm_121a", tu.Arch)
	}
	src, err := tu.source()
	if err != nil {
		return nil, fmt.Errorf("cudacompilecheck: %w", err)
	}
	nvcc, lookErr := cudatool.LookTool("nvcc", tc.NVCC)
	toolkit := tc.Toolkit
	if toolkit == "" {
		if lookErr != nil {
			return nil, fmt.Errorf("%w: %v", ErrNoToolchain, lookErr)
		}
		if toolkit, err = release(ctx, nvcc); err != nil {
			return nil, err
		}
	}
	sum := sha256.Sum256(src)
	res := &Result{Toolkit: toolkit, Arch: tu.Arch, Flags: tu.Flags, Source: hex.EncodeToString(sum[:])}
	key := res.key()
	if tc.Cache != "" {
		if cached, err := readEntry(filepath.Join(tc.Cache, key+".json")); err == nil {
			return cached, nil
		} else if !errors.Is(err, fs.ErrNotExist) {
			return nil, err
		}
	}
	if lookErr != nil {
		return nil, fmt.Errorf("%w: %s not cached in %q: %v", ErrNoToolchain, tu.Arch, tc.Cache, lookErr)
	}
	if err := res.compile(ctx, nvcc, src); err != nil {
		return nil, err
	}
	if tc.Cache != "" {
		if err := writeEntry(filepath.Join(tc.Cache, key+".json"), res); err != nil {
			return nil, err
		}
	}
	return res, nil
}

// key is the cache key: everything that determines the compiler's output.
func (r *Result) key() string {
	h := sha256.New()
	fmt.Fprintf(h, "cudacompilecheck 1\n%s\n%s\n%s\n", r.Toolkit, r.Arch, r.Source)
	for _, f := range r.Flags {
		fmt.Fprintf(h, "%q\n", f)
	}
	return hex.EncodeToString(h.Sum(nil))
}

func (r *Result) compile(ctx context.Context, nvcc string, src []byte) error {
	dir, err := os.MkdirTemp("", "cudacompilecheck")
	if err != nil {
		return fmt.Errorf("cudacompilecheck: %w", err)
	}
	defer os.RemoveAll(dir)
	cu, cubin := filepath.Join(dir, "tu.cu"), filepath.Join(dir, "tu.cubin")
	if err := os.WriteFile(cu, src, 0o644); err != nil {
		return fmt.Errorf("cudacompilecheck: %w", err)
	}
	args := append([]string{"-cubin", "-arch=" + r.Arch, "-Xptxas", "-v"}, r.Flags...)
	args = append(args, "-o", cubin, cu)
	cmd := exec.CommandContext(ctx, nvcc, args...)
	// A killed nvcc leaves cicc or ptxas holding its output open; stop
	// waiting for them soon after ctx is done.
	cmd.WaitDelay = time.Second
	start := time.Now()
	out, err := cmd.CombinedOutput()
	r.Elapsed = time.Since(start)
	if err != nil {
		return fmt.Errorf("cudacompilecheck: nvcc %s: %w\n%s", r.Arch, err, out)
	}
	r.PTXAS = bytes.ReplaceAll(out, []byte(dir+string(filepath.Separator)), nil)
	nvdisasm := filepath.Join(filepath.Dir(nvcc), "nvdisasm")
	if r.SASS, err = exec.CommandContext(ctx, nvdisasm, "-c", cubin).Output(); err != nil {
		return fmt.Errorf("cudacompilecheck: nvdisasm %s: %w", r.Arch, err)
	}
	data, err := os.ReadFile(cubin)
	if err != nil {
		return fmt.Errorf("cudacompilecheck: %w", err)
	}
	r.Text, err = TextBytes(data)
	return err
}

// release returns nvcc --version's "release" line.
func release(ctx context.Context, nvcc string) (string, error) {
	out, err := exec.CommandContext(ctx, nvcc, "--version").Output()
	if err != nil {
		return "", fmt.Errorf("cudacompilecheck: %s --version: %w", nvcc, err)
	}
	for line := range strings.SplitSeq(string(out), "\n") {
		if strings.Contains(line, "release") {
			return strings.TrimSpace(line), nil
		}
	}
	return "", fmt.Errorf("cudacompilecheck: %s --version: no release line", nvcc)
}

func readEntry(path string) (*Result, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var e cacheEntry
	if err := json.Unmarshal(data, &e); err != nil {
		return nil, fmt.Errorf("cudacompilecheck: cache %s: %w", path, err)
	}
	r := e.Result
	r.PTXAS, r.SASS, r.Cached = []byte(e.PTXAS), []byte(e.SASS), true
	if want := filepath.Base(path); r.key()+".json" != want {
		return nil, fmt.Errorf("cudacompilecheck: cache %s holds key %s", path, r.key())
	}
	return &r, nil
}

func writeEntry(path string, r *Result) error {
	data, err := json.MarshalIndent(cacheEntry{Result: *r, PTXAS: string(r.PTXAS), SASS: string(r.SASS)}, "", "\t")
	if err != nil {
		return fmt.Errorf("cudacompilecheck: %w", err)
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return fmt.Errorf("cudacompilecheck: %w", err)
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, append(data, '\n'), 0o644); err != nil {
		return fmt.Errorf("cudacompilecheck: %w", err)
	}
	if err := os.Rename(tmp, path); err != nil {
		return fmt.Errorf("cudacompilecheck: %w", err)
	}
	return nil
}
