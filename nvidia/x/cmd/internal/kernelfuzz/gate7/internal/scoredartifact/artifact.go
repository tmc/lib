// Package scoredartifact prepares the fixed Gate 7 arithmetic fixture and
// tool artifacts without accepting executable or fixture output paths.
package scoredartifact

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/scoredwire"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/nvbitcov"
	"github.com/tmc/lib/nvidia/x/obs/sanpatch"
)

const arch = "sm_121a"

// Config names the trusted local build toolchain and its dependency caches.
// All paths must be absolute. Go must be the local Go 1.27 toolchain and
// NVBit must name the external installation. The caches must exist.
type Config struct {
	Go, CC, CXX, NVCC string
	GoCache           string
	GoModCache        string
	NVBit             string
}

// Pins identifies the runtime images. ToolsSHA256 binds the harness, both
// tools, and the fixed fixture source in a versioned, ordered record.
type Pins struct {
	HarnessSHA256 string
	FixtureSHA256 string
	ToolsSHA256   string
	PatchSHA256   string
	NVBitSHA256   string
}

// Paths names the inherited sealed images in the child process.
type Paths struct {
	Harness, Fixture, Patch, NVBit string
}

// Set owns an immutable runtime image for each role. A Set must not be copied.
type Set struct {
	files [4]*os.File
	pins  Pins
}

// Pins returns the digests derived from the bytes sealed in the runtime images.
func (s *Set) Pins() Pins { return s.pins }

// Open returns descriptors to append at firstFD in cmd.ExtraFiles and their
// corresponding child paths. The caller closes these copies after Start.
// Keep the original Set open until the copies have been opened.
func (s *Set) Open(firstFD int) (Paths, []*os.File, error) {
	if firstFD < 3 || firstFD > 1<<20-4 {
		return Paths{}, nil, fmt.Errorf("invalid first artifact descriptor %d", firstFD)
	}
	if err := s.Verify(); err != nil {
		return Paths{}, nil, err
	}
	files := make([]*os.File, 0, len(s.files))
	for _, file := range s.files {
		copy, err := reopen(file)
		if err != nil {
			return Paths{}, nil, errors.Join(err, closeAll(files))
		}
		files = append(files, copy)
	}
	childPath := func(offset int) string { return fmt.Sprintf("/proc/self/fd/%d", firstFD+offset) }
	return Paths{Harness: childPath(0), Fixture: childPath(1), Patch: childPath(2), NVBit: childPath(3)}, files, nil
}

// Verify checks that each owned descriptor is still open and sealed.
func (s *Set) Verify() error {
	if s == nil {
		return fmt.Errorf("missing scored artifact set")
	}
	for _, file := range s.files {
		if file == nil {
			return fmt.Errorf("missing scored artifact")
		}
		if err := verifySeals(file); err != nil {
			return err
		}
	}
	return nil
}

// Close releases the four runtime images.
func (s *Set) Close() error {
	err := closeAll(s.files[:])
	s.files = [4]*os.File{}
	return err
}

func closeAll(files []*os.File) error {
	var err error
	for _, file := range files {
		if file != nil {
			err = errors.Join(err, file.Close())
		}
	}
	return err
}

// Build compiles the exact embedded arithmetic source in a fresh private
// directory and seals the resulting runtime images. It does not initialize CUDA.
func Build(ctx context.Context, cfg Config) (*Set, error) {
	if err := canSeal(); err != nil {
		return nil, err
	}
	cfg, err := checkConfig(cfg)
	if err != nil {
		return nil, err
	}
	pkgDir, err := nvbitcov.PackageDir()
	if err != nil {
		return nil, err
	}
	if !filepath.IsAbs(pkgDir) {
		return nil, fmt.Errorf("locate Gate 7 sources: nvbitcov package directory is not absolute")
	}
	inst, err := nvbitcov.LocateNVBit(cfg.NVBit)
	if err != nil {
		return nil, err
	}
	cfg.NVBit = inst.CoreDir
	return build(ctx, cfg, pkgDir, runBuilder, func(patch []byte) error {
		_, err := sanpatch.VerifyPatchCubin(patch, sanpatch.DefaultSymbol)
		return err
	}, seal)
}

func checkConfig(cfg Config) (Config, error) {
	for _, tool := range []struct {
		name string
		path *string
	}{
		{"Go", &cfg.Go}, {"CC", &cfg.CC}, {"CXX", &cfg.CXX}, {"NVCC", &cfg.NVCC},
	} {
		if !filepath.IsAbs(*tool.path) {
			return Config{}, fmt.Errorf("%s must name an absolute trusted executable", tool.name)
		}
		path, err := filepath.EvalSymlinks(*tool.path)
		if err != nil {
			return Config{}, fmt.Errorf("resolve %s: %w", tool.name, err)
		}
		info, err := os.Stat(path)
		if err != nil {
			return Config{}, fmt.Errorf("stat %s: %w", tool.name, err)
		}
		if !info.Mode().IsRegular() || info.Mode().Perm()&0o111 == 0 {
			return Config{}, fmt.Errorf("%s is not an executable regular file", tool.name)
		}
		if strings.ContainsAny(path, " \t\r\n") {
			return Config{}, fmt.Errorf("%s path contains whitespace", tool.name)
		}
		*tool.path = path
	}
	for _, path := range []string{cfg.GoCache, cfg.GoModCache, cfg.NVBit} {
		if !filepath.IsAbs(path) {
			return Config{}, fmt.Errorf("build cache and NVBit paths must be absolute")
		}
		info, err := os.Stat(path)
		if err != nil {
			return Config{}, err
		}
		if !info.IsDir() {
			return Config{}, fmt.Errorf("%s is not a directory", path)
		}
	}
	return cfg, nil
}

type buildCommand struct {
	name, program string
	args          []string
}

func build(ctx context.Context, cfg Config, pkgDir string, run func(context.Context, []string, string, buildCommand) error, checkPatch func([]byte) error, sealImage func(string, []byte) (*os.File, error)) (result *Set, err error) {
	dir, err := os.MkdirTemp("", "gate7-scored-")
	if err != nil {
		return nil, err
	}
	defer func() {
		if cleanupErr := os.RemoveAll(dir); cleanupErr != nil {
			err = errors.Join(err, cleanupErr)
			if result != nil {
				err = errors.Join(err, result.Close())
				result = nil
			}
		}
	}()
	source := filepath.Join(dir, "fixture.cu")
	patchSource := filepath.Join(dir, "patch.cu")
	if err := os.WriteFile(source, []byte(scoredwire.FixtureSource), 0o400); err != nil {
		return nil, err
	}
	if err := os.WriteFile(patchSource, []byte(sanpatch.BoundsPatchSource), 0o400); err != nil {
		return nil, err
	}

	out := Paths{
		Harness: filepath.Join(dir, "calibrate"), Fixture: filepath.Join(dir, "fixture.cubin"),
		Patch: filepath.Join(dir, "route-a.cubin"), NVBit: filepath.Join(dir, "libnvbit_bb_cov.so"),
	}
	cmdModule := filepath.Clean(filepath.Join(pkgDir, "../../.."))
	if err := writeWorkspace(dir, cmdModule); err != nil {
		return nil, err
	}
	commands := buildSteps(cfg, dir, pkgDir, source, patchSource, out)
	for _, command := range commands {
		if err := run(ctx, buildEnv(cfg, dir), dir, command); err != nil {
			return nil, err
		}
	}

	current, err := readOutput(source)
	if err != nil {
		return nil, err
	}
	if string(current) != scoredwire.FixtureSource {
		return nil, fmt.Errorf("embedded arithmetic source changed during build")
	}

	set := new(Set)
	defer func() {
		if err != nil {
			err = errors.Join(err, set.Close())
		}
	}()
	var hashes [4]string
	for i, path := range []string{out.Harness, out.Fixture, out.Patch, out.NVBit} {
		raw, err := readOutput(path)
		if err != nil {
			return nil, err
		}
		if path == out.Patch {
			if err := checkPatch(raw); err != nil {
				return nil, fmt.Errorf("verify Route A patch: %w", err)
			}
		}
		hashes[i] = digest(raw)
		set.files[i], err = sealImage(filepath.Base(path), raw)
		if err != nil {
			return nil, err
		}
	}
	set.pins = Pins{
		HarnessSHA256: hashes[0], FixtureSHA256: hashes[1], PatchSHA256: hashes[2], NVBitSHA256: hashes[3],
		ToolsSHA256: digest(fmt.Appendf(nil, "gate7-tools-v1\n%s\n%s\n%s\n%s\n",
			digest([]byte(scoredwire.FixtureSource)), hashes[0], hashes[2], hashes[3])),
	}
	return set, nil
}

func buildEnv(cfg Config, dir string) []string {
	return []string{
		"PATH=/usr/bin:/bin", "LANG=C", "HOME=" + dir, "TMPDIR=" + dir,
		"CGO_ENABLED=1", "CC=" + cfg.CC, "CXX=" + cfg.CXX, "GOENV=off",
		"GOTOOLCHAIN=local", "GOPROXY=off", "GOWORK=" + filepath.Join(dir, "go.work"),
		"GOCACHE=" + cfg.GoCache, "GOMODCACHE=" + cfg.GoModCache,
	}
}

func writeWorkspace(dir, cmdModule string) error {
	nvidiaModule := filepath.Clean(filepath.Join(cmdModule, "../.."))
	repo := filepath.Dir(nvidiaModule)
	var work strings.Builder
	fmt.Fprintf(&work, "go 1.27.0\nuse %q\n", cmdModule)
	for _, module := range []string{"nvidia", "ebpfhost", "egraphcore", "gguf"} {
		fmt.Fprintf(&work, "replace github.com/tmc/lib/%s => %q\n", module, filepath.Join(repo, module))
	}
	return os.WriteFile(filepath.Join(dir, "go.work"), []byte(work.String()), 0o400)
}

func buildSteps(cfg Config, dir, pkgDir, source, patchSource string, out Paths) []buildCommand {
	archive := filepath.Join(dir, "harness.a")
	inc := filepath.Join(filepath.Dir(filepath.Dir(cfg.NVCC)), "compute-sanitizer", "include")
	target := "-arch=" + arch
	host := "-ccbin=" + cfg.CXX
	return []buildCommand{
		{"fixture", cfg.NVCC, []string{target, host, "--cubin", "-o", out.Fixture, source}},
		{"Route A patch", cfg.NVCC, []string{target, host, "--cubin", "--compile-as-tools-patch", "-I" + inc, "-o", out.Patch, patchSource}},
		{"NVBit", "/bin/bash", []string{filepath.Join(pkgDir, "build.sh"), "--strict", "--nvbit-path", cfg.NVBit, "--out-dir", dir, "--arch", arch, "--nvcc", cfg.NVCC, "--cxx", cfg.CXX}},
		{"Go harness", cfg.Go, []string{"-C", filepath.Join(pkgDir, "../gate7"), "build", "-mod=readonly", "-buildmode=c-archive", "-o", archive, "./calibrate"}},
		{"C++ harness", cfg.CXX, []string{"-O2", filepath.Join(pkgDir, "tool/carchive_main.cpp"), archive, "-lpthread", "-ldl", "-o", out.Harness}},
	}
}

func runBuilder(ctx context.Context, env []string, dir string, step buildCommand) error {
	cmd := exec.CommandContext(ctx, step.program, step.args...)
	cmd.Dir, cmd.Env = dir, env
	if raw, err := cmd.CombinedOutput(); err != nil {
		return fmt.Errorf("build %s: %w\n%s", step.name, err, raw)
	}
	return nil
}

func readOutput(path string) ([]byte, error) {
	info, err := os.Lstat(path)
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Size() == 0 {
		return nil, fmt.Errorf("%s is not a nonempty regular build output", path)
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	actual, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !os.SameFile(info, actual) {
		return nil, fmt.Errorf("%s changed while opening build output", path)
	}
	return io.ReadAll(f)
}

func digest(raw []byte) string { return fmt.Sprintf("%x", sha256.Sum256(raw)) }
