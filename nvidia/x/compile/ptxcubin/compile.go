package ptxcubin

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/internal/cudatool"
	rawnvjitlink "github.com/tmc/lib/nvidia/nvjitlink"
)

// Tools that Compile can run.
const (
	NVJitLink = "nvjitlink"
	PTXAS     = "ptxas"
)

// Options control one compilation. The zero value compiles for the
// module's .target with whichever tool is available.
type Options struct {
	// Arch is the physical target, such as sm_90 or sm_121a.
	// Empty means the module's .target. Both tools refuse a target
	// older than the module's .target.
	Arch string

	// Tool is NVJitLink or PTXAS to use only that tool.
	// Empty means nvJitLink if its library loads, otherwise ptxas.
	Tool string

	// PTXAS is the ptxas executable. Empty searches the CUDA toolkit
	// installs and then PATH.
	PTXAS string

	// MaxRegisters limits registers per thread. Zero means no limit.
	MaxRegisters int

	// LineInfo records PTX line information in the CUBIN.
	LineInfo bool
}

// A Result is a compiled CUBIN and how it was made.
type Result struct {
	CUBIN   []byte
	Arch    string // the target compiled for
	Tool    string // NVJitLink or PTXAS
	Path    string // the library or executable that ran
	Version string // the tool's CUDA version, such as "13.4"; empty if unknown
	Log     string // the tool's informational output
}

// Compile compiles ptx to a CUBIN as described in the package doc.
func Compile(ctx context.Context, ptx []byte, opt Options) (*Result, error) {
	if len(bytes.TrimSpace(ptx)) == 0 {
		return nil, errors.New("ptxcubin: empty ptx")
	}
	if opt.MaxRegisters < 0 {
		return nil, fmt.Errorf("ptxcubin: negative register limit %d", opt.MaxRegisters)
	}
	arch := opt.Arch
	if arch == "" {
		arch = target(ptx)
		if arch == "" {
			return nil, errors.New("ptxcubin: no .target; set Options.Arch")
		}
	}
	if !strings.HasPrefix(arch, "sm_") {
		return nil, fmt.Errorf("ptxcubin: %s is not a physical target; set Options.Arch", arch)
	}
	switch opt.Tool {
	case NVJitLink:
		return withNVJitLink(ptx, arch, opt)
	case PTXAS:
		return withPTXAS(ctx, ptx, arch, opt)
	case "":
		if lerr := loadNVJitLink(); lerr != nil {
			res, err := withPTXAS(ctx, ptx, arch, opt)
			if errors.Is(err, cudatool.ErrToolNotFound) {
				return nil, fmt.Errorf("ptxcubin: no compiler: nvjitlink: %v; %w", lerr, err)
			}
			return res, err
		}
		return withNVJitLink(ptx, arch, opt)
	}
	return nil, fmt.Errorf("ptxcubin: unknown tool %q", opt.Tool)
}

var targetLine = regexp.MustCompile(`(?m)^[ \t]*\.target[ \t]+([A-Za-z0-9_]+)`)

// target returns the first target named by ptx's .target directive.
func target(ptx []byte) string {
	m := targetLine.FindSubmatch(ptx)
	if m == nil {
		return ""
	}
	return string(m[1])
}

// These are variables so tests can stand in for the native tools.
var (
	loadNVJitLink = func() error {
		_, _, err := rawnvjitlink.Version()
		return err
	}
	nvjitlinkCompile = rawnvjitlink.CompilePTX
	nvjitlinkVersion = func() (string, string) {
		major, minor, err := rawnvjitlink.Version()
		if err != nil {
			return rawnvjitlink.Path(), ""
		}
		return rawnvjitlink.Path(), fmt.Sprintf("%d.%d", major, minor)
	}
	lookTool = cudatool.LookTool
	runTool  = cudatool.Run
)

func withNVJitLink(ptx []byte, arch string, opt Options) (*Result, error) {
	var flags []string
	if opt.MaxRegisters > 0 {
		flags = append(flags, "-maxrregcount="+strconv.Itoa(opt.MaxRegisters))
	}
	if opt.LineInfo {
		flags = append(flags, "-lineinfo")
	}
	cubin, log, err := nvjitlinkCompile(ptx, arch, flags...)
	if err != nil {
		return nil, fmt.Errorf("ptxcubin: %w", err)
	}
	path, version := nvjitlinkVersion()
	return &Result{CUBIN: cubin, Arch: arch, Tool: NVJitLink, Path: path, Version: version, Log: log}, nil
}

func withPTXAS(ctx context.Context, ptx []byte, arch string, opt Options) (*Result, error) {
	path, err := lookTool("ptxas", opt.PTXAS)
	if err != nil {
		return nil, fmt.Errorf("ptxcubin: %w", err)
	}
	dir, err := os.MkdirTemp("", "ptxcubin")
	if err != nil {
		return nil, fmt.Errorf("ptxcubin: %w", err)
	}
	defer os.RemoveAll(dir)
	// ptxas runs in dir on relative names, so its diagnostics cite
	// input.ptx, as nvJitLink's do, and not a temporary path.
	if err := os.WriteFile(filepath.Join(dir, "input.ptx"), ptx, 0o600); err != nil {
		return nil, fmt.Errorf("ptxcubin: %w", err)
	}
	args := []string{"-arch=" + arch}
	if opt.MaxRegisters > 0 {
		args = append(args, "--maxrregcount", strconv.Itoa(opt.MaxRegisters))
	}
	if opt.LineInfo {
		args = append(args, "--generate-line-info")
	}
	args = append(args, "-o", "output.cubin", "input.ptx")
	run, err := runTool(ctx, path, dir, nil, args...)
	if err != nil {
		return nil, fmt.Errorf("ptxcubin: ptxas: %w", err)
	}
	cubin, err := os.ReadFile(filepath.Join(dir, "output.cubin"))
	if err != nil {
		return nil, fmt.Errorf("ptxcubin: ptxas output: %w", err)
	}
	if len(cubin) == 0 {
		return nil, errors.New("ptxcubin: ptxas wrote an empty cubin")
	}
	res := &Result{CUBIN: cubin, Arch: arch, Tool: PTXAS, Path: path, Log: string(append(run.Stdout, run.Stderr...))}
	if v, err := runTool(ctx, path, "", nil, "--version"); err == nil {
		if tv, ok := cudatool.ParseVersion(v.Stdout); ok {
			res.Version = tv.String()
		}
	}
	return res, nil
}
