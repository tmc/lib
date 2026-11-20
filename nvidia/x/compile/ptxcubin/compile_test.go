package ptxcubin

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudatool"
)

const src = ".version 8.8\n.target sm_121a\n.address_size 64\n.visible .entry k()\n{\n\tret;\n}\n"

// fake stands in for the native tools and records each compilation.
type fake struct {
	noJIT    bool  // the nvJitLink library does not load
	jitErr   error // nvJitLink rejects the PTX
	noPTXAS  bool  // no ptxas executable
	ptxasErr error // ptxas rejects the PTX
	ran      []string
}

func (f *fake) install(t *testing.T) {
	load, jit, ver, look, run := loadNVJitLink, nvjitlinkCompile, nvjitlinkVersion, lookTool, runTool
	t.Cleanup(func() {
		loadNVJitLink, nvjitlinkCompile, nvjitlinkVersion, lookTool, runTool = load, jit, ver, look, run
	})
	loadNVJitLink = func() error {
		if f.noJIT {
			return errors.New("libnvJitLink.so: cannot open shared object file")
		}
		return nil
	}
	nvjitlinkCompile = func(ptx []byte, arch string, opts ...string) ([]byte, string, error) {
		f.ran = append(f.ran, strings.Join(append([]string{NVJitLink, arch}, opts...), " "))
		if f.jitErr != nil {
			return nil, "", f.jitErr
		}
		return []byte("jit"), "", nil
	}
	nvjitlinkVersion = func() (string, string) { return "libnvJitLink.so.13", "13.5" }
	lookTool = func(tool, path string) (string, error) {
		if f.noPTXAS {
			return "", cudatool.ErrToolNotFound
		}
		return "/toolkit/bin/ptxas", nil
	}
	runTool = func(ctx context.Context, path, dir string, stdin io.Reader, args ...string) (cudatool.Output, error) {
		if slices.Equal(args, []string{"--version"}) {
			return cudatool.Output{Stdout: []byte("Cuda compilation tools, release 13.4, V13.4.59")}, nil
		}
		i := slices.Index(args, "-o")
		f.ran = append(f.ran, strings.Join(append([]string{PTXAS}, args[:i]...), " "))
		if f.ptxasErr != nil {
			return cudatool.Output{}, fmt.Errorf("run %s: %w: ptxas fatal: bad ptx", path, f.ptxasErr)
		}
		if _, err := os.Stat(filepath.Join(dir, args[i+2])); err != nil {
			return cudatool.Output{}, err
		}
		return cudatool.Output{}, os.WriteFile(filepath.Join(dir, args[i+1]), []byte("asm"), 0o600)
	}
}

func TestCompile(t *testing.T) {
	rejected := errors.New("nvJitLink rejected the ptx")
	tests := []struct {
		name    string
		src     string
		opt     Options
		fake    fake
		ran     []string
		tool    string
		version string
		err     string // substring of the error; empty for success
	}{
		{name: "nvjitlink", src: src, ran: []string{"nvjitlink sm_121a"}, tool: NVJitLink, version: "13.5"},
		{name: "fallback", src: src, fake: fake{noJIT: true}, ran: []string{"ptxas -arch=sm_121a"}, tool: PTXAS, version: "13.4"},
		{name: "no fallback on rejection", src: src, fake: fake{jitErr: rejected}, ran: []string{"nvjitlink sm_121a"}, err: "nvJitLink rejected"},
		{name: "neither", src: src, fake: fake{noJIT: true, noPTXAS: true}, err: "no compiler: nvjitlink: libnvJitLink.so: cannot open shared object file; ptxcubin: cuda tool not found"},
		{name: "ptxas rejects", src: src, fake: fake{noJIT: true, ptxasErr: errors.New("exit status 255")}, ran: []string{"ptxas -arch=sm_121a"}, err: "ptxas fatal: bad ptx"},
		{name: "forced ptxas", src: src, opt: Options{Tool: PTXAS}, ran: []string{"ptxas -arch=sm_121a"}, tool: PTXAS, version: "13.4"},
		{name: "forced nvjitlink", src: src, opt: Options{Tool: NVJitLink}, fake: fake{noJIT: true}, ran: []string{"nvjitlink sm_121a"}, tool: NVJitLink, version: "13.5"},
		{name: "arch override", src: src, opt: Options{Arch: "sm_121f"}, ran: []string{"nvjitlink sm_121f"}, tool: NVJitLink, version: "13.5"},
		{name: "flags nvjitlink", src: src, opt: Options{MaxRegisters: 32, LineInfo: true}, ran: []string{"nvjitlink sm_121a -maxrregcount=32 -lineinfo"}, tool: NVJitLink, version: "13.5"},
		{name: "flags ptxas", src: src, opt: Options{Tool: PTXAS, MaxRegisters: 32, LineInfo: true}, ran: []string{"ptxas -arch=sm_121a --maxrregcount 32 --generate-line-info"}, tool: PTXAS, version: "13.4"},
		{name: "virtual target", src: strings.Replace(src, "sm_121a", "compute_90", 1), err: "compute_90 is not a physical target; set Options.Arch"},
		{name: "virtual override", src: strings.Replace(src, "sm_121a", "compute_90", 1), opt: Options{Arch: "sm_121f"}, ran: []string{"nvjitlink sm_121f"}, tool: NVJitLink, version: "13.5"},
		{name: "no target", src: ".version 8.8\n", err: "no .target; set Options.Arch"},
		{name: "empty", src: " \n", err: "empty ptx"},
		{name: "unknown tool", src: src, opt: Options{Tool: "nvcc"}, err: `unknown tool "nvcc"`},
		{name: "negative registers", src: src, opt: Options{MaxRegisters: -1}, err: "negative register limit"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := tt.fake
			f.install(t)
			res, err := Compile(context.Background(), []byte(tt.src), tt.opt)
			if !slices.Equal(f.ran, tt.ran) {
				t.Errorf("ran %q, want %q", f.ran, tt.ran)
			}
			if tt.err != "" {
				if err == nil || !strings.Contains(err.Error(), tt.err) {
					t.Fatalf("err = %v, want %q", err, tt.err)
				}
				if tt.fake.jitErr != nil && !errors.Is(err, tt.fake.jitErr) {
					t.Errorf("err = %v, does not wrap the nvJitLink error", err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if res.Tool != tt.tool || res.Version != tt.version || len(res.CUBIN) == 0 {
				t.Errorf("got tool %q version %q cubin %q, want %q %q", res.Tool, res.Version, res.CUBIN, tt.tool, tt.version)
			}
		})
	}
}

func TestTarget(t *testing.T) {
	tests := []struct{ src, want string }{
		{".target sm_90a\n", "sm_90a"},
		{"// .target sm_70\n.target sm_121a, debug\n", "sm_121a"},
		{"\t.target compute_90\n", "compute_90"},
		{".version 8.8\n", ""},
	}
	for _, tt := range tests {
		if got := target([]byte(tt.src)); got != tt.want {
			t.Errorf("target(%q) = %q, want %q", tt.src, got, tt.want)
		}
	}
}
