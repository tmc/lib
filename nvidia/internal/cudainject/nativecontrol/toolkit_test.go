package nativecontrol_test

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"testing"
)

// TestAgentCompilesAgainstToolkit compiles the producer against each
// installed CUDA toolkit's own headers, as build_agent.sh does. The
// control tests compile it against the stub in native/testcupti, whose
// parameter blocks are hand copies: a field the copy misnames compiles
// there and fails on every real toolkit. cudaMallocFromPoolAsync's
// pointer field, ptr in CUDA 12.6 through 13.5, was such a case; a
// callback id only newer toolkits declare, and a toolkit header that
// does not compile alone, fail the same way.
//
// CUDA_HOME names one toolkit; otherwise every /usr/local/cuda-X.Y is
// checked. A toolkit older than 12.8, which cupti_agent.c refuses with
// #error, is skipped, as is a machine with none. A toolkit with cupti.h
// whose cuda.h is missing or states no CUDA_VERSION fails: its version is
// unknown, not old.
func TestAgentCompilesAgainstToolkit(t *testing.T) {
	cc := os.Getenv("CC")
	if cc == "" {
		cc = "cc"
	}
	if _, err := exec.LookPath(cc); err != nil {
		t.Skipf("no C compiler: %v", err)
	}
	roots := []string{os.Getenv("CUDA_HOME")}
	if roots[0] == "" {
		roots, _ = filepath.Glob("/usr/local/cuda-*.*")
	}
	target := "x86_64-linux"
	if runtime.GOARCH == "arm64" {
		target = "sbsa-linux"
	}
	src, err := filepath.Abs("../native")
	if err != nil {
		t.Fatal(err)
	}
	checked := 0
	for _, root := range roots {
		incs := []string{filepath.Join(root, "targets", target, "include"), filepath.Join(root, "include"), filepath.Join(root, "extras", "CUPTI", "include")}
		found := false
		for _, inc := range incs {
			if _, err := os.Stat(filepath.Join(inc, "cupti.h")); err == nil {
				found = true
			}
		}
		if !found {
			continue
		}
		v, err := cudaVersion(incs)
		if err != nil {
			t.Errorf("%s: %v", root, err)
			continue
		}
		if v < 12080 {
			t.Logf("%s: CUDA_VERSION %d is older than the agent's 12.8 floor", root, v)
			continue
		}
		checked++
		t.Run(filepath.Base(root), func(t *testing.T) {
			args := []string{"-std=c11", "-fsyntax-only"}
			for _, inc := range incs {
				args = append(args, "-I"+inc)
			}
			args = append(args, "-I"+src, filepath.Join(src, "cupti_agent.c"))
			if out, err := exec.Command(cc, args...).CombinedOutput(); err != nil {
				t.Fatalf("%s %v: %v\n%s", cc, args, err, out)
			}
		})
	}
	if checked == 0 {
		t.Skipf("no CUDA toolkit with cupti.h in %v", roots)
	}
	t.Logf("compiled against %d toolkits", checked)
}

var cudaVersionDefine = regexp.MustCompile(`(?m)^#define CUDA_VERSION (\d+)`)

// cudaVersion returns the CUDA_VERSION that the first cuda.h in incs
// defines.
func cudaVersion(incs []string) (int, error) {
	for _, inc := range incs {
		data, err := os.ReadFile(filepath.Join(inc, "cuda.h"))
		if err != nil {
			continue
		}
		m := cudaVersionDefine.FindSubmatch(data)
		if m == nil {
			return 0, fmt.Errorf("%s defines no CUDA_VERSION", filepath.Join(inc, "cuda.h"))
		}
		return strconv.Atoi(string(m[1]))
	}
	return 0, fmt.Errorf("no cuda.h in %v", incs)
}

func TestCUDAVersion(t *testing.T) {
	dir := t.TempDir()
	write := func(name, text string) string {
		d := filepath.Join(dir, name)
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
		if text != "" {
			if err := os.WriteFile(filepath.Join(d, "cuda.h"), []byte(text), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		return d
	}
	none, bare := write("none", ""), write("bare", "#define CUDA_API_VERSION 1\n")
	v129, v131 := write("v129", "#define CUDA_VERSION 12090\n"), write("v131", "#define CUDA_VERSION 13010\n")
	for _, tt := range []struct {
		name string
		incs []string
		want int // 0 for an error
	}{
		{"missing", []string{none}, 0},
		{"no define", []string{bare}, 0},
		{"found", []string{v129}, 12090},
		{"first wins", []string{none, v131, v129}, 13010},
	} {
		v, err := cudaVersion(tt.incs)
		if tt.want == 0 && err == nil || tt.want != 0 && (err != nil || v != tt.want) {
			t.Errorf("%s: cudaVersion = %d, %v; want %d", tt.name, v, err, tt.want)
		}
	}
}
