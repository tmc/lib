//go:build !tpu

package main

import (
	"crypto/sha256"
	"fmt"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"os/exec"
	"regexp"
	"strings"
	"testing"
)

func preprocessServeCU(t *testing.T, defines ...string) string {
	t.Helper()
	return preprocessCU(t, serveKernelsCUDA, defines...)
}

// preprocessCU returns the C preprocessing of CUDA source src with defines.
func preprocessCU(t *testing.T, src string, defines ...string) string {
	t.Helper()
	cc, err := exec.LookPath("cc")
	if err != nil {
		t.Skipf("no C preprocessor: %v", err)
	}
	args := []string{"-E", "-P", "-x", "c"}
	for _, d := range defines {
		args = append(args, "-D"+d)
	}
	cmd := exec.Command(cc, append(args, "-")...)
	cmd.Stdin = strings.NewReader(src)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("C preprocessing: %v\n%s", err, out)
	}
	return string(out)
}

// The pinned body is the whitespace-normalized C preprocessing output of
// serve.cu as of its ServePrefillAttention128, QK-norm, per-head split
// softmax shift, and zero-copy shared prefix KV page changes. A host
// preprocessor defines no __CUDACC_VER_MAJOR__, so the body holds the sincospif
// branch. This is a source control, not a CUDA compilation or native execution
// result.
func TestServeCUDefaultOffBody(t *testing.T) {
	const want = "ac88da4d3524d2dafe56204657c273adbd3bda8df45f1940efd2590e32a40061"
	for _, defines := range [][]string{nil, {"CUDAPROFILE_DISABLE=1"}, {"CUDAPROFILE_DISABLE=1", "SERVE_IKET_NO_SUBSTAGES=1"}} {
		body := preprocessServeCU(t, defines...)
		got := fmt.Sprintf("%x", sha256.Sum256([]byte(strings.Join(strings.Fields(body), " "))))
		if got != want {
			t.Fatalf("defines%v changed default/off preprocessed body: %s", defines, got)
		}
		if strings.Contains(body, "serve_iket_") {
			t.Fatal("off body retains profiling code")
		}
	}
}

func TestServeCUNoSubStagesBody(t *testing.T) {
	stage := preprocessServeCU(t, "LLAMA_SERVE_IKET=1")
	kernel := preprocessServeCU(t, "LLAMA_SERVE_IKET=1", "SERVE_IKET_NO_SUBSTAGES=1")
	sites := func(pattern string) int {
		re := regexp.MustCompile(pattern)
		n := 0
		for _, line := range strings.Split(serveKernelsCUDA, "\n") {
			if !strings.HasPrefix(strings.TrimSpace(line), "#") {
				n += len(re.FindAllString(line, -1))
			}
		}
		return n
	}
	subBegins := sites(`SERVE_IKET_SUB_BEGIN\(SERVE_IKET_\w+\)`)
	subEnds := sites(`SERVE_IKET_SUB_END\(\)`)
	subPayloads := sites(`SERVE_IKET_SUB_PAYLOAD\(SERVE_IKET_\w+, [^)]+\)`)
	begins := sites(`SERVE_IKET_BEGIN\(SERVE_IKET_\w+\)`)
	ends := sites(`SERVE_IKET_END\(\)`)
	if subBegins == 0 || subEnds == 0 || subPayloads == 0 || begins == 0 || ends == 0 {
		t.Fatal("missing macro control sites")
	}
	count := func(pattern, src string) int { return len(regexp.MustCompile(pattern).FindAllString(src, -1)) }
	for _, tc := range []struct {
		name, src                       string
		subBegins, subEnds, subPayloads int
	}{{"stage", stage, subBegins, subEnds, subPayloads}, {"kernel", kernel, 0, 0, 0}} {
		for _, check := range []struct {
			pattern string
			want    int
		}{{`serve_iket_sub_begin\(\d+u\);`, tc.subBegins}, {`serve_iket_sub_end\(\);`, tc.subEnds}, {`serve_iket_sub_payload\(\d+u, [^;]+\);`, tc.subPayloads}, {`serve_iket_begin\(\d+u\);`, begins}, {`serve_iket_end\(\);`, ends + 1}} {
			if got := count(check.pattern, tc.src); got != check.want {
				t.Errorf("%s %s calls%d want%d", tc.name, check.pattern, got, check.want)
			}
		}
	}
	subCall := regexp.MustCompile(`serve_iket_sub_(begin\(\d+u\)|end\(\)|payload\(\d+u, [^;]+\));`)
	norm := func(s string) string { return strings.Join(strings.Fields(s), " ") }
	if norm(subCall.ReplaceAllString(stage, "")) != norm(kernel) {
		t.Fatal("no-substage build changed more than substage calls")
	}
}

func TestServeTraceCompileDefines(t *testing.T) {
	for _, tc := range []struct {
		disable, noSub bool
		want           []string
	}{
		{true, false, []string{"-DCUDAPROFILE_DISABLE=1"}},
		{true, true, []string{"-DCUDAPROFILE_DISABLE=1"}},
		{false, false, []string{"-DLLAMA_SERVE_IKET=1"}},
		{false, true, []string{"-DLLAMA_SERVE_IKET=1", "-DSERVE_IKET_NO_SUBSTAGES=1"}},
	} {
		flags, err := nvrtc.CompileFlags(serveKernelOptions(nvrtc.WithPhysicalArch(8, 9), tc.disable, tc.noSub)...)
		if err != nil {
			t.Fatal(err)
		}
		var defines []string
		for _, flag := range flags {
			if strings.HasPrefix(flag, "-D") {
				defines = append(defines, flag)
			}
		}
		if strings.Join(defines, " ") != strings.Join(tc.want, " ") {
			t.Fatalf("disable%v noSub%v defines%v want%v", tc.disable, tc.noSub, defines, tc.want)
		}
	}
}
