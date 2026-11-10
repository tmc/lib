//go:build !tpu

package main

import (
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// stripServePDL removes the SERVE_PDL_* macro calls from serve.cu source,
// as uninstrumentedServeCU removes the IKET ones.
func stripServePDL(src string) string {
	for _, name := range []string{" SERVE_PDL_WAIT(", " SERVE_PDL_LAUNCH_DEPENDENTS(", " SERVE_PDL_PREFETCH("} {
		for {
			i := strings.Index(src, name)
			if i < 0 {
				break
			}
			j := i + len(name)
			for depth := 1; depth > 0 && j < len(src); j++ {
				switch src[j] {
				case '(':
					depth++
				case ')':
					depth--
				}
			}
			src = src[:i] + src[j:]
		}
	}
	return src
}

// serveCUFunction returns the body of the function named name in the
// preprocessed source src, from its opening brace to its closing one.
func serveCUFunction(t *testing.T, src, name string) string {
	t.Helper()
	m := regexp.MustCompile(`\b` + name + `\s*\(`).FindStringIndex(src)
	if m == nil {
		t.Fatalf("no function %s", name)
	}
	start := strings.Index(src[m[1]:], "{")
	if start < 0 {
		t.Fatalf("%s has no body", name)
	}
	start += m[1]
	depth := 0
	for i := start; i < len(src); i++ {
		switch src[i] {
		case '{':
			depth++
		case '}':
			depth--
			if depth == 0 {
				return src[start : i+1]
			}
		}
	}
	t.Fatalf("%s body is unterminated", name)
	return ""
}

// servePDLBody maps a kernel to the function that holds its body.
func servePDLBody(name string) string {
	switch name {
	case "ServeAttention4", "ServeAttention8":
		return "serve_attention"
	}
	return name
}

// TestServePDLKernelsWait checks the rule servePDLKernels promises: in the
// PDL build each listed kernel waits before any return and before any
// indexed store, and triggers its dependents after the wait. A kernel that
// returned or stored before waiting could complete, or overwrite a buffer
// its predecessor still reads, while that predecessor runs.
func TestServePDLKernelsWait(t *testing.T) {
	src := preprocessServeCU(t, "CUDAPROFILE_DISABLE=1", servePDLDefine, "__CUDA_ARCH__=900")
	store := regexp.MustCompile(`\]\s*=[^=]`)
	for _, name := range servePDLKernels {
		body := serveCUFunction(t, src, servePDLBody(name))
		wait := strings.Index(body, "griddepcontrol.wait")
		if wait < 0 {
			t.Errorf("%s: no griddepcontrol.wait", name)
			continue
		}
		if r := strings.Index(body, "return"); r >= 0 && r < wait {
			t.Errorf("%s: returns before griddepcontrol.wait", name)
		}
		if s := store.FindStringIndex(body); s != nil && s[0] < wait {
			t.Errorf("%s: stores before griddepcontrol.wait: %q", name, body[max(0, s[0]-40):s[1]])
		}
		if l := strings.LastIndex(body, "griddepcontrol.launch_dependents"); l < wait {
			t.Errorf("%s: no griddepcontrol.launch_dependents after the wait", name)
		}
	}
}

// TestServePDLKernelsListed checks that servePDLKernels names exactly the
// serve.cu entry points that wait, so the host launches with programmatic
// stream serialization only kernels that synchronize, and every kernel
// written to synchronize is launched that way.
func TestServePDLKernelsListed(t *testing.T) {
	src := preprocessServeCU(t, "CUDAPROFILE_DISABLE=1", servePDLDefine, "__CUDA_ARCH__=900")
	var waiting []string
	for _, m := range regexp.MustCompile(`extern "C" __global__ void (?:__launch_bounds__\(\d+\) )?(\w+)\(`).FindAllStringSubmatch(src, -1) {
		if strings.Contains(serveCUFunction(t, src, servePDLBody(m[1])), "griddepcontrol.wait") {
			waiting = append(waiting, m[1])
		}
	}
	want := slices.Sorted(slices.Values(servePDLKernels))
	slices.Sort(waiting)
	if !slices.Equal(waiting, want) {
		t.Errorf("kernels that wait: %v\nservePDLKernels: %v", waiting, want)
	}
}

// TestServePDLOnlyWhenEnabled checks that the PDL instructions appear only
// with SERVE_ENABLE_PDL on sm_90 or later.
func TestServePDLOnlyWhenEnabled(t *testing.T) {
	for _, tt := range []struct {
		name    string
		defines []string
		want    bool
	}{
		{"default", []string{"CUDAPROFILE_DISABLE=1", "__CUDA_ARCH__=900"}, false},
		{"sm_89", []string{"CUDAPROFILE_DISABLE=1", servePDLDefine, "__CUDA_ARCH__=890"}, false},
		{"host pass", []string{"CUDAPROFILE_DISABLE=1", servePDLDefine}, false},
		{"sm_90", []string{"CUDAPROFILE_DISABLE=1", servePDLDefine, "__CUDA_ARCH__=900"}, true},
		{"sm_121", []string{"CUDAPROFILE_DISABLE=1", servePDLDefine, "__CUDA_ARCH__=1210"}, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			src := preprocessServeCU(t, tt.defines...)
			for _, insn := range []string{"griddepcontrol.wait", "griddepcontrol.launch_dependents", "prefetch.global.L1"} {
				if got := strings.Contains(src, insn); got != tt.want {
					t.Errorf("%s present = %v, want %v", insn, got, tt.want)
				}
			}
		})
	}
}

func TestServePDLKernelOptions(t *testing.T) {
	flags, err := nvrtcx.CompileFlags(servePDLKernelOptions(nvrtcx.WithPhysicalArch(12, 1))...)
	if err != nil {
		t.Fatal(err)
	}
	var defines []string
	for _, f := range flags {
		if strings.HasPrefix(f, "-D") {
			defines = append(defines, f)
		}
	}
	if want := []string{"-DCUDAPROFILE_DISABLE=1", "-D" + servePDLDefine}; !slices.Equal(defines, want) {
		t.Errorf("defines %v, want %v", defines, want)
	}
}

func TestCheckServePDL(t *testing.T) {
	for _, tt := range []struct {
		major, minor int
		instrumented bool
		ok           bool
	}{
		{8, 9, false, false},
		{9, 0, false, true},
		{12, 1, false, true},
		{12, 1, true, false},
	} {
		err := checkServePDL(tt.major, tt.minor, tt.instrumented)
		if (err == nil) != tt.ok {
			t.Errorf("checkServePDL(%d, %d, %v) = %v, want ok %v", tt.major, tt.minor, tt.instrumented, err, tt.ok)
		}
	}
}

func TestStripServePDL(t *testing.T) {
	const in = "a; SERVE_PDL_PREFETCH(f((int)x, g(y))) SERVE_PDL_WAIT()\nb; SERVE_PDL_LAUNCH_DEPENDENTS() c\n"
	if got, want := stripServePDL(in), "a;\nb; c\n"; got != want {
		t.Errorf("stripServePDL = %q, want %q", got, want)
	}
}
