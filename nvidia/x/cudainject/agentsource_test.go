package cudainject_test

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudainject"
)

// stubToolchain returns a directory holding a compiler named cc that
// records its arguments, one per line, in the returned argv file and
// writes its -o output, and a CUDA toolkit directory that has cupti.h
// for target.
func stubToolchain(t *testing.T, target string) (bin, home, argv string) {
	t.Helper()
	root := t.TempDir()
	bin = filepath.Join(root, "bin")
	home = filepath.Join(root, "cuda")
	argv = filepath.Join(root, "argv")
	include := filepath.Join(home, "targets", target, "include")
	for _, dir := range []string{bin, include} {
		if err := os.MkdirAll(dir, 0700); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(include, "cupti.h"), nil, 0600); err != nil {
		t.Fatal(err)
	}
	script := "#!/bin/sh\nset -eu\nprintf '%s\\n' \"$@\" > '" + argv + "'\nwhile [ \"$1\" != -o ]; do shift; done\nshift\nprintf fixture > \"$1\"\n"
	if err := os.WriteFile(filepath.Join(bin, "cc"), []byte(script), 0700); err != nil {
		t.Fatal(err)
	}
	return bin, home, argv
}

// runBuildScript runs dir/build.sh with env added to a minimal
// environment whose PATH is bin and the system directories.
func runBuildScript(t *testing.T, dir, bin string, env ...string) (string, error) {
	t.Helper()
	cmd := exec.Command("/bin/sh", filepath.Join(dir, "build.sh"))
	cmd.Env = append([]string{"PATH=" + bin + ":/usr/bin:/bin"}, env...)
	out, err := cmd.CombinedOutput()
	return string(out), err
}

func TestBuildScriptMatchesAgentArguments(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX shell fixture")
	}
	revision, err := cudainject.SourceRevision()
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name, target string
		separate     bool
	}{
		{"arm64", "sbsa-linux", false},
		{"amd64", "x86_64-linux", false},
		{"separate cupti", "sbsa-linux", true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			bin, home, argv := stubToolchain(t, tt.target)
			dir := filepath.Join(t.TempDir(), "agent")
			got, err := cudainject.WriteAgentSource(dir)
			if err != nil {
				t.Fatal(err)
			}
			if got != revision {
				t.Fatalf("WriteAgentSource revision %s, SourceRevision %s", got, revision)
			}
			options := cudainject.BuildOptions{CUDAHome: home, Directory: dir, Target: tt.target}
			env := []string{"CUDA_HOME=" + home, "TARGET=" + tt.target}
			if tt.separate {
				options.CUPTIInclude = filepath.Join(home, "separate include")
				options.CUPTILibrary = filepath.Join(home, "separate lib")
				env = append(env, "CUPTI_INCLUDE="+options.CUPTIInclude, "CUPTI_LIB="+options.CUPTILibrary)
			}
			want, err := cudainject.AgentArguments(options)
			if err != nil {
				t.Fatal(err)
			}
			out, err := runBuildScript(t, dir, bin, env...)
			if err != nil {
				t.Fatalf("build.sh: %v\n%s", err, out)
			}
			data, err := os.ReadFile(argv)
			if err != nil {
				t.Fatal(err)
			}
			if got := strings.Split(strings.TrimSuffix(string(data), "\n"), "\n"); !slices.Equal(got, want) {
				t.Errorf("build.sh ran the compiler with\n\t%q\nAgentArguments returns\n\t%q", got, want)
			}
			if define := `-DCUDAPROF_AGENT_REVISION="` + revision + `"`; !slices.Contains(want, define) {
				t.Errorf("arguments %q lack %s", want, define)
			}
			for _, inc := range []string{"-I" + filepath.Join(home, "targets", tt.target, "include"), "-I" + filepath.Join(home, "include"), "-L" + filepath.Join(home, "targets", tt.target, "lib")} {
				if !slices.Contains(want, inc) {
					t.Errorf("arguments %q lack %s", want, inc)
				}
			}
			if line := "built " + filepath.Join(dir, "cupti_agent.so") + " revision " + revision + "\n"; !strings.HasSuffix(out, line) {
				t.Errorf("build.sh output %q does not end with %q", out, line)
			}
			if b, err := os.ReadFile(filepath.Join(dir, "cupti_agent.so")); err != nil || string(b) != "fixture" {
				t.Errorf("agent output: %q, %v", b, err)
			}
		})
	}
}

// TestBuildScriptStampsWhatItCompiles edits a written source and checks
// that the script no longer stamps the revision of the embedded sources.
func TestBuildScriptStampsWhatItCompiles(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX shell fixture")
	}
	revision, err := cudainject.SourceRevision()
	if err != nil {
		t.Fatal(err)
	}
	bin, home, argv := stubToolchain(t, "sbsa-linux")
	dir := filepath.Join(t.TempDir(), "agent")
	if _, err := cudainject.WriteAgentSource(dir); err != nil {
		t.Fatal(err)
	}
	f, err := os.OpenFile(filepath.Join(dir, "cupti_memory.h"), os.O_APPEND|os.O_WRONLY, 0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.WriteString("/* edited */\n"); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	if out, err := runBuildScript(t, dir, bin, "CUDA_HOME="+home, "TARGET=sbsa-linux"); err != nil {
		t.Fatalf("build.sh: %v\n%s", err, out)
	}
	data, err := os.ReadFile(argv)
	if err != nil {
		t.Fatal(err)
	}
	stamp := regexp.MustCompile(`(?m)^-DCUDAPROF_AGENT_REVISION="(sources-[0-9a-f]{64})"$`).FindSubmatch(data)
	if stamp == nil {
		t.Fatalf("no source revision in compiler arguments:\n%s", data)
	}
	if string(stamp[1]) == revision {
		t.Errorf("edited sources were stamped %s, the revision of the unedited sources", revision)
	}
}

func TestBuildScriptRefusals(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX shell fixture")
	}
	bin, home, argv := stubToolchain(t, "sbsa-linux")
	empty := t.TempDir()
	dir := filepath.Join(t.TempDir(), "agent")
	if _, err := cudainject.WriteAgentSource(dir); err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name string
		env  []string
		want string
	}{
		{"no compiler", []string{"CUDA_HOME=" + home, "TARGET=sbsa-linux", "CC=no-such-compiler"},
			"build.sh: C compiler no-such-compiler not found; set CC\n"},
		{"no cupti header", []string{"CUDA_HOME=" + empty, "TARGET=sbsa-linux"},
			"build.sh: cupti.h not found in " + empty + "/targets/sbsa-linux/include or " + empty + "/include; set CUDA_HOME to a CUDA toolkit, or CUPTI_INCLUDE and CUPTI_LIB to a CUPTI installed outside it\n"},
		{"header for another target", []string{"CUDA_HOME=" + home, "TARGET=x86_64-linux"},
			"build.sh: cupti.h not found in " + home + "/targets/x86_64-linux/include or " + home + "/include; set CUDA_HOME to a CUDA toolkit, or CUPTI_INCLUDE and CUPTI_LIB to a CUPTI installed outside it\n"},
		{"half a cupti pair", []string{"CUDA_HOME=" + home, "TARGET=sbsa-linux", "CUPTI_INCLUDE=" + empty},
			"build.sh: CUPTI_INCLUDE and CUPTI_LIB must be set together\n"},
		{"unknown target", []string{"CUDA_HOME=" + home, "TARGET=riscv64-linux"},
			"build.sh: unsupported target riscv64-linux; set TARGET to x86_64-linux or sbsa-linux\n"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			out, err := runBuildScript(t, dir, bin, tt.env...)
			if err == nil {
				t.Fatalf("build.sh succeeded:\n%s", out)
			}
			if out != tt.want {
				t.Errorf("build.sh printed\n\t%q\nwant\n\t%q", out, tt.want)
			}
			if _, err := os.Stat(argv); !os.IsNotExist(err) {
				t.Errorf("the compiler ran: %v", err)
			}
			if _, err := os.Stat(filepath.Join(dir, "cupti_agent.so")); !os.IsNotExist(err) {
				t.Errorf("an agent was written: %v", err)
			}
		})
	}
}

func TestWriteAgentSourceRefusals(t *testing.T) {
	if _, err := cudainject.WriteAgentSource("relative"); err == nil {
		t.Error("relative directory accepted")
	}
	if _, err := cudainject.WriteAgentSource(t.TempDir()); err == nil {
		t.Error("existing directory accepted")
	}
}

func ExampleIsSourceRevision() {
	fmt.Println(cudainject.IsSourceRevision("sources-9f2c"), cudainject.IsSourceRevision("6ac49d9e8"))
	// Output: true false
}

func ExampleWriteAgentSource() {
	parent, err := os.MkdirTemp("", "cudainject-example")
	if err != nil {
		fmt.Println(err)
		return
	}
	defer os.RemoveAll(parent)
	dir := filepath.Join(parent, "agent")
	revision, err := cudainject.WriteAgentSource(dir)
	if err != nil {
		fmt.Println(err)
		return
	}
	want, _ := cudainject.SourceRevision()
	fmt.Println(revision == want, cudainject.IsSourceRevision(revision))
	entries, _ := os.ReadDir(dir)
	for _, e := range entries {
		fmt.Println(e.Name())
	}
	// Output:
	// true true
	// api_referenced.h
	// build.sh
	// cupti_agent.c
	// cupti_dependency.h
	// cupti_memory.h
	// cupti_metrics.h
}
