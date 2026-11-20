package main

import (
	"bytes"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// agentStub puts a compiler named stubcc on PATH. It records its
// arguments, one per line, in the returned argv file, and writes as its
// -o output the revision marker a real agent carries: the revision it was
// given, or $STUB_REVISION when that is set. home is a CUDA toolkit
// directory holding cupti.h for sbsa-linux.
func agentStub(t *testing.T) (home, argv string) {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("POSIX shell fixture")
	}
	root := t.TempDir()
	bin := filepath.Join(root, "bin")
	home = filepath.Join(root, "cuda")
	argv = filepath.Join(root, "argv")
	include := filepath.Join(home, "targets", "sbsa-linux", "include")
	for _, dir := range []string{bin, include} {
		if err := os.MkdirAll(dir, 0700); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(include, "cupti.h"), nil, 0600); err != nil {
		t.Fatal(err)
	}
	script := `#!/bin/sh
set -eu
printf '%s\n' "$@" > '` + argv + `'
rev=
out=
while [ "$#" -gt 0 ]; do
	case $1 in
	-DCUDAPROF_AGENT_REVISION=*)
		rev=${1#-DCUDAPROF_AGENT_REVISION=\"}
		rev=${rev%\"} ;;
	-o)
		shift
		out=$1 ;;
	esac
	shift
done
printf 'cudaprof_agent_revision=%s\000' "${STUB_REVISION:-$rev}" > "$out"
`
	if err := os.WriteFile(filepath.Join(bin, "stubcc"), []byte(script), 0700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("CC", "")
	t.Setenv("CUDA_HOME", "")
	return home, argv
}

// agentCommandLine is the compiler command for a toolkit at home and
// sources in dir, written out rather than taken from the code under test.
func agentCommandLine(t *testing.T, home, dir string) []string {
	t.Helper()
	revision, err := cudaprof.SourceRevision()
	if err != nil {
		t.Fatal(err)
	}
	if !regexp.MustCompile(`^sources-[0-9a-f]{64}$`).MatchString(revision) {
		t.Fatalf("source revision %q is not sources- and a SHA-256", revision)
	}
	return []string{
		"-std=c11", "-O2", "-fPIC", "-shared",
		`-DCUDAPROF_AGENT_REVISION="` + revision + `"`,
		"-I" + home + "/targets/sbsa-linux/include",
		"-I" + home + "/include",
		"-I" + dir,
		dir + "/cupti_agent.c",
		"-o", dir + "/cupti_agent.so",
		"-L" + home + "/targets/sbsa-linux/lib",
		"-L" + home + "/lib64",
		"-lcupti", "-lpthread",
	}
}

func TestAgentBuildRunsTheCompiler(t *testing.T) {
	home, argv := agentStub(t)
	dir := filepath.Join(t.TempDir(), "agent")
	var out bytes.Buffer
	if err := runAgentCommand([]string{"-build", "-cc", "stubcc", "-cuda-home", home, "-target", "sbsa-linux", "-o", dir}, &out); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(argv)
	if err != nil {
		t.Fatal(err)
	}
	want := agentCommandLine(t, home, dir)
	if got := strings.Split(strings.TrimSuffix(string(data), "\n"), "\n"); !slices.Equal(got, want) {
		t.Errorf("compiler ran with\n\t%q\nwant\n\t%q", got, want)
	}
	revision, _ := cudaprof.SourceRevision()
	if line := "built " + filepath.Join(dir, "cupti_agent.so") + " revision " + revision + "\n"; !strings.HasSuffix(out.String(), line) {
		t.Errorf("output %q does not end with %q", out.String(), line)
	}
	for _, name := range []string{"cupti_agent.c", "api_referenced.h", "cupti_memory.h", "cupti_dependency.h", "cupti_metrics.h", "cupti_plan.h", "build.sh", "build.log", "cupti_agent.so"} {
		if _, err := os.Stat(filepath.Join(dir, name)); err != nil {
			t.Error(err)
		}
	}
	// The agent the command built is one capture accepts, also from a
	// cudaprof that knows its own commit.
	if err := checkAgentPair(producerIdentity{Revision: "6ac49d9e81c9295dc3100fd349c36cccaae9952a"}, identifyExecutable(filepath.Join(dir, "cupti_agent.so")), revision); err != nil {
		t.Errorf("built agent refused: %v", err)
	}
}

// TestAgentBuildChecksTheStamp builds with a compiler that stamps a
// revision other than the one it was given.
func TestAgentBuildChecksTheStamp(t *testing.T) {
	home, _ := agentStub(t)
	t.Setenv("STUB_REVISION", "sources-00")
	dir := filepath.Join(t.TempDir(), "agent")
	err := runAgentCommand([]string{"-build", "-cc", "stubcc", "-cuda-home", home, "-target", "sbsa-linux", "-o", dir}, &bytes.Buffer{})
	if err == nil || !strings.Contains(err.Error(), `carries revision "sources-00", not sources-`) {
		t.Fatalf("err = %v, want a refusal naming both revisions", err)
	}
}

func TestAgentWritesSourcesAndCommand(t *testing.T) {
	home, argv := agentStub(t)
	dir := filepath.Join(t.TempDir(), "agent")
	var out bytes.Buffer
	if err := runAgentCommand([]string{"-cuda-home", home, "-target", "sbsa-linux", "-o", dir}, &out); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(argv); !os.IsNotExist(err) {
		t.Fatalf("the compiler ran without -build: %v", err)
	}
	revision, _ := cudaprof.SourceRevision()
	want := "wrote " + dir + ": api_referenced.h build.sh cupti_agent.c cupti_dependency.h cupti_memory.h cupti_metrics.h cupti_plan.h\n" +
		"revision " + revision + "\n" +
		"to build, where there is a C compiler and the CUDA toolkit (no Go, no git):\n" +
		"\tCUDA_HOME=" + home + " TARGET=sbsa-linux sh " + dir + "/build.sh\n" +
		"which runs:\n" +
		"\tcc " + strings.Join(agentCommandLine(t, home, dir), " ") + "\n"
	want = strings.Replace(want, `-DCUDAPROF_AGENT_REVISION="`+revision+`"`, `'-DCUDAPROF_AGENT_REVISION="`+revision+`"'`, 1)
	if got := out.String(); !strings.HasPrefix(got, want) {
		t.Errorf("output\n%s\nwant prefix\n%s", got, want)
	}
	if !strings.Contains(out.String(), "cudaprof capture --inject "+dir+"/cupti_agent.so") {
		t.Errorf("output does not say how to capture with the agent:\n%s", out.String())
	}
}

func TestAgentRefusals(t *testing.T) {
	home, argv := agentStub(t)
	empty := t.TempDir()
	tests := []struct {
		name string
		args []string
		want string
	}{
		{"no compiler", []string{"-build", "-cc", "no-such-compiler", "-cuda-home", home, "-target", "sbsa-linux"},
			"agent: C compiler no-such-compiler not found; pass -cc or set CC"},
		{"no cupti header", []string{"-build", "-cc", "stubcc", "-cuda-home", empty, "-target", "sbsa-linux"},
			"agent: cupti.h not found in " + empty + "/targets/sbsa-linux/include or " + empty + "/include; pass -cuda-home or set CUDA_HOME to a CUDA toolkit, or pass -cupti-include and -cupti-lib for a CUPTI installed outside it"},
		{"header for another target", []string{"-build", "-cc", "stubcc", "-cuda-home", home, "-target", "x86_64-linux"},
			"agent: cupti.h not found in " + home + "/targets/x86_64-linux/include or " + home + "/include; pass -cuda-home or set CUDA_HOME to a CUDA toolkit, or pass -cupti-include and -cupti-lib for a CUPTI installed outside it"},
		{"half a cupti pair", []string{"-build", "-cc", "stubcc", "-cuda-home", home, "-target", "sbsa-linux", "-cupti-include", empty},
			"agent: cudainject: CUPTI include and library directories must be supplied together"},
		{"unknown target", []string{"-cuda-home", home, "-target", "riscv64-linux"},
			"agent: cudainject: unsupported agent target"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dir := filepath.Join(t.TempDir(), "agent")
			err := runAgentCommand(append(tt.args, "-o", dir), &bytes.Buffer{})
			if err == nil || err.Error() != tt.want {
				t.Errorf("err = %v\nwant  %s", err, tt.want)
			}
			if _, err := os.Stat(dir); !os.IsNotExist(err) {
				t.Errorf("the directory was created before the refusal: %v", err)
			}
			if _, err := os.Stat(argv); !os.IsNotExist(err) {
				t.Errorf("the compiler ran: %v", err)
			}
		})
	}
}

func TestAgentRevisionFlag(t *testing.T) {
	var out bytes.Buffer
	if err := runAgentCommand([]string{"-revision"}, &out); err != nil {
		t.Fatal(err)
	}
	revision, _ := cudaprof.SourceRevision()
	if out.String() != revision+"\n" {
		t.Errorf("printed %q, want %q", out.String(), revision+"\n")
	}
}

// writeAgentFile writes a file carrying the revision marker of an agent
// built at revision.
func writeAgentFile(t *testing.T, revision string) *executableIdentity {
	t.Helper()
	path := filepath.Join(t.TempDir(), agentName)
	if err := os.WriteFile(path, []byte(agentRevisionTag+revision+"\x00"), 0600); err != nil {
		t.Fatal(err)
	}
	return identifyExecutable(path)
}

func TestCheckAgentPairSourceRevision(t *testing.T) {
	own, err := cudaprof.SourceRevision()
	if err != nil {
		t.Fatal(err)
	}
	other := "sources-" + strings.Repeat("0", 64)
	commit := producerIdentity{Revision: "6ac49d9e81c9295dc3100fd349c36cccaae9952a"}
	tests := []struct {
		name     string
		producer producerIdentity
		agent    string // "" for no agent file
		journal  string
		want     string // substring of the error, "" for none
	}{
		{"own sources, cudaprof at a commit", commit, own, "", ""},
		{"own sources, cudaprof without a commit", producerIdentity{}, own, own, ""},
		{"own sources in the journal only", commit, "", own, ""},
		{"other sources", commit, other, "", "agent revision \"" + other + "\""},
		{"other sources, cudaprof without a commit", producerIdentity{}, other, "", "is not " + own},
		{"other sources in the journal", commit, own, other, "journal agent revision \"" + other + "\""},
		{"other sources in the journal only", producerIdentity{}, "", other, "journal agent revision"},
		{"commit agent, source journal", commit, "6ac49d9e8", own, "agent revision \"6ac49d9e8\""},
		{"commit agent and journal are untouched", commit, "6ac49d9e8", "6ac49d9e8-dirty", ""},
		{"commit mismatch is still refused", commit, "311a19e5f", "", "does not match cudaprof revision"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var agent *executableIdentity
			if tt.agent != "" {
				agent = writeAgentFile(t, tt.agent)
				if !agent.AgentRevisionStamped || agent.AgentRevision != tt.agent {
					t.Fatalf("fixture agent identified as %+v", agent)
				}
			}
			err := checkAgentPair(tt.producer, agent, tt.journal)
			switch {
			case tt.want == "" && err != nil:
				t.Errorf("refused: %v", err)
			case tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)):
				t.Errorf("err = %v, want one containing %q", err, tt.want)
			}
		})
	}
}
