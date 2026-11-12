package main

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
)

// TestFindAgent checks where the command looks for the injected agent when
// no path was given: beside itself first, because a toolchain installed
// together belongs together, and then where go install puts binaries.
func TestFindAgent(t *testing.T) {
	dir := t.TempDir()
	exeDir := filepath.Join(dir, "exe")
	gobin := filepath.Join(dir, "gobin")
	gopath := filepath.Join(dir, "gopath")
	home := filepath.Join(dir, "home")
	for _, d := range []string{exeDir, gobin, filepath.Join(gopath, "bin"), filepath.Join(home, "go", "bin")} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	write := func(dir string) string {
		path := filepath.Join(dir, agentName)
		if err := os.WriteFile(path, []byte("agent"), 0o644); err != nil {
			t.Fatal(err)
		}
		return path
	}

	env := func(m map[string]string) func(string) string {
		return func(k string) string { return m[k] }
	}
	for _, tt := range []struct {
		name  string
		build func() string // returns the path the search must find
		env   map[string]string
	}{{
		name:  "beside the command",
		build: func() string { return write(exeDir) },
		env:   map[string]string{"GOBIN": gobin, "HOME": home},
	}, {
		name:  "in GOBIN",
		build: func() string { return write(gobin) },
		env:   map[string]string{"GOBIN": gobin, "GOPATH": gopath, "HOME": home},
	}, {
		name:  "in GOPATH bin",
		build: func() string { return write(filepath.Join(gopath, "bin")) },
		env:   map[string]string{"GOPATH": gopath, "HOME": home},
	}, {
		name:  "in the default GOPATH bin",
		build: func() string { return write(filepath.Join(home, "go", "bin")) },
		env:   map[string]string{"HOME": home},
	}} {
		t.Run(tt.name, func(t *testing.T) {
			want := tt.build()
			defer os.Remove(want)
			if got := findAgent(exeDir, env(tt.env)); got != want {
				t.Errorf("findAgent = %q, want %q", got, want)
			}
		})
	}

	t.Run("nowhere", func(t *testing.T) {
		if got := findAgent(exeDir, env(map[string]string{"GOBIN": gobin, "HOME": home})); got != "" {
			t.Errorf("findAgent = %q, want no candidate", got)
		}
	})

	// A GOBIN naming a directory holding something else must not be taken
	// for the agent, and a GOPATH left unset must not send the search to
	// bin of the empty path.
	t.Run("a directory named like the agent", func(t *testing.T) {
		if err := os.MkdirAll(filepath.Join(gobin, agentName), 0o755); err != nil {
			t.Fatal(err)
		}
		defer os.Remove(filepath.Join(gobin, agentName))
		if got := findAgent(exeDir, env(map[string]string{"GOBIN": gobin, "HOME": home})); got != "" {
			t.Errorf("findAgent = %q, want no candidate", got)
		}
	})
}

// TestAgentCandidates checks the paths the search for the agent tries and
// their order, which is what a capture that found no agent reports.
func TestAgentCandidates(t *testing.T) {
	dir := t.TempDir()
	exeDir := filepath.Join(dir, "exe")
	gobin := filepath.Join(dir, "gobin")
	gopath1 := filepath.Join(dir, "gopath1")
	gopath2 := filepath.Join(dir, "gopath2")
	home := filepath.Join(dir, "home")
	sep := string(filepath.ListSeparator)
	agent := func(elem ...string) string {
		return filepath.Join(append(elem, agentName)...)
	}

	for _, tt := range []struct {
		name   string
		exeDir string
		env    map[string]string
		want   []string
	}{{
		name:   "every source",
		exeDir: exeDir,
		env:    map[string]string{"GOBIN": gobin, "GOPATH": gopath1 + sep + gopath2, "HOME": home},
		want:   []string{agent(exeDir), agent(gobin), agent(gopath1, "bin"), agent(gopath2, "bin")},
	}, {
		name:   "GOBIN and the default GOPATH",
		exeDir: exeDir,
		env:    map[string]string{"GOBIN": gobin, "HOME": home},
		want:   []string{agent(exeDir), agent(gobin), agent(home, "go", "bin")},
	}, {
		name:   "the default GOPATH alone",
		exeDir: exeDir,
		env:    map[string]string{"HOME": home},
		want:   []string{agent(exeDir), agent(home, "go", "bin")},
	}, {
		name:   "empty GOPATH entries",
		exeDir: exeDir,
		env:    map[string]string{"GOPATH": sep + gopath1 + sep + sep + gopath2 + sep, "HOME": home},
		want:   []string{agent(exeDir), agent(gopath1, "bin"), agent(gopath2, "bin")},
	}, {
		name: "unknown command directory",
		env:  map[string]string{"GOBIN": gobin, "GOPATH": gopath1},
		want: []string{agent(gobin), agent(gopath1, "bin")},
	}, {
		name:   "empty environment",
		exeDir: exeDir,
		want:   []string{agent(exeDir)},
	}, {
		name: "nothing known",
	}} {
		t.Run(tt.name, func(t *testing.T) {
			got := agentCandidates(tt.exeDir, func(k string) string { return tt.env[k] })
			if !slices.Equal(got, tt.want) {
				t.Errorf("agentCandidates = %q, want %q", got, tt.want)
			}
		})
	}
}

// TestCaptureReportsAgentSearch checks that a capture refused for want of
// an agent says each path it searched, in order, and how to get one, and
// that a capture whose agent was found, named, or not wanted says neither.
func TestCaptureReportsAgentSearch(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	exeDir := filepath.Dir(exe)
	if _, err := os.Stat(filepath.Join(exeDir, agentName)); err == nil {
		t.Skipf("an agent sits beside the test binary in %s", exeDir)
	}
	dir := t.TempDir()
	gobin := filepath.Join(dir, "gobin")
	gopath1 := filepath.Join(dir, "gopath1")
	gopath2 := filepath.Join(dir, "gopath2")
	if err := os.MkdirAll(gobin, 0o755); err != nil {
		t.Fatal(err)
	}
	named := filepath.Join(dir, "named.so")
	if err := os.WriteFile(named, []byte("agent"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("CUDAPROF_INJECT", "")
	t.Setenv("CUDAPROF_AGENT", "")
	t.Setenv("GOBIN", gobin)
	t.Setenv("GOPATH", gopath1+string(filepath.ListSeparator)+gopath2)
	t.Setenv("HOME", filepath.Join(dir, "home"))

	note := "\n\tsearched for cupti_agent.so in order:" +
		"\n\t\t" + filepath.Join(exeDir, agentName) +
		"\n\t\t" + filepath.Join(gobin, agentName) +
		"\n\t\t" + filepath.Join(gopath1, "bin", agentName) +
		"\n\t\t" + filepath.Join(gopath2, "bin", agentName) +
		"\n\tbuild one with: cudaprof agent -build -o NEW_DIR, then pass --inject NEW_DIR/cupti_agent.so or copy it beside the cudaprof binary"

	for _, tt := range []struct {
		name     string
		flags    []string
		found    bool // an agent is where the search looks
		wantNote bool
	}{
		{name: "no agent", wantNote: true},
		{name: "agent found", found: true},
		{name: "agent named", flags: []string{"--inject", named}},
		{name: "injection off", flags: []string{"--no-inject"}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if tt.found {
				path := filepath.Join(gobin, agentName)
				if err := os.WriteFile(path, []byte("agent"), 0o644); err != nil {
					t.Fatal(err)
				}
				defer os.Remove(path)
			}
			sentinel := filepath.Join(t.TempDir(), "spawned")
			o, err := parseCaptureArgs(slices.Concat(tt.flags, []string{"--", "touch", sentinel}))
			if err != nil {
				t.Fatal(err)
			}
			o.DrainTimeout = 1
			result, err := runCapture(context.Background(), o)
			if err != nil {
				t.Fatal(err)
			}
			if !tt.wantNote {
				if strings.Contains(result.CaptureError, "searched for") || strings.Contains(result.CaptureError, "cudaprof agent") {
					t.Errorf("capture error = %q, want no search report", result.CaptureError)
				}
				return
			}
			const refusal = "no injection library configured"
			if !strings.HasPrefix(result.CaptureError, refusal) || !strings.HasSuffix(result.CaptureError, note) {
				t.Errorf("capture error = %q, want %q followed by %q", result.CaptureError, refusal, note)
			}
			if n := strings.Count(result.CaptureError, agentName); n != 6 {
				t.Errorf("capture error names %s %d times, want 6: %q", agentName, n, result.CaptureError)
			}
			if _, err := os.Stat(sentinel); !errors.Is(err, os.ErrNotExist) {
				t.Errorf("target was spawned without an agent: %v", err)
			}
		})
	}

	// Options that never went through the search have no paths to report.
	t.Run("no search", func(t *testing.T) {
		result, err := runCapture(context.Background(), captureOptions{command: []string{"true"}})
		if err != nil {
			t.Fatal(err)
		}
		if strings.Contains(result.CaptureError, "searched for") || strings.Contains(result.CaptureError, "cudaprof agent") {
			t.Errorf("capture error = %q, want no search report", result.CaptureError)
		}
	})
}

// TestRawCommandReportsSearchedPaths checks that record and stream, which
// look for the agent as capture does, say where they looked when they find
// none.
func TestRawCommandReportsSearchedPaths(t *testing.T) {
	t.Setenv("CUDAPROF_INJECT", "")
	gobin := t.TempDir()
	t.Setenv("GOBIN", gobin)
	t.Setenv("GOPATH", t.TempDir())
	for kind, endpoint := range map[string]string{"record": "--dir", "stream": "--socket"} {
		err := runRawCommand(kind, []string{endpoint, filepath.Join(t.TempDir(), "endpoint"), "--", "true"})
		if err == nil {
			t.Fatalf("%s with no agent returned no error", kind)
		}
		if runtime.GOOS != "linux" {
			if !strings.Contains(err.Error(), "requires Linux") {
				t.Errorf("%s: %v, want the refusal to inject off Linux", kind, err)
			}
			continue
		}
		for _, want := range []string{kind + " requires an injection library (specify --inject /path/to/agent.so or CUDAPROF_INJECT)\n", "\n\tsearched for " + agentName + " in order:", filepath.Join(gobin, agentName), "cudaprof agent -build"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("%s: error %q does not hold %q", kind, err, want)
			}
		}
	}
}
