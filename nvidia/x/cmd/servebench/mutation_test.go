package main

import (
	"bufio"
	"bytes"
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"golang.org/x/tools/txtar"
	"rsc.io/script"

	"github.com/tmc/lib/nvidia/x/cudadiag"
)

// Compile-time check that servebench.SystemInfo has the exact same struct layout
// and field tags as cudadiag.SystemInfo while keeping servebench's non-test
// sources stdlib-only.
var _ = cudadiag.SystemInfo(SystemInfo{})

// TestMutation builds servebench with a wrong TTFT computation and checks
// that testdata/script/ttft.txt fails against it. The copy is built as its
// own module, which also checks the command needs only the standard
// library, nvidia/x/goodput and nvidia/x/agenttrace.
func TestMutation(t *testing.T) {
	if testing.Short() {
		t.Skip("builds a mutated binary per case")
	}
	tests := []struct {
		name     string
		file     string
		old, new string
	}{
		{
			// The role-only chunk a chat server sends first is taken
			// as the first token.
			name: "role-chunk-is-first-token",
			file: "client.go",
			old:  "if ttft == 0 && hasText {",
			new:  "if ttft == 0 {",
		},
		{
			// The clock starts when the response headers arrive,
			// which hides queueing and prefill on servers that send
			// headers with the first token.
			name: "clock-starts-at-headers",
			file: "client.go",
			old:  "start := time.Now()\n\tresp, err := client.Do(req)\n",
			new:  "resp, err := client.Do(req)\n\tstart := time.Now()\n",
		},
	}
	ar, err := txtar.ParseFile("testdata/script/ttft.txt")
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			src := t.TempDir()
			copySources(t, src)
			path := filepath.Join(src, tt.file)
			data, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			if n := bytes.Count(data, []byte(tt.old)); n != 1 {
				t.Fatalf("mutation site %q found %d times in %s, want 1", tt.old, n, tt.file)
			}
			data = bytes.Replace(data, []byte(tt.old), []byte(tt.new), 1)
			if err := os.WriteFile(path, data, 0o666); err != nil {
				t.Fatal(err)
			}
			bin := buildServebench(t, src)

			engine, env := scriptEngine(t, bin)
			work := t.TempDir()
			for _, f := range ar.Files {
				if err := os.WriteFile(filepath.Join(work, f.Name), f.Data, 0o666); err != nil {
					t.Fatal(err)
				}
			}
			s, err := script.NewState(context.Background(), work, append(env, "WORK="+work))
			if err != nil {
				t.Fatal(err)
			}
			var log strings.Builder
			err = engine.Execute(s, "ttft.txt", bufio.NewReader(bytes.NewReader(ar.Comment)), &log)
			if err == nil {
				t.Fatalf("ttft.txt passed against the mutated binary:\n%s", log.String())
			}
			if !strings.Contains(err.Error(), "summary.ttft.") {
				t.Fatalf("ttft.txt failed, but not on a TTFT check: %v", err)
			}
			t.Logf("killed: %v", err)
		})
	}
}

// copySources copies the command's non-test Go files to dir as a module
// whose only requirements are copies of nvidia/x/goodput and
// nvidia/x/agenttrace.
func copySources(t *testing.T, dir string) {
	t.Helper()
	copyPackage(t, ".", dir, "")
	if err := os.WriteFile(filepath.Join(dir, "go.mod"), []byte(servebenchMod), 0o666); err != nil {
		t.Fatal(err)
	}
	for _, pkg := range []string{"goodput", "agenttrace"} {
		copyPackage(t, filepath.Join("../..", pkg), filepath.Join(dir, pkg), "github.com/tmc/lib/nvidia/x/"+pkg)
	}
}

// copyPackage copies the non-test Go files of src to dst and, if module
// is not empty, writes a go.mod naming it.
func copyPackage(t *testing.T, src, dst, module string) {
	t.Helper()
	if err := os.MkdirAll(dst, 0o777); err != nil {
		t.Fatal(err)
	}
	names, err := filepath.Glob(filepath.Join(src, "*.go"))
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range names {
		if strings.HasSuffix(name, "_test.go") {
			continue
		}
		data, err := os.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dst, filepath.Base(name)), data, 0o666); err != nil {
			t.Fatal(err)
		}
	}
	if module == "" {
		return
	}
	if err := os.WriteFile(filepath.Join(dst, "go.mod"), []byte("module "+module+"\n\ngo 1.26\n"), 0o666); err != nil {
		t.Fatal(err)
	}
}

// servebenchMod is the go.mod of a copy of the command: the goodput and
// agenttrace packages are its only requirements.
const servebenchMod = `module servebench

go 1.26

require (
	github.com/tmc/lib/nvidia/x/agenttrace v0.0.0
	github.com/tmc/lib/nvidia/x/goodput v0.0.0
)

replace (
	github.com/tmc/lib/nvidia/x/agenttrace => ./agenttrace
	github.com/tmc/lib/nvidia/x/goodput => ./goodput
)
`
