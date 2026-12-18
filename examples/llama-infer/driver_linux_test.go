package main

import (
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/ebitengine/purego"
	"github.com/tmc/lib/nvidia/driver"
)

// missingCUDADriver reports whether every default lookup failed because
// libcuda itself was absent. A broken driver or explicit path is an error.
func missingCUDADriver(err error) bool {
	load, ok := errors.AsType[*driver.LibraryError](err)
	if !ok || load.Library != "libcuda" || load.Path != "" || len(load.Attempts) == 0 {
		return false
	}
	// dlerror is localized and libc-specific. Ask the same loader for
	// the diagnostic for an absent file, including its spelling of the
	// path. A missing dependency names a different file.
	const probe = "/proc/self/fd/-1"
	h, err := purego.Dlopen(probe, purego.RTLD_LAZY|purego.RTLD_GLOBAL)
	if err == nil {
		purego.Dlclose(h)
		return false
	}
	return allMissing(load.Attempts, probe, err.Error())
}

func allMissing(attempts []driver.LibraryAttempt, probe, diagnostic string) bool {
	before, after, ok := strings.Cut(diagnostic, probe)
	if !ok || after == "" {
		return false
	}
	for _, a := range attempts {
		if a.Name == "" || a.Err == nil || a.Err.Error() != before+a.Name+after {
			return false
		}
	}
	return true
}

func TestMissingCUDADriver(t *testing.T) {
	const name = "libcuda.so.1"
	probe := t.TempDir() + "/missing.so"
	_, err := purego.Dlopen(probe, purego.RTLD_LAZY)
	if err == nil || !strings.Contains(err.Error(), probe) {
		t.Fatalf("missing library probe: %v", err)
	}
	absent := func(path string) string { return strings.Replace(err.Error(), probe, path, 1) }
	load := func(path string, messages ...string) error {
		e := &driver.LibraryError{Library: "libcuda", Path: path}
		for _, msg := range messages {
			e.Attempts = append(e.Attempts, driver.LibraryAttempt{Name: name, Err: errors.New(msg)})
		}
		return fmt.Errorf("cuda initialization: %w", e)
	}
	for _, tt := range []struct {
		name string
		err  error
		want bool
	}{
		{"missing", load("", absent(name)), true},
		{"explicit", load(name, absent(name)), false},
		{"dependency", load("", absent("libother.so")), false},
		{"broken", load("", name+": invalid ELF header", absent(name)), false},
		{"unknown", load("", ""), false},
		{"no attempts", load(""), false},
		{"initialization", errors.New("driver initialization failed"), false},
	} {
		if got := missingCUDADriver(tt.err); got != tt.want {
			t.Errorf("%s: missingCUDADriver(%v) = %v, want %v", tt.name, tt.err, got, tt.want)
		}
	}
}

func TestMissingLibraryDiagnostics(t *testing.T) {
	for _, format := range []string{
		"%s: cannot open shared object file: No such file or directory",
		"Error loading shared library %s: No such file or directory",
		"%s: Kann die Shared-Object-Datei nicht öffnen: Datei oder Verzeichnis nicht gefunden",
	} {
		diagnostic := fmt.Sprintf(format, "probe")
		attempts := []driver.LibraryAttempt{{Name: "libcuda.so.1", Err: fmt.Errorf(format, "libcuda.so.1")}}
		if !allMissing(attempts, "probe", diagnostic) {
			t.Errorf("did not recognize %q", diagnostic)
		}
		attempts[0].Err = fmt.Errorf(format, "libother.so")
		if allMissing(attempts, "probe", diagnostic) {
			t.Errorf("accepted missing dependency for %q", diagnostic)
		}
	}
}
