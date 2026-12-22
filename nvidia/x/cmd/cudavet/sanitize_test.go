package main

import (
	"bytes"
	"strings"
	"testing"
)

func TestRunSanitizeCLI(t *testing.T) {
	t.Parallel()
	var stdout, stderr bytes.Buffer
	if code := runSanitize([]string{"-h"}, &stdout, &stderr); code != 0 {
		t.Fatalf("-h exit = %d, want 0 (stderr=%s)", code, stderr.String())
	}
	if !strings.Contains(stderr.String(), "cudavet sanitize") {
		t.Fatalf("expected usage in stderr, got %q", stderr.String())
	}

	stderr.Reset()
	if code := runSanitize([]string{"-tool", "bogus", "true"}, &stdout, &stderr); code != 2 {
		t.Fatalf("bad -tool exit = %d, want 2", code)
	}
	if !strings.Contains(stderr.String(), "unknown -tool") {
		t.Fatalf("expected unknown -tool error, got %q", stderr.String())
	}
}
