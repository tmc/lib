package main

import (
	"bytes"
	"strings"
	"testing"
)

func TestDispatchAndUsage(t *testing.T) {
	var out, errBuf bytes.Buffer
	if code := run([]string{"help"}, &out, &errBuf); code != 0 {
		t.Fatalf("help exit = %d, want 0", code)
	}
	for name := range subcommands {
		if !strings.Contains(out.String(), "  "+name+" ") {
			t.Errorf("usage missing subcommand %q", name)
		}
	}
	out.Reset()
	errBuf.Reset()
	if code := run([]string{"unknown-subcommand"}, &out, &errBuf); code != 2 {
		t.Fatalf("unknown exit = %d, want 2", code)
	}
}
