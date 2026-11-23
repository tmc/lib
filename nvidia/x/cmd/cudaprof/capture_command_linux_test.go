package main

import (
	"os"
	"testing"
)

func TestProcessStarted(t *testing.T) {
	a, b := processStarted(os.Getpid()), processStarted(os.Getpid())
	if a == "" || a != b {
		t.Fatalf("processStarted(self) = %q then %q, want one nonempty value", a, b)
	}
	if got := processStarted(-1); got != "" {
		t.Errorf("processStarted(-1) = %q, want empty", got)
	}
}
