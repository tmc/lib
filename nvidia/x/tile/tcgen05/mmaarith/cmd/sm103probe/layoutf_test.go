package main

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

func TestRandomLayoutFHostEmu(t *testing.T) {
	if _, err := hostemu.Compiler(); err != nil {
		t.Skip(err)
	}
	if err := verifyLayoutF(t.Context(), layoutFCases()); err != nil {
		t.Fatal(err)
	}
}
