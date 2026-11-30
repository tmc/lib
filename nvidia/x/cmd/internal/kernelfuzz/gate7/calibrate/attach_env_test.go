package main

import (
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/attachenv"
)

func TestAttachLoaderEnv(t *testing.T) {
	for _, tt := range []struct {
		name         string
		preload      string
		injection    string
		withoutNVBit bool
		wantOK       bool
	}{
		{"preload-retained", "fixture.so", "", false, true},
		{"preload-stripped", "", "", false, true},
		{"unexpected-injection", "", "fixture.so", false, false},
		{"route-a", "", "", true, true},
		{"route-a-unexpected-preload", "fixture.so", "", true, false},
		{"route-a-unexpected-injection", "", "fixture.so", true, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("LD_PRELOAD", tt.preload)
			t.Setenv("CUDA_INJECTION64_PATH", tt.injection)
			err := attachenv.Check(os.Getenv, tt.withoutNVBit)
			if got := err == nil; got != tt.wantOK {
				t.Fatalf("attachenv.Check = %v, want ok = %t", err, tt.wantOK)
			}
		})
	}
}
