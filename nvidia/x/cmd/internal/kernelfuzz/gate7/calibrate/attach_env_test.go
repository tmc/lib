package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/attachenv"
	"github.com/tmc/lib/nvidia/x/obs/sanpatch"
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

func TestJointSampleRejectsFailedLivenessWithAccesses(t *testing.T) {
	stats := sanpatch.Stats{ModulesPatched: 1, PatchErrors: 1, Accesses: 64}
	record := sample{
		Launch: 1, Mode: "A", Accesses: stats.Accesses, FP64Match: true,
		Snapshot: "launch-001.cov",
	}
	var out bytes.Buffer
	enc := json.NewEncoder(&out)
	err := writeJointSample(enc, record, sanpatch.CheckLiveness(stats))
	if !errors.Is(err, sanpatch.ErrLivenessFailed) || out.Len() != 0 {
		t.Fatalf("joint receipt = %q, error = %v; want no record and liveness error", out.Bytes(), err)
	}
	stats.PatchErrors = 0
	if err := writeJointSample(enc, record, sanpatch.CheckLiveness(stats)); err != nil || out.Len() == 0 {
		t.Fatalf("joint receipt = %q, error = %v; want record with healthy checker", out.Bytes(), err)
	}
}
