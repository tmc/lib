package cublaslt_test

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda/cublaslt"
)

func TestCloseNilAndZeroHandles(t *testing.T) {
	var nilEngine *cublaslt.Engine
	if err := nilEngine.Close(); err != nil {
		t.Fatalf("nil Engine.Close: %v", err)
	}
	var zeroEngine cublaslt.Engine
	if err := zeroEngine.Close(); err != nil {
		t.Fatalf("zero Engine.Close: %v", err)
	}
}
