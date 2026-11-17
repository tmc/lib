package train

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

func TestTrainKernelSpecs(t *testing.T) {
	spec, ok := kernel.LookupSpec("train/inline_adamw")
	if !ok {
		t.Fatal("train/inline_adamw not registered")
	}
	cfg := InlineAdamWTaskConfig{FuncName: "inline_adamw_step", LR: 1e-4, Beta1: 0.9, Beta2: 0.999, Eps: 1e-8}
	direct, err := InlineAdamWTaskSource(cfg)
	if err != nil {
		t.Fatal(err)
	}
	viaSpec, err := spec.Source(cfg)
	if err != nil || direct != viaSpec {
		t.Fatalf("train/inline_adamw source mismatch: err=%v", err)
	}
}
