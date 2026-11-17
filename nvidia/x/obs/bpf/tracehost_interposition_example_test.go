package bpf_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/bpf"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprobe"
)

func ExampleInterpositionDeclaration() {
	cfg := bpf.TraceHostConfig{Symbols: []string{"cuLaunchKernel"}, Interposition: []bpf.InterpositionDeclaration{{Symbol: "cuLaunchKernel", Interposition: obsprobe.Interposition{Status: "declared_active", Evidence: "operator run manifest"}}}}
	fmt.Println(cfg.Interposition[0].Symbol, cfg.Interposition[0].Interposition.Status)
	// Output: cuLaunchKernel declared_active
}
