package cudacompilecheck_test

import (
	"context"
	"fmt"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudacompilecheck"
)

func Example() {
	src, err := os.ReadFile("testdata/controls.cu")
	if err != nil {
		panic(err)
	}
	toolkit, err := os.ReadFile("testdata/census/toolkit.txt")
	if err != nil {
		panic(err)
	}
	// This toolchain replays the census recorded in testdata. On a host
	// with CUDA, leave NVCC and Toolkit empty to compile with its nvcc.
	tc := &cudacompilecheck.Toolchain{
		NVCC:    "/nonexistent/nvcc",
		Toolkit: strings.TrimSpace(string(toolkit)),
		Cache:   "testdata/census",
	}
	tu := &cudacompilecheck.TU{
		Source: src,
		Arch:   "sm_121a",
		Flags:  []string{"-std=c++17", "-O3"},
		Budgets: map[string]cudacompilecheck.Budget{
			"fits":  {Registers: 32, Opcodes: []string{"FFMA"}},
			"spill": {Registers: 64},
		},
	}
	_, err = cudacompilecheck.CheckTU(context.Background(), tc, tu)
	fmt.Println(err)
	// Output:
	// spill: 488 bytes stack frame, budget 0
	// spill: 1016 bytes spill stores, budget 0
	// spill: 1100 bytes spill loads, budget 0
}
