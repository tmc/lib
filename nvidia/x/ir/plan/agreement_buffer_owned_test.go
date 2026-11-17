package plan

import (
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	cudakernel "github.com/tmc/lib/nvidia/x/cuda/kernel"

	"github.com/tmc/lib/nvidia/x/tile/mega"
)

func TestOwnedBufferRefusesRawAndInvalidOwners(t *testing.T) {
	for _, tt := range []struct {
		name string
		b    Buffer
	}{
		{"raw", Buffer{Ptr: 4096, Bytes: 4}},
		{"zero owned", BufferFromSlice(cuda.Slice[uint32]{})},
		{"altered pointer", func() Buffer { b := BufferFromSlice(cuda.Slice[uint32]{}); b.Ptr = 4096; return b }()},
		{"altered range", func() Buffer { b := BufferFromSlice(cuda.Slice[uint32]{}); b.Bytes = 4; return b }()},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if release, err := tt.b.borrow(&cuda.Device{}); err == nil || release != nil {
				t.Fatal("invalid binding admitted", err)
			}
		})
	}
}

func TestMegaRawOwnershipRefusedBeforeCompiler(t *testing.T) {
	schema, err := cudakernel.NewSchema(cudakernel.Param{Name: "in", Type: "ptr", IsPointer: true}, cudakernel.Param{Name: "out", Type: "ptr", IsPointer: true})
	if err != nil {
		t.Fatal(err)
	}
	a, err := cudakernel.NewArtifact(cudakernel.KindPTX, []byte("control"), "control", schema, "sm_80")
	if err != nil {
		t.Fatal(err)
	}
	plan := &AgreementPlan{Name: "control", Steps: []Step{{Name: "add", Artifact: a, Inputs: []string{"x"}, Output: "y", Grid: 1, Block: 32}}}
	calls := 0
	e := &MegaExecutor{Device: &cuda.Device{}, Modules: &Modules{}, Grid: mega.Grid{CTAs: 1, ThreadsPerCTA: 32, MaxElements: 1}, Operations: map[string]mega.Operation{"add": {Kind: mega.Add, Scalar: 1}}, Compile: func(string, mega.Target) (cudakernel.Kind, []byte, error) {
		calls++
		return cudakernel.KindPTX, nil, nil
	}}
	_, err = e.Execute(&cuda.Stream{}, plan, map[string]Buffer{"x": {Ptr: 4096, Bytes: 4}, "y": {Ptr: 8192, Bytes: 4}})
	if err == nil || !strings.Contains(err.Error(), "BufferFromSlice") || calls != 0 || e.pending != nil {
		t.Fatalf("raw ownership: %v, compiler calls %d, pending %v", err, calls, e.pending)
	}
}

func ExampleBufferFromSlice() {
	// An actual allocated slice keeps its owner in the persistent binding.
	// The zero slice is useful only as an empty descriptor; Execute refuses it.
	b := BufferFromSlice(cuda.Slice[uint32]{})
	fmt.Println(b.Bytes)
	// Output: 0
}
