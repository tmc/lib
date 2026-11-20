package parityrun_test

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/parityrun"
)

// A Runner runs a subject on a case in a fresh driver process and
// returns every call's outputs. This example replaces python with the
// test binary's fake driver, which adds the call number to every byte of
// the first input; a real runner sets Python and CUDAHome instead.
func Example() {
	dir, _ := os.MkdirTemp("", "parityrun-example-")
	defer os.RemoveAll(dir)
	prog := []byte("class Model: ...\n")
	os.WriteFile(filepath.Join(dir, "solution.py"), prog, 0o644)
	files, _ := parityrun.IndexDirs(dir)

	r, err := parityrun.New(parityrun.Options{
		WorkDir:   dir,
		Files:     files,
		CheckLock: func() error { return nil }, // a GPU run needs gpu-lock
		Command:   []string{os.Args[0], "-test.run=^TestHelperDriver$", "--"},
	})
	if err != nil {
		fmt.Println(err)
		return
	}
	defer r.Close()

	x := []byte{0x80, 0x3f, 0x00, 0x40} // bf16 1, 2
	c := parityrun.Case{ID: "s0/nominal", Dims: map[string]int64{"N": 2},
		Inputs: []parityrun.Tensor{{Name: "x", DType: "bf16", Shape: []int64{2}, SHA256: parityrun.Digest(x), Data: x}}}
	s := parityrun.Subject{ID: "candidate", SHA256: parityrun.Digest(prog), Hint: "solution.py",
		Entry: "Model", Init: json.RawMessage(`[{"dim": "N"}]`), Env: map[string]string{}, Calls: 2,
		Outputs: []parityrun.Output{{Name: "o", DType: "bf16", Shape: []int64{2}}}}
	outs, info, err := r.RunSubject(context.Background(), s, c)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(info.DeviceName)
	for call := 1; call <= 2; call++ {
		fmt.Printf("call %d: % x\n", call, outs[call][0].Data)
	}
	// Output:
	// Fake GPU
	// call 1: 81 40 01 41
	// call 2: 82 41 02 42
}
