package mmap_test

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/mmap"
)

func ExampleProbeGDS() {
	tr, err := mmap.ProbeGDS()
	known := err == nil || errors.Is(err, cuda.ErrUnsupported) || errors.Is(err, cuda.ErrHardwarePending)
	fmt.Println("classified:", known, "direct_possible_requires_nil_err:", !tr.DirectPossible || err == nil)
	// Output:
	// classified: true direct_possible_requires_nil_err: true
}

func ExampleOptions_strictDirect() {
	opt := mmap.Options{
		Backend:      mmap.CuFile,
		BatchSize:    16,
		StrictDirect: true,
	}
	fmt.Println(opt.Backend, opt.BatchSize, opt.StrictDirect)
	// Output:
	// cufile 16 true
}
