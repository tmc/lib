//go:build libfuzzer && cgo

package main

/*
#include "target.h"
*/
import "C"

import (
	"fmt"
	"unsafe"
)

var (
	activeTarget C.int
	k1FixedX     []float32
)

// LLVMFuzzerInitialize forces the Go runtime to finish initializing before
// libFuzzer prints its "Loaded N modules" banner so all three counter modules
// (C++ L1, detsched L2, Go runtime/harness) are visible at startup.
//
//export LLVMFuzzerInitialize
func LLVMFuzzerInitialize(argc *C.int, argv ***C.char) C.int {
	activeTarget = C.kf_target_mode()
	k1FixedX = K1InputVector(K1DefaultConfig)
	return 0
}

// LLVMFuzzerTestOneInput decodes each input using the same fuzztape +
// kernelfuzz layout as Route E, runs the C++ kernel target under ASan+UBSan,
// and panics on FP64 oracle mismatch or abnormal detsched status.
//
//export LLVMFuzzerTestOneInput
func LLVMFuzzerTestOneInput(data *C.uint8_t, size C.size_t) C.int {
	var input []byte
	if size > 0 {
		input = unsafe.Slice((*byte)(unsafe.Pointer(data)), int(size))
	}

	switch activeTarget {
	case C.KF_TARGET_K3:
		runK3(input)
	case C.KF_TARGET_K1:
		runK1(data, size)
	default:
		panic(fmt.Sprintf("unknown KF_TARGET %d", int(activeTarget)))
	}
	return 0
}

func runK3(input []byte) {
	in := DecodeK3Tape(input)
	n := len(in.X)
	out := make([]float32, n)
	rc := C.kf_run_k3(
		(*C.float)(unsafe.Pointer(&in.X[0])),
		(*C.float)(unsafe.Pointer(&out[0])),
		C.int(n),
		C.int(K3Tile),
		C.float(in.Scale),
	)
	if rc != 0 {
		panic(fmt.Sprintf("kf_run_k3 failed: rc=%d n=%d", int(rc), n))
	}
	if err := CheckK3Output(in, out); err != nil {
		panic(fmt.Sprintf("k3 fp64 oracle mismatch (rows=%d cols=%d n=%d scale=%g): %v",
			in.Shape.Rows, in.Shape.Cols, n, in.Scale, err))
	}
}

func runK1(data *C.uint8_t, size C.size_t) {
	cfg := K1DefaultConfig
	out := make([]float32, len(k1FixedX))
	var schedHash C.uint64_t
	var hazards C.uint32_t
	var tapePtr *C.uint8_t
	if size > 0 {
		tapePtr = data
	}
	st := C.kf_run_k1(
		(*C.float)(unsafe.Pointer(&k1FixedX[0])),
		(*C.float)(unsafe.Pointer(&out[0])),
		C.int(cfg.GridX),
		C.int(cfg.BlockX),
		C.int(cfg.PerBlock),
		C.float(cfg.Eps),
		tapePtr,
		size,
		&schedHash,
		&hazards,
	)
	if st != 0 {
		panic(fmt.Sprintf("k1 detsched non-OK status=%d hash=%#x hazards=%d",
			uint32(st), uint64(schedHash), uint32(hazards)))
	}
	if err := CheckK1Output(cfg, k1FixedX, out); err != nil {
		panic(fmt.Sprintf("k1 fp64 oracle mismatch (hash=%#x hazards=%d): %v",
			uint64(schedHash), uint32(hazards), err))
	}
}

func main() {}
