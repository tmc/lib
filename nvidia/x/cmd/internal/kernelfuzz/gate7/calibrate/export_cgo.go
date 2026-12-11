//go:build cgo

package main

/*
#include <stdint.h>
*/
import "C"

import (
	"fmt"
	"os"
	"unsafe"
)

//export GoNVBitMain
func GoNVBitMain(argc C.int, argv **C.char) C.int {
	args := unsafe.Slice(argv, int(argc))
	if len(args) != 5 {
		fmt.Fprintln(os.Stderr, "usage: calibrate fixture.cubin patch.cubin {route-a|nvbit|scored-route-a|scored-nvbit|timing-route-a|timing-nvbit} receipt-dir")
		return 2
	}
	if err := run(C.GoString(args[1]), C.GoString(args[2]), C.GoString(args[3]), C.GoString(args[4])); err != nil {
		fmt.Fprintln(os.Stderr, "gate7 calibration:", err)
		return 1
	}
	return 0
}
