package nscq_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/nscq"
)

func ExampleUUID_String() {
	u := nscq.UUID{Bytes: [16]byte{0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef}}
	fmt.Println(u)
	// Output: 01234567-89ab-cdef-0123-456789abcdef
}

func ExampleField_Path() {
	fmt.Println(nscq.FieldPortLinkStatus.Path())
	// Output: /{nvswitch}/nvlink/{port}/status/link
}

func ExampleResult() {
	for _, r := range []nscq.Result{nscq.ResultSuccess, nscq.ResultWarningRDTInitFailure, nscq.ResultErrorTimeout, -42} {
		fmt.Println(r, r.IsError(), r.IsWarning())
	}
	// Output:
	// ResultSuccess false false
	// ResultWarningRDTInitFailure false true
	// ResultErrorTimeout true false
	// Result(-42) true false
}
