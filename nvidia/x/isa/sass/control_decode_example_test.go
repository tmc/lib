package sass_test

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func ExampleDecodeControl() {
	control, err := sass.DecodeControl(sass.Encoding{Lo: 1}, sass.SM121a)
	fmt.Println(control == (sass.ControlCode{}), err == nil)
	_, err = sass.DecodeControl(sass.Encoding{}, sass.SM121a)
	var refusal *sass.ControlDecodeError
	if errors.As(err, &refusal) {
		fmt.Println(refusal.Arch, refusal.MissingEncoding)
	}
	// Output:
	// true true
	// sm_121a true
}

func ExampleControlDecodeError() {
	_, err := sass.DecodeControl(sass.Encoding{Lo: 1}, "sm_90")
	var refusal *sass.ControlDecodeError
	if errors.As(err, &refusal) {
		fmt.Println(refusal.Arch, refusal.MissingEncoding)
	}
	// Output:
	// sm_90 false
}

func ExampleDecodeControl_reuseAndBatch() {
	iadd := sass.Encoding{Lo: 0x0000000607007c35, Hi: 0x041fe2000f8e0000}
	c1, _ := sass.DecodeControl(iadd, sass.SM121a)
	stg := sass.Encoding{Lo: 0x0000000502007986, Hi: 0x004fe2000c101904 | (uint64(5) << 58)}
	c2, _ := sass.DecodeControl(stg, sass.SM121a)
	fmt.Println(c1)
	fmt.Println(c2)
	// Output:
	// stall=1 yield wait=0x01 reuse=0x1
	// stall=1 yield wait=0x04 batch=0x5
}
