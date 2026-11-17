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
