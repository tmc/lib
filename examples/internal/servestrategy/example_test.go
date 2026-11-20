package servestrategy_test

import (
	"fmt"

	"github.com/tmc/lib/examples/internal/servestrategy"
)

func Example() {
	s := servestrategy.Baseline()
	s.Prefix = "block"
	flags, _ := s.Flags()
	fmt.Print(flags)
	fmt.Println(servestrategy.Required(servestrategy.Baseline(), s))
	// Output:
	// -max-seq-len=32768 -precision=bf16 -serve-prefix-cache=true -serve-slots=8
	// batch-variant
}

func ExampleCheck() {
	s := servestrategy.Baseline()
	s.Precision, s.Prefix = "f32", "block"
	for _, v := range servestrategy.Check(s, servestrategy.GB10()) {
		fmt.Println(v.Reason)
	}
	// Output:
	// generic-backend-prefix-cache
}
