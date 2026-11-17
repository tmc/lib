package mega_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/tile/mega"
)

func ExampleReadyHeader() {
	for _, fn := range []string{"signal", "wait"} {
		fmt.Println(fn, strings.Contains(mega.ReadyHeader, "void "+fn+"("))
	}
	// Output:
	// signal true
	// wait true
}
