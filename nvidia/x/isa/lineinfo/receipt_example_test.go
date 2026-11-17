package lineinfo_test

import (
	"context"
	"fmt"

	"github.com/tmc/lib/nvidia/x/isa/lineinfo"
)

func ExampleTool_ExtractWithReceipts() {
	// Invalid kinds fail before invoking an executable, so there are no commands.
	_, commands, err := (lineinfo.Tool{}).ExtractWithReceipts(context.Background(), "input.fatbin", lineinfo.Kind(-1))
	fmt.Println(len(commands), err != nil)
	// Output: 0 true
}
