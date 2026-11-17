package recordedcmd

import (
	"context"
	"fmt"
	"os"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

func run(args []string) error { return ptx.RunRecordedHelper(context.Background(), args) }
func Run(args []string) int {
	if err := run(args); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	return 0
}
