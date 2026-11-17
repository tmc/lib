// Command nvl72doctor runs the standalone NVL72 node preflight supervisor.
package main

import (
	"os"

	"github.com/tmc/lib/nvidia/x/cmd/nvtelemetry/internal/nvl72doctorcmd"
)

func main() {
	os.Exit(nvl72doctorcmd.Run(os.Args[1:]))
}
