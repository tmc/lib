// Command runbook supervises offline GPU qualification bundles.
package main

import (
	"os"

	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/runbookcmd"
)

func main() {
	os.Exit(runbookcmd.Run(os.Args[1:]))
}
