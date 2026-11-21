//go:build !linux

package main

import (
	"fmt"
	"io"

	"github.com/tmc/lib/examples/ds4-min/dsv4"
)

func openDSparkCLIController(sessionBackend, config, io.Writer) (*dsparkCLIController, error) {
	return nil, fmt.Errorf("dspark-model requires the CUDA backend on linux: %w", dsv4.ErrUnimplemented)
}
